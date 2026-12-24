/** Public model API: {@link loadModel}, {@link Model} and {@link Session}. */

import { AsyncQueue } from "./async-queue.js";
import { prepareAudio } from "./audio.js";
import { EngineClient, type RequestBody } from "./client.js";
import { recommendedSampling, type CheckpointTraits, type SamplingDefaults } from "./curated.js";
import { WebslmError, abortError, isAborted, toWebslmError } from "./errors.js";
import { autoQuant, getBrowserResources, readCheckpointShapes, type CheckpointReader } from "./fit.js";
import { checkModel, isDecisionListing, isGgufFile } from "./hub.js";
import { messageParts, prepareMessages, wireMessage } from "./media.js";
import type {
  LoadResult,
  Response,
  WireEmbedResult,
  WireGenerateOptions,
  WireGenerationResult,
  WireLoraResult,
  WireMessage,
  WireScoreResult,
  WireSource,
  WireTranscription,
} from "./protocol.js";
import { isNode } from "./runtime.js";
import { wireTrainGroups, wireTrainOptions, type TrainOptions, type TrainResult, type WireTrainResult } from "./train.js";
import type {
  AdapterMode,
  AdapterSource,
  Backend,
  ApplyAdapterOptions,
  AudioInput,
  ChatInputMessage,
  ChatStream,
  CompletionOptions,
  Device,
  DecisionOptions,
  DecisionRequest,
  DecisionResult,
  EmbedOptions,
  Embeddings,
  FetchFile,
  GeneratedToken,
  GenerateOptions,
  GenerationResult,
  LoadModelOptions,
  LoraInfo,
  ModelInfo,
  ModelSource,
  Quant,
  ScoreOptions,
  ScoreOutput,
  StepOptions,
  TranscribeOptions,
  Transcription,
} from "./types.js";

const QUANTS: readonly Quant[] = ["q8", "q4", "f32"];
const ADAPTER_MODES: readonly AdapterMode[] = ["unmerged", "merged"];

/**
 * An engine (a worker, or the calling thread) that several models can share
 * (see {@link LoadModelOptions.engine}): one WebAssembly instance, its memory
 * and thread pool, for a small helper model next to a larger one.
 */
export class EngineHandle {
  /** @internal */
  readonly client: EngineClient;
  #terminated = false;

  /** @internal */
  constructor(client: EngineClient) {
    this.client = client;
  }

  /** Stops the engine: every model loaded in it is unloaded. */
  async terminate(): Promise<void> {
    if (this.#terminated) return;
    this.#terminated = true;
    await this.client.terminate();
  }
}

/**
 * Starts an engine to share between models: pass it as `engine` to
 * {@link loadModel}. Unloading a model then frees it but keeps the engine;
 * {@link EngineHandle.terminate} stops it.
 *
 * ```ts
 * const engine = await createEngine();
 * const small = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", { engine });
 * const large = await loadModel("Qwen/Qwen3-0.6B", { engine });
 * ```
 */
export async function createEngine(options: { readonly worker?: boolean } = {}): Promise<EngineHandle> {
  return new EngineHandle(await EngineClient.start(options.worker === false ? { worker: false } : {}));
}

/**
 * Validates `device` (default `"auto"`). The engine decides what actually
 * runs: `"auto"` is the GPU for models above ~100M parameters when an adapter
 * is available, the CPU otherwise; `"gpu"` (or `"webgpu"`) asks for the GPU
 * (see {@link LoadModelOptions.device}).
 */
export function resolveDevice(device: Device | undefined): Device {
  switch (device ?? "auto") {
    case "auto":
      return "auto";
    case "cpu":
      return "cpu";
    case "gpu":
      return "gpu";
    case "webgpu":
      return "webgpu";
    default:
      throw new WebslmError("INVALID_ARGUMENT", `unknown device "${String(device)}"`);
  }
}

const BACKENDS: readonly Backend[] = ["auto", "native", "wasm"];

/**
 * Validates `backend`. Its default is `WEBSLM_BACKEND` in Node (to pin a
 * deployment to one engine without changing code), else `"auto"`.
 */
export function resolveBackend(
  backend: Backend | undefined,
  env: Readonly<Record<string, string | undefined>> | undefined = (
    globalThis as { process?: { env?: Record<string, string | undefined> } }
  ).process?.env,
): Backend {
  const fromEnv = env?.["WEBSLM_BACKEND"]?.trim();
  const value = backend ?? (fromEnv === undefined || fromEnv === "" ? "auto" : (fromEnv as Backend));
  if (!BACKENDS.includes(value)) {
    const where = backend === undefined ? `WEBSLM_BACKEND (${String(fromEnv)})` : "backend";
    throw new WebslmError("INVALID_ARGUMENT", `${where} must be one of ${BACKENDS.join(", ")}`);
  }
  return value;
}

/** Normalized form of a {@link ModelSource}. */
export type NormalizedSource =
  | {
      readonly kind: "hub";
      readonly repo: string;
      readonly revision?: string;
      readonly hubUrl?: string;
      readonly file?: string;
    }
  | {
      readonly kind: "files";
      readonly files: NonNullable<Extract<ModelSource, { files: unknown }>["files"]>;
      readonly file?: string;
    }
  | { readonly kind: "fetch"; readonly fetch: FetchFile; readonly file?: string };

/** Checks the `file` of a source: a GGUF file name. */
function checkGgufName(file: unknown): string | undefined {
  if (file === undefined) return undefined;
  if (typeof file !== "string" || !isGgufFile(file.trim())) {
    throw new WebslmError("INVALID_ARGUMENT", "`file` must name a .gguf file");
  }
  return file.trim();
}

/** Whether a normalized source loads a GGUF file (named, or the only weights of `files`). */
export function isGgufSource(source: NormalizedSource): boolean {
  if (source.file !== undefined) return true;
  if (source.kind !== "files") return false;
  const names = Object.keys(source.files);
  return names.some(isGgufFile) && !names.some((n) => n.endsWith(".safetensors"));
}

/** Checks a source and turns a repository id string into a hub source. */
export function normalizeSource(source: string | ModelSource, revision?: string): NormalizedSource {
  if (typeof source === "string") {
    const repo = source.trim();
    if (repo === "") throw new WebslmError("INVALID_ARGUMENT", "the repository id is empty");
    return { kind: "hub", repo, ...(revision === undefined ? {} : { revision }) };
  }
  if (typeof source !== "object" || source === null) {
    throw new WebslmError("INVALID_ARGUMENT", "a model source must be a repository id or an object");
  }
  const keys = ["hub", "files", "fetch"].filter((k) => k in source);
  if (keys.length !== 1) {
    throw new WebslmError(
      "INVALID_ARGUMENT",
      "a model source must have exactly one of `hub`, `files` or `fetch`",
    );
  }
  const file = checkGgufName((source as { file?: unknown }).file);
  const withFile = file === undefined ? {} : { file };
  if ("hub" in source) {
    if (typeof source.hub !== "string" || source.hub.trim() === "") {
      throw new WebslmError("INVALID_ARGUMENT", "`hub` must be a repository id");
    }
    const rev = source.revision ?? revision;
    return {
      kind: "hub",
      repo: source.hub.trim(),
      ...(rev === undefined ? {} : { revision: rev }),
      ...(source.hubUrl === undefined ? {} : { hubUrl: source.hubUrl }),
      ...withFile,
    };
  }
  if ("files" in source) {
    const files = source.files;
    if (typeof files !== "object" || files === null) {
      throw new WebslmError("INVALID_ARGUMENT", "`files` must map file names to bytes");
    }
    for (const [name, data] of Object.entries(files)) {
      if (!(data instanceof Blob || data instanceof ArrayBuffer || data instanceof Uint8Array)) {
        throw new WebslmError(
          "INVALID_ARGUMENT",
          `file "${name}" must be a Blob, an ArrayBuffer or a Uint8Array`,
        );
      }
    }
    if (file !== undefined && !(file in files)) {
      throw new WebslmError("INVALID_ARGUMENT", `\`files\` has no "${file}"`);
    }
    // A GGUF file carries its configuration; a text-to-image pipeline has a model_index.json.
    if (!("config.json" in files) && !("model_index.json" in files) && !isDecisionListing(Object.keys(files)) && !Object.keys(files).some(isGgufFile)) {
      throw new WebslmError("INVALID_ARGUMENT", "`files` must include config.json or a .gguf file");
    }
    return { kind: "files", files, ...withFile };
  }
  if (typeof source.fetch !== "function") {
    throw new WebslmError("INVALID_ARGUMENT", "`fetch` must be a function");
  }
  return { kind: "fetch", fetch: source.fetch, ...withFile };
}

/**
 * Checks a LoRA adapter source: like {@link normalizeSource}, but `files`
 * must hold `adapter_config.json` and `adapter_model.safetensors`.
 */
export function normalizeAdapterSource(source: AdapterSource, revision?: string): NormalizedSource {
  if (typeof source === "object" && source !== null && "files" in source) {
    const files = source.files;
    if (typeof files !== "object" || files === null) {
      throw new WebslmError("INVALID_ARGUMENT", "`files` must map file names to bytes");
    }
    for (const name of ["adapter_config.json", "adapter_model.safetensors"]) {
      if (!(name in files)) throw new WebslmError("INVALID_ARGUMENT", `adapter \`files\` must include ${name}`);
    }
    // Reuse the byte checks, which require a config.json.
    normalizeSource({ files: { ...files, "config.json": new Uint8Array() } });
    return { kind: "files", files };
  }
  return normalizeSource(source, revision);
}

/** @internal The form of a normalized source posted to the engine. */
export function toWire(normalized: NormalizedSource, token?: string): WireSource {
  switch (normalized.kind) {
    case "hub":
      return {
        kind: "hub",
        repo: normalized.repo,
        ...(normalized.revision === undefined ? {} : { revision: normalized.revision }),
        ...(normalized.hubUrl === undefined ? {} : { hubUrl: normalized.hubUrl }),
        ...(token === undefined ? {} : { token }),
        ...(normalized.file === undefined ? {} : { file: normalized.file }),
      };
    case "files":
      return { kind: "files", files: normalized.files, ...(normalized.file === undefined ? {} : { file: normalized.file }) };
    case "fetch":
      return { kind: "fetch", ...(normalized.file === undefined ? {} : { file: normalized.file }) };
  }
}

function checkScale(scale: number | undefined): void {
  if (scale !== undefined && (typeof scale !== "number" || !Number.isFinite(scale))) {
    throw new WebslmError("INVALID_ARGUMENT", "the adapter scale must be a finite number");
  }
}

const KV_CACHE_TYPES: readonly string[] = ["f32", "int8", "int4"];
/** Smallest `kvBudget` (`MIN_KV_BUDGET` in Rust). */
const MIN_KV_BUDGET = 16;

function checkKvOptions(options: LoadModelOptions): void {
  if (options.kvCache !== undefined && !KV_CACHE_TYPES.includes(options.kvCache)) {
    throw new WebslmError("INVALID_ARGUMENT", `kvCache must be one of ${KV_CACHE_TYPES.join(", ")}`);
  }
  if (options.kvResidual !== undefined && !(Number.isInteger(options.kvResidual) && options.kvResidual >= 0)) {
    throw new WebslmError("INVALID_ARGUMENT", "kvResidual must be a non-negative integer");
  }
  if (options.kvBudget !== undefined && !(Number.isInteger(options.kvBudget) && options.kvBudget >= MIN_KV_BUDGET)) {
    throw new WebslmError("INVALID_ARGUMENT", `kvBudget must be an integer of at least ${MIN_KV_BUDGET}`);
  }
}

/** The wire form of `prefixCache` (absent: off). */
function prefixCacheOption(
  option: LoadModelOptions["prefixCache"],
): { prefixCache?: { maxBytes?: number; memoryBytes?: number } } {
  if (option === undefined || option === false) return {};
  if (option === true) return { prefixCache: {} };
  if (typeof option !== "object" || option === null) {
    throw new WebslmError("INVALID_ARGUMENT", "prefixCache must be a boolean or an object");
  }
  const bytes = (name: string, value: number | undefined) => {
    if (value !== undefined && !(Number.isFinite(value) && value >= 0)) {
      throw new WebslmError("INVALID_ARGUMENT", `prefixCache.${name} must be a non-negative number of bytes`);
    }
  };
  bytes("maxBytes", option.maxBytes);
  bytes("memoryBytes", option.memoryBytes);
  return {
    prefixCache: {
      ...(option.maxBytes === undefined ? {} : { maxBytes: option.maxBytes }),
      ...(option.memoryBytes === undefined ? {} : { memoryBytes: option.memoryBytes }),
    },
  };
}

let persistRequested = false;

/** Asks the browser to keep the cache under storage pressure (once per page). */
function requestPersistentStorage(): void {
  if (persistRequested) return;
  persistRequested = true;
  const storage = (globalThis as { navigator?: { storage?: { persist?: () => Promise<boolean> } } })
    .navigator?.storage;
  storage?.persist?.().catch(() => {});
}

/**
 * Loads a model from the Hugging Face Hub, local files or a custom store.
 *
 * ```ts
 * const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", {
 *   onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes),
 * });
 * for await (const delta of model.chat([{ role: "user", content: "Hi!" }])) console.log(delta);
 * ```
 *
 * Hub checkpoints are downloaded once into the cache (OPFS in browsers, the
 * command-line tool's cache directory in Node) and read from it afterwards,
 * without network.
 */
export async function loadModel(
  source: string | ModelSource,
  options: LoadModelOptions = {},
): Promise<Model> {
  const device = resolveDevice(options.device);
  const backend = resolveBackend(options.backend);
  const normalized = normalizeSource(source, options.revision);
  // A GGUF file loads in its own format unless told otherwise.
  const gguf = isGgufSource(normalized);
  const requested = options.quant ?? (gguf ? "auto" : "q8");
  if (requested !== "auto" && !QUANTS.includes(requested)) {
    throw new WebslmError("INVALID_ARGUMENT", `quant must be one of ${QUANTS.join(", ")} or auto`);
  }
  const adapter = options.adapter === undefined ? undefined : normalizeAdapterSource(options.adapter);
  checkScale(options.adapterScale);
  if (options.adapterMode !== undefined && !ADAPTER_MODES.includes(options.adapterMode)) {
    throw new WebslmError("INVALID_ARGUMENT", `adapterMode must be one of ${ADAPTER_MODES.join(", ")}`);
  }
  checkKvOptions(options);
  const prefixCache = prefixCacheOption(options.prefixCache);
  if (isAborted(options.signal)) throw abortError(options.signal);
  if (normalized.kind === "hub" && !isNode()) requestPersistentStorage();
  // `auto` on a GGUF file: the engine keeps the file's own format.
  const { quant, note: quantNote }: { quant: Quant | "auto"; note?: string | undefined } =
    requested !== "auto"
      ? { quant: requested, note: undefined }
      : gguf
        ? { quant: "auto", note: undefined }
        : await resolveAutoQuant(normalized, options);

  const shared = options.engine;
  if (shared !== undefined && !(shared instanceof EngineHandle)) {
    throw new WebslmError("INVALID_ARGUMENT", "`engine` must come from createEngine()");
  }
  const client = shared?.client ?? (await EngineClient.start(options.worker === false ? { worker: false } : {}));
  const wire = toWire(normalized, options.token);
  try {
    const result = await client.request<LoadResult>(
      {
        type: "load",
        source: wire,
        ...(adapter === undefined ? {} : { adapter: toWire(adapter, options.token) }),
        options: {
          quant,
          ...(requested === "auto" ? { autoQuant: true } : {}),
          ...(options.quant === undefined ? { defaultQuant: true } : {}),
          device,
          ...(backend === "auto" ? {} : { backend }),
          ...(options.adapterScale === undefined ? {} : { adapterScale: options.adapterScale }),
          ...(options.adapterMode === undefined ? {} : { adapterMode: options.adapterMode }),
          ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
          ...(options.kvCache === undefined ? {} : { kvCache: options.kvCache }),
          ...(options.kvResidual === undefined ? {} : { kvResidual: options.kvResidual }),
          ...(options.kvBudget === undefined ? {} : { kvBudget: options.kvBudget }),
          ...(options.cacheDir === undefined ? {} : { cacheDir: options.cacheDir }),
          ...(options.weightCache === false ? { weightCache: false } : {}),
          ...prefixCache,
          ...(options.deterministic === true ? { deterministic: true } : {}),
          ...(options.vision === false ? { vision: false } : {}),
          ...(options.mtp === true ? { mtp: true } : {}),
          ...(options.activations === undefined ? {} : { activations: options.activations }),
          ...(options.wasmFlavour === undefined ? {} : { wasmFlavour: options.wasmFlavour }),
          ...(options.threads === undefined ? {} : { threads: options.threads }),
        },
      },
      {
        ...(options.onProgress === undefined ? {} : { onProgress: options.onProgress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(normalized.kind === "fetch" ? { onRead: normalized.fetch } : {}),
        ...(adapter?.kind === "fetch" ? { onAdapterRead: adapter.fetch } : {}),
      },
    );
    // The native engine chose the format again, from the machine's memory
    // (its own note says why when it did not load q8); an encoder loads in
    // f32 under `auto`.
    const info =
      quantNote === undefined || result.info.runtime === "native" || result.info.embedding !== undefined
        ? result.info
        : { ...result.info, quantNote };
    return new Model(client, result.model, info, {
      ...(normalized.kind === "fetch" ? { fetch: normalized.fetch } : {}),
      ...(options.cacheDir === undefined ? {} : { cacheDir: options.cacheDir }),
    }, shared === undefined);
  } catch (error) {
    if (shared === undefined) await client.terminate().catch(() => {});
    if (isAborted(options.signal)) throw abortError(options.signal);
    throw toWebslmError(error);
  }
}

/**
 * The weight format `quant: "auto"` loads: Q8_0 unless the memory estimate
 * (config.json and the safetensors headers, before downloading) says it does
 * not fit this environment, then Q4 (see {@link fitModel}). Falls back to
 * Q8_0 when the checkpoint cannot be sized (offline, unreadable config).
 */
export async function resolveAutoQuant(
  source: NormalizedSource,
  options: LoadModelOptions,
): Promise<{ quant: Quant; note?: string }> {
  try {
    const resources = await getBrowserResources();
    let shapes;
    if (source.kind === "hub") {
      const check = await checkModel(source.repo, {
        ...(source.revision === undefined ? {} : { revision: source.revision }),
        ...(source.hubUrl === undefined ? {} : { hubUrl: source.hubUrl }),
        ...(options.token === undefined ? {} : { token: options.token }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      });
      if (check.config === undefined || check.tensors === undefined) {
        throw new WebslmError("INVALID_CHECKPOINT", check.reasons.join("; ") || "no config.json");
      }
      shapes = { config: check.config, tensors: check.tensors, params: check.params };
    } else {
      shapes = await readCheckpointShapes(checkpointReader(source));
    }
    return autoQuant(shapes, resources, options.contextLength, options.vision, options);
  } catch (error) {
    if (isAborted(options.signal)) throw abortError(options.signal);
    const message = error instanceof Error ? error.message : String(error);
    return { quant: "q8", note: `auto: q8 (the model could not be sized: ${message})` };
  }
}

/** Reads the files of a `files` or `fetch` source. */
function checkpointReader(source: Exclude<NormalizedSource, { kind: "hub" }>): CheckpointReader {
  if (source.kind === "fetch") {
    return async (path, range) => {
      const bytes = await source.fetch(path, range);
      if (bytes === null || bytes === undefined) return undefined;
      return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    };
  }
  return async (path, range) => {
    const data = source.files[path];
    if (data === undefined) return undefined;
    const [start, end] = range ?? [0, data instanceof Blob ? data.size : data.byteLength];
    if (data instanceof Blob) return new Uint8Array(await data.slice(start, end).arrayBuffer());
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    return bytes.subarray(start, end);
  };
}

function wireOptions(options: GenerateOptions & { addSpecialTokens?: boolean }): WireGenerateOptions {
  const out: { -readonly [K in keyof WireGenerateOptions]: WireGenerateOptions[K] } = {};
  if (options.maxTokens !== undefined) out.maxTokens = options.maxTokens;
  if (options.temperature !== undefined) out.temperature = options.temperature;
  if (options.topK !== undefined) out.topK = options.topK;
  if (options.topP !== undefined) out.topP = options.topP;
  if (options.minP !== undefined) out.minP = options.minP;
  if (options.repetitionPenalty !== undefined) out.repetitionPenalty = options.repetitionPenalty;
  if (options.seed !== undefined) out.seed = options.seed;
  if (options.stop !== undefined) out.stop = [...options.stop];
  if (options.templateKwargs !== undefined) out.templateKwargs = options.templateKwargs;
  if (options.ignoreStopTokens !== undefined) out.ignoreStopTokens = options.ignoreStopTokens;
  if (options.addSpecialTokens !== undefined) out.addSpecialTokens = options.addSpecialTokens;
  if (options.presencePenalty !== undefined) out.presencePenalty = options.presencePenalty;
  if (options.frequencyPenalty !== undefined) out.frequencyPenalty = options.frequencyPenalty;
  if (options.stopTokens !== undefined) out.stopTokenIds = [...options.stopTokens];
  if (options.logprobs !== undefined && options.logprobs !== false) {
    out.logprobs = options.logprobs === true ? 0 : options.logprobs;
  }
  if (options.json !== undefined) out.json = options.json;
  if (options.schema !== undefined) out.schema = options.schema;
  if (options.thinkingBudget !== undefined) out.thinkingBudget = options.thinkingBudget;
  if (options.loopDetection !== undefined) out.loopDetection = options.loopDetection;
  if (options.contextShift !== undefined) out.contextShift = options.contextShift;
  if (options.speculative !== undefined) out.speculative = options.speculative;
  if (options.media !== undefined) {
    const { maxFrames, fps, longestEdge, processor } = options.media;
    out.media = {
      ...(maxFrames === undefined ? {} : { maxFrames }),
      ...(fps === undefined ? {} : { fps }),
      ...(longestEdge === undefined ? {} : { longestEdge }),
      ...(processor === undefined ? {} : { processor }),
    };
  }
  return out;
}

/**
 * `options` with the sampling fields it leaves unset taken from the model
 * card of a curated repository ({@link recommendedSampling}), for the
 * thinking mode its `templateKwargs.enable_thinking` asks for. Unchanged for
 * other repositories, and with `temperature: 0` (greedy decoding).
 *
 * @internal
 */
export function withRecommendedSampling<T extends GenerateOptions>(
  options: T,
  checkpoint: string | CheckpointTraits | undefined,
): T {
  if (options.temperature === 0) return options;
  const think = options.templateKwargs?.["enable_thinking"];
  const recommended = recommendedSampling(checkpoint, typeof think === "boolean" ? think : undefined);
  if (recommended === undefined) return options;
  const out: Record<string, unknown> = { ...(options as Record<string, unknown>) };
  for (const key of Object.keys(recommended) as (keyof SamplingDefaults)[]) {
    if (out[key] === undefined) out[key] = recommended[key];
  }
  return out as T;
}

/** What picks a loaded model's recommended sampling. */
/** Refuses images and videos a model does not take, before they are read. */
function checkMediaSupport(messages: readonly ChatInputMessage[], vision: ModelInfo["vision"]): void {
  const parts = messages.flatMap(messageParts);
  if (vision?.images !== true && parts.some((p) => p.type === "image")) {
    throw new WebslmError("INVALID_ARGUMENT", "this model does not take images (see `info().vision`)");
  }
  if (vision?.videos !== true && parts.some((p) => p.type === "video")) {
    throw new WebslmError("INVALID_ARGUMENT", "this model does not take videos (see `info().vision`)");
  }
}

function checkpointTraits(info: ModelInfo): CheckpointTraits {
  return { repo: info.repo, modelType: info.modelType, doSample: info.generationConfig.doSample };
}

/** A `delta` message as a {@link GeneratedToken}. */
function generatedToken(delta: Extract<Response, { type: "delta" }>): GeneratedToken {
  return {
    id: delta.token,
    text: delta.text,
    forced: delta.forced === true,
    ...(delta.logprob === undefined ? {} : { logprob: delta.logprob }),
    ...(delta.topLogprobs === undefined
      ? {}
      : { topLogprobs: delta.topLogprobs.map(([id, logprob]) => ({ id, logprob })) }),
  };
}

function checkMessages(messages: readonly ChatInputMessage[]): ChatInputMessage[] {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new WebslmError("INVALID_ARGUMENT", "messages must be a non-empty array");
  }
  return messages.map((m): ChatInputMessage => {
    if (typeof m?.role !== "string" || (typeof m.content !== "string" && !Array.isArray(m.content))) {
      throw new WebslmError("INVALID_ARGUMENT", "each message needs a string `role` and a string or array `content`");
    }
    // Checks the parts (the images and videos are read when sent).
    wireMessage(m, []);
    if (typeof m.content !== "string") return { role: m.role, content: m.content };
    const media = "media" in m ? m.media : undefined;
    return media === undefined ? { role: m.role, content: m.content } : { role: m.role, content: m.content, media };
  });
}

/** The messages as the engine reads them, images and videos left out. */
function wireMessages(messages: readonly ChatInputMessage[]): WireMessage[] {
  return messages.map((m) => wireMessage(m, []));
}

/** Shared implementation of a streamed generation. */
class GenerationStream implements ChatStream {
  readonly result: Promise<GenerationResult>;
  readonly #queue = new AsyncQueue<string>();
  readonly #stop: () => void;

  constructor(
    run: (onDelta: (delta: Extract<Response, { type: "delta" }>) => void) => Promise<WireGenerationResult>,
    stop: () => void,
    signal?: AbortSignal,
    onToken?: GenerateOptions["onToken"],
  ) {
    this.#stop = stop;
    const onAbort = () => this.stop();
    if (isAborted(signal)) queueMicrotask(onAbort);
    signal?.addEventListener("abort", onAbort, { once: true });
    // When `onToken` stops the generation, tokens the engine computed
    // before it heard of it are dropped, so that the output ends exactly
    // at that token.
    let cut: { text: string; tokens: number[] } | undefined;
    let text = "";
    const tokens: number[] = [];
    this.result = run((delta) => {
      if (cut !== undefined) return;
      text += delta.text;
      tokens.push(delta.token);
      if (delta.text !== "") this.#queue.push(delta.text);
      if (onToken !== undefined && onToken(generatedToken(delta)) === false) {
        cut = { text, tokens: [...tokens] };
        this.stop();
      }
    })
      .then((r) => {
        const { length: _length, ...rest } = r;
        void _length;
        if (cut === undefined) return rest;
        return {
          ...rest,
          text: cut.text,
          tokens: cut.tokens,
          generatedTokens: cut.tokens.length,
          finishReason: "aborted" as const,
        };
      })
      .catch((error: unknown) => {
        const typed = toWebslmError(error);
        this.#queue.fail(typed);
        throw typed;
      })
      .finally(() => {
        signal?.removeEventListener("abort", onAbort);
        this.#queue.end();
      });
    // Iterating is enough: a caller that never awaits `result` must not see
    // an unhandled rejection.
    this.result.catch(() => {});
  }

  stop(): void {
    if (!this.#queue.done) this.#stop();
  }

  [Symbol.asyncIterator](): AsyncIterator<string> {
    // `break` out of a for-await loop stops the generation.
    return this.#queue.iterate(() => this.stop());
  }
}

/** Operations shared by {@link Model} (its default session) and {@link Session}. */
abstract class Conversation {
  protected readonly client: EngineClient;
  protected readonly modelId: number;
  protected abstract readonly sessionId: number | undefined;
  protected abstract readonly hasChatTemplate: boolean;
  /** What picks the model's recommended sampling. */
  protected abstract readonly checkpoint: CheckpointTraits;
  /** The images and videos the model takes (`undefined`: text only). */
  protected abstract readonly vision: ModelInfo["vision"];
  protected abstract onLength(length: number): void;

  constructor(client: EngineClient, modelId: number) {
    this.client = client;
    this.modelId = modelId;
  }

  /**
   * Answers a conversation, streaming text deltas. Earlier turns already in
   * the session's cache are not recomputed. Stopping (`stop()`, `break`, or
   * the signal) ends the stream normally with `finishReason: "aborted"`.
   */
  chat(messages: readonly ChatInputMessage[], options: GenerateOptions = {}): ChatStream {
    const checked = checkMessages(messages);
    checkMediaSupport(checked, this.vision);
    return this.#stream({ type: "chat", messages: checked }, options);
  }

  /**
   * Generates a whole answer. A string prompt is sent as a user message when
   * the checkpoint has a chat template (pass `raw: true` to complete it as
   * plain text); an array is a conversation. Rejects with `ABORTED` when the
   * signal fires.
   */
  async generate(
    prompt: string | readonly ChatInputMessage[],
    options: CompletionOptions = {},
  ): Promise<string> {
    let stream: ChatStream;
    if (typeof prompt !== "string") stream = this.chat(prompt, options);
    else if (options.raw === true || !this.hasChatTemplate) {
      stream = this.#stream({ type: "generate", prompt }, options);
    } else {
      stream = this.chat([{ role: "user", content: prompt }], options);
    }
    let text = "";
    for await (const delta of stream) {
      text += delta;
      options.onDelta?.(delta);
    }
    const result = await stream.result;
    if (result.finishReason === "aborted" && isAborted(options.signal)) {
      throw abortError(options.signal);
    }
    return text;
  }

  #stream(
    body: { type: "chat"; messages: ChatInputMessage[] } | { type: "generate"; prompt: string },
    generateOptions: GenerateOptions & { addSpecialTokens?: boolean },
  ): ChatStream {
    const options = wireOptions(withRecommendedSampling(generateOptions, this.checkpoint));
    const { onPrefill } = generateOptions;
    const session = this.sessionId === undefined ? {} : { session: this.sessionId };
    // Stopping aborts the request; the engine then ends the generation
    // normally, with `finishReason: "aborted"`.
    const controller = new AbortController();
    return new GenerationStream(
      async (onDelta) => {
        // Images and videos are read here, where the caller's objects live,
        // and their pixels transferred to the engine.
        let request: RequestBody;
        let transfer: Transferable[] = [];
        if (body.type === "chat") {
          const { messages, media } = await prepareMessages(body.messages, generateOptions.media);
          request = { type: "chat", messages, ...(media === undefined ? {} : { media }), model: this.modelId, ...session, options };
          if (media !== undefined) transfer = [media.data.buffer as ArrayBuffer];
        } else {
          request = { ...body, model: this.modelId, ...session, options };
        }
        const result = await this.client.request<WireGenerationResult>(request, {
          onDelta,
          signal: controller.signal,
          // Stopped while the messages were read: still a normal end.
          sendAborted: true,
          transfer,
          ...(onPrefill === undefined ? {} : { onPrefill: (done, total) => onPrefill({ done, total }) }),
        });
        this.onLength(result.length);
        return result;
      },
      () => controller.abort(),
      generateOptions.signal,
      generateOptions.onToken,
    );
  }

  /** Encodes text into token ids. */
  tokenize(text: string, options: { addSpecialTokens?: boolean } = {}): Promise<Uint32Array> {
    return this.client.request<Uint32Array>({
      type: "tokenize",
      model: this.modelId,
      text,
      addSpecialTokens: options.addSpecialTokens ?? false,
    });
  }

  /** Decodes token ids into text. */
  detokenize(
    ids: ArrayLike<number>,
    options: { skipSpecialTokens?: boolean } = {},
  ): Promise<string> {
    return this.client.request<string>({
      type: "detokenize",
      model: this.modelId,
      ids: Uint32Array.from(ids),
      skipSpecialTokens: options.skipSpecialTokens ?? false,
    });
  }

  /**
   * Renders a conversation with the chat template, ending with the header of
   * a new assistant turn. `templateKwargs` are passed to the template (e.g.
   * `{ enable_thinking: false }`).
   */
  renderChat(
    messages: readonly ChatInputMessage[],
    templateKwargs: Readonly<Record<string, unknown>> = {},
  ): Promise<string> {
    return this.client.request<string>({
      type: "renderChat",
      model: this.modelId,
      messages: wireMessages(checkMessages(messages)),
      templateKwargs,
    });
  }
}

/** A loaded model. Its own `chat`/`generate` use a default session. */
export class Model extends Conversation {
  #info: ModelInfo;
  readonly #base: { readonly fetch?: FetchFile; readonly cacheDir?: string };
  readonly #sessions = new Set<Session>();
  #unloaded = false;
  protected readonly sessionId = undefined;

  readonly #ownsEngine: boolean;

  /**
   * @internal `base` holds what later reads of the model's own files need:
   * the custom store of a `fetch` source and the Node cache directory.
   * `ownsEngine` is false for a model loaded into a shared engine.
   */
  constructor(
    client: EngineClient,
    modelId: number,
    info: ModelInfo,
    base: { readonly fetch?: FetchFile; readonly cacheDir?: string } = {},
    ownsEngine = true,
  ) {
    super(client, modelId);
    this.#info = info;
    this.#base = base;
    this.#ownsEngine = ownsEngine;
  }

  protected get hasChatTemplate(): boolean {
    return this.#info.hasChatTemplate;
  }

  protected get checkpoint(): CheckpointTraits {
    return checkpointTraits(this.#info);
  }

  protected get vision(): ModelInfo["vision"] {
    return this.#info.vision;
  }

  protected onLength(): void {}

  /** Architecture, sizes, quant, backend and the files loaded (with SHA-256). */
  info(): ModelInfo {
    return this.#info;
  }

  /** Clears the default session's cache. */
  async reset(): Promise<void> {
    await this.client.request({ type: "reset", model: this.modelId });
  }

  /**
   * Applies a PEFT LoRA adapter (`adapter_config.json` and
   * `adapter_model.safetensors`, as published on the Hub), replacing the
   * adapter applied before, if any, in the model's `adapterMode` (see
   * {@link AdapterMode}): unmerged (the default), its small f32 factors are
   * uploaded beside the weights; merged, the affected base matrices are
   * read again from the model's source and merged in f32 before
   * quantization.
   *
   * Rejects with `INVALID_ADAPTER`, leaving the model unchanged, when the
   * adapter does not fit the model (a module it does not have, other
   * shapes, or a target without weights). Every session (the default one
   * included) starts over at its next call.
   *
   * ```ts
   * const lora = await model.applyAdapter("user/my-lora", { scale: 0.8 });
   * console.log(lora.modules.length, "modules adapted");
   * ```
   */
  async applyAdapter(source: AdapterSource, options: ApplyAdapterOptions = {}): Promise<LoraInfo> {
    const adapter = normalizeAdapterSource(source, options.revision);
    checkScale(options.scale);
    const lora = await this.client.request<WireLoraResult>(
      {
        type: "applyAdapter",
        model: this.modelId,
        source: toWire(adapter, options.token),
        options: {
          ...(options.scale === undefined ? {} : { scale: options.scale }),
          ...(this.#base.cacheDir === undefined ? {} : { cacheDir: this.#base.cacheDir }),
        },
      },
      {
        ...(options.onProgress === undefined ? {} : { onProgress: options.onProgress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(this.#base.fetch === undefined ? {} : { onRead: this.#base.fetch }),
        ...(adapter.kind === "fetch" ? { onAdapterRead: adapter.fetch } : {}),
      },
    );
    this.#info = { ...this.#info, lora };
    return lora;
  }

  /**
   * Removes the LoRA adapter, restoring the base weights exactly (the
   * logits are bit-identical to those of the base model). Resolves to the
   * adapter removed, or `undefined` when there was none.
   */
  async removeAdapter(options: { readonly signal?: AbortSignal } = {}): Promise<LoraInfo | undefined> {
    const removed = await this.client.request<WireLoraResult | null>(
      { type: "removeAdapter", model: this.modelId },
      {
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(this.#base.fetch === undefined ? {} : { onRead: this.#base.fetch }),
      },
    );
    const { lora: _lora, ...info } = this.#info;
    void _lora;
    this.#info = info;
    return removed ?? undefined;
  }

  /** Answer typed questions without generating text. A trained head is used
   * by default; any causal LM can explicitly opt in to uncalibrated scoring.
   * The call leaves existing sessions untouched.
   */
  async decide(request: DecisionRequest, options: DecisionOptions = {}): Promise<DecisionResult[]> {
    if (options.mode === "lm-scoring") {
      if (this.#info.embedding !== undefined || this.#info.speech !== undefined) {
        throw new WebslmError("INVALID_ARGUMENT", "lm-scoring requires a causal language model");
      }
    } else if (this.#info.decision?.kind !== "head") {
      throw new WebslmError("INVALID_ARGUMENT", "this model has no decision head; opt in to lm-scoring on a causal LM");
    }
    return this.client.request<DecisionResult[]>(
      {
        type: "decide", model: this.modelId, request,
        options: {
          ...(options.mode === undefined ? {} : { mode: options.mode }),
          ...(options.reduction === undefined ? {} : { reduction: options.reduction }),
        },
      },
      options.signal === undefined ? {} : { signal: options.signal },
    );
  }

  /**
   * Embeds texts with an encoder (an embedding model: BERT, ModernBERT,
   * model2vec; see {@link ModelInfo.embedding}): one vector per text,
   * pooled and normalized as the checkpoint's sentence-transformers
   * settings say unless `options` say otherwise. Texts longer than the
   * model's limit are cut. Rejects with `UNSUPPORTED_TASK` on a language
   * model.
   *
   * ```ts
   * const model = await loadModel("sentence-transformers/all-MiniLM-L6-v2");
   * const { vectors } = await model.embed(["A cat sleeps.", "A kitten naps."]);
   * const cosine = vectors[0].reduce((s, v, i) => s + v * vectors[1][i], 0);
   * ```
   */
  async embed(texts: string | readonly string[], options: EmbedOptions = {}): Promise<Embeddings> {
    const list = typeof texts === "string" ? [texts] : [...texts];
    if (list.some((t) => typeof t !== "string")) {
      throw new WebslmError("INVALID_ARGUMENT", "embed takes a string or an array of strings");
    }
    if (this.#info.embedding === undefined) {
      const kind = this.#info.speech === undefined ? "a language model" : "a speech recognition model";
      throw new WebslmError(
        "UNSUPPORTED_TASK",
        `${this.#info.repo ?? this.#info.modelType} is ${kind}; embed needs an embedding model`,
      );
    }
    const result = await this.client.request<WireEmbedResult>(
      {
        type: "embed",
        model: this.modelId,
        texts: list,
        options: {
          ...(options.pooling === undefined ? {} : { pooling: options.pooling }),
          ...(options.normalize === undefined ? {} : { normalize: options.normalize }),
        },
      },
      options.signal === undefined ? {} : { signal: options.signal },
    );
    const { data, dimensions } = result;
    const vectors = list.map((_, i) => data.subarray(i * dimensions, (i + 1) * dimensions));
    return { vectors, data, dimensions, tokens: Array.from(result.tokens) };
  }

  /**
   * Transcribes speech with a speech recognition model (Whisper; see
   * {@link ModelInfo.speech}), 30 s at a time, decoding greedily as
   * `transformers` does. `audio` is mono PCM (`Float32Array`, at
   * `options.sampleRate`, 16 kHz by default) or an audio file: WAV
   * everywhere, any format the browser decodes in a page (see
   * {@link AudioInput}). The language is detected unless given;
   * `task: "translate"` translates into English. Rejects with
   * `UNSUPPORTED_TASK` on other models, and with `ABORTED` when
   * `options.signal` fires.
   *
   * ```ts
   * const model = await loadModel("openai/whisper-tiny");
   * const file = await fetch("/speech.mp3").then((r) => r.blob());
   * const { text, language } = await model.transcribe(file, { onToken: (t) => output.append(t) });
   * ```
   */
  async transcribe(audio: AudioInput, options: TranscribeOptions = {}): Promise<Transcription> {
    if (this.#info.speech === undefined) {
      throw new WebslmError(
        "UNSUPPORTED_TASK",
        `${this.#info.repo ?? this.#info.modelType} is not a speech recognition model; transcribe needs one (Whisper)`,
      );
    }
    if (options.task !== undefined && options.task !== "transcribe" && options.task !== "translate") {
      throw new WebslmError("INVALID_ARGUMENT", 'task must be "transcribe" or "translate"');
    }
    if (isAborted(options.signal)) throw abortError(options.signal);
    const prepared = await prepareAudio(audio, options.sampleRate);
    const onToken = options.onToken;
    const result = await this.client.request<WireTranscription>(
      {
        type: "transcribe",
        model: this.modelId,
        audio: prepared.audio,
        options: {
          ...(options.language === undefined ? {} : { language: options.language }),
          ...(options.task === undefined ? {} : { task: options.task }),
          ...(options.maxNewTokens === undefined ? {} : { maxNewTokens: options.maxNewTokens }),
          ...(prepared.sampleRate === undefined ? {} : { sampleRate: prepared.sampleRate }),
        },
      },
      {
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(onToken === undefined ? {} : { onDelta: (delta) => onToken(delta.text) }),
      },
    );
    if (result.stopped && isAborted(options.signal)) throw abortError(options.signal);
    return {
      text: result.text,
      ...(result.language === null ? {} : { language: result.language }),
      duration: result.duration,
      segments: result.segments,
      tokens: result.tokens,
    };
  }

  /**
   * Trains LoRA factors (or dense deltas) of chosen layers on token
   * sequences, everything else frozen, and resolves to the trained delta
   * as PEFT adapter files. Llama-like models only (Llama, SmolLM2).
   *
   * The trainer loads its own f32 copy of the weights from the model's
   * source, on WebGPU when there is one (`device`), and drops it at the
   * end: this model is left unchanged until the files are applied with
   * {@link Model.applyAdapter} (whose `scale` multiplies the delta). Each
   * step draws `batchSize` sequences from each group, minimizes
   * `ce · cross-entropy + kl · KL(teacher ‖ model)` with AdamW and calls
   * `onStep`. Rejects with `UNSUPPORTED_MODEL` for other architectures,
   * and with `ABORTED` when `options.signal` fires.
   *
   * ```ts
   * const result = await model.train({
   *   steps: 200,
   *   params: { method: "lora", rank: 8, targets: ["q_proj", "v_proj"] },
   *   optimizer: { lr: 1e-3, warmupSteps: 10 },
   *   dataset: texts.map((text) => ({ text })),
   *   onStep: (s) => console.log(s.step, s.loss),
   * });
   * await model.applyAdapter({ files: result.files }, { scale: 0.5 });
   * ```
   */
  async train(options: TrainOptions): Promise<TrainResult> {
    const wireOptions = wireTrainOptions(options);
    if (isAborted(options.signal)) throw abortError(options.signal);
    const groups = await wireTrainGroups(options, (text) => this.tokenize(text, { addSpecialTokens: true }));
    const onStep = options.onStep;
    const baseModel = options.baseModel ?? this.#info.repo;
    const result = await this.client.request<WireTrainResult>(
      {
        type: "train",
        model: this.modelId,
        options: wireOptions,
        steps: options.steps,
        groups,
        ...(options.format === undefined ? {} : { format: options.format }),
        ...(baseModel === undefined ? {} : { baseModel }),
      },
      {
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(this.#base.fetch === undefined ? {} : { onRead: this.#base.fetch }),
        ...(onStep === undefined ? {} : { onTrainStep: onStep }),
      },
    );
    const { info } = result;
    return {
      files: result.files,
      steps: result.steps,
      method: info.method,
      trainableParameters: info.trainableParameters,
      modules: info.modules,
      device: info.device,
      ...(info.deviceNote === undefined ? {} : { deviceNote: info.deviceNote }),
    };
  }

  /** Starts an independent session (its own KV cache) for low-level use. */
  async session(): Promise<Session> {
    const id = await this.client.request<number>({ type: "createSession", model: this.modelId });
    const session = new Session(this.client, this.modelId, id, this.#info, () =>
      this.#sessions.delete(session),
    );
    this.#sessions.add(session);
    return session;
  }

  /**
   * Frees the model and stops its worker (unless it runs in a shared
   * {@link EngineHandle}). Every later call rejects with `DISPOSED`.
   */
  async unload(): Promise<void> {
    if (this.#unloaded) return;
    this.#unloaded = true;
    try {
      await this.client.request({ type: "unload", model: this.modelId });
    } catch {
      // The worker may already be gone.
    }
    if (this.#ownsEngine) await this.client.terminate();
  }
}

/**
 * An independent conversation over a model, with low-level access for
 * callers that pick tokens themselves: teacher-forced `score`, `step`,
 * logits and hidden states.
 */
export class Session extends Conversation {
  protected readonly sessionId: number;
  readonly #info: ModelInfo;
  readonly #onDispose: () => void;
  #length = 0;

  /** @internal */
  constructor(
    client: EngineClient,
    modelId: number,
    sessionId: number,
    info: ModelInfo,
    onDispose: () => void,
  ) {
    super(client, modelId);
    this.sessionId = sessionId;
    this.#info = info;
    this.#onDispose = onDispose;
  }

  protected get hasChatTemplate(): boolean {
    return this.#info.hasChatTemplate;
  }

  protected get checkpoint(): CheckpointTraits {
    return checkpointTraits(this.#info);
  }

  protected get vision(): ModelInfo["vision"] {
    return this.#info.vision;
  }

  protected onLength(length: number): void {
    this.#length = length;
  }

  /** Positions in the cache (as of the last completed call). */
  get length(): number {
    return this.#length;
  }

  /** Teacher-forced pass: appends `ids` to the cache and returns logits and hidden states. */
  async score(ids: ArrayLike<number>, options: ScoreOptions = {}): Promise<ScoreOutput> {
    const result = await this.client.request<WireScoreResult>(
      {
        type: "score",
        model: this.modelId,
        session: this.sessionId,
        ids: Uint32Array.from(ids),
        options: {
          ...(options.logits === undefined ? {} : { logits: options.logits }),
          ...(options.hiddenStates === undefined ? {} : { hiddenStates: [...options.hiddenStates] }),
        },
      },
      options.signal === undefined ? {} : { signal: options.signal },
    );
    this.#length = result.length;
    return result;
  }

  /** One decode step with a token the caller picked. */
  async step(id: number, options: StepOptions = {}): Promise<ScoreOutput> {
    const result = await this.client.request<WireScoreResult>(
      {
        type: "step",
        model: this.modelId,
        session: this.sessionId,
        token: id,
        options: {
          ...(options.logits === undefined ? {} : { logits: options.logits }),
          ...(options.hiddenStates === undefined ? {} : { hiddenStates: [...options.hiddenStates] }),
        },
      },
      options.signal === undefined ? {} : { signal: options.signal },
    );
    this.#length = result.length;
    return result;
  }

  /**
   * A new session holding a copy of this one's cache: both continue from
   * the same computed prefix (generate or score several continuations
   * without recomputing it).
   */
  async fork(): Promise<Session> {
    const id = await this.client.request<number>({
      type: "forkSession",
      model: this.modelId,
      session: this.sessionId,
    });
    const fork = new Session(this.client, this.modelId, id, this.#info, () => {});
    fork.#length = this.#length;
    return fork;
  }

  /**
   * Log-probabilities of several continuations of one prefix: entry `i`
   * holds one value per token of `continuations[i]`, given the prefix and
   * the tokens before it. The prefix runs through the model once (not at
   * all when the session already holds it, but for its last token); the
   * session then holds the prefix.
   */
  async scoreContinuations(
    prefix: ArrayLike<number>,
    continuations: readonly ArrayLike<number>[],
  ): Promise<Float32Array[]> {
    const scores = await this.client.request<Float32Array[]>({
      type: "scoreContinuations",
      model: this.modelId,
      session: this.sessionId,
      prefix: Uint32Array.from(prefix),
      continuations: continuations.map((c) => Array.from(c)),
    });
    this.#length = prefix.length;
    return scores;
  }

  /**
   * Context shift: drops `drop` cached positions after the first `keep`
   * and recomputes the rest, so a long conversation keeps going (see also
   * the `contextShift` generation option).
   */
  async shiftContext(keep: number, drop: number): Promise<void> {
    this.#length = await this.client.request<number>({
      type: "shiftContext",
      model: this.modelId,
      session: this.sessionId,
      keep,
      drop,
    });
  }

  /**
   * Keeps the first `length` positions. Recurrent models (LFM2, LFM3, Qwen3.5) recompute their
   * state for those positions, which costs a prefill of `length` tokens.
   */
  async truncate(length: number): Promise<void> {
    this.#length = await this.client.request<number>({
      type: "truncate",
      model: this.modelId,
      session: this.sessionId,
      length,
    });
  }

  /** Empties the cache. */
  async reset(): Promise<void> {
    await this.client.request({ type: "reset", model: this.modelId, session: this.sessionId });
    this.#length = 0;
  }

  /** Frees the session's cache. */
  async dispose(): Promise<void> {
    this.#onDispose();
    await this.client.request({ type: "disposeSession", model: this.modelId, session: this.sessionId });
  }
}

/** A model family. */
export interface ModelFamily {
  readonly name: string;
  /** `model_type` in `config.json`, when known. */
  readonly modelType?: string;
  readonly modality: "text" | "vision-language";
  /** A checkpoint the family is validated against. */
  readonly exampleRepo?: string;
  readonly status: "planned" | "supported";
}

/** Model families: supported today and on the roadmap. */
export const MODEL_FAMILIES: readonly ModelFamily[] = [
  {
    name: "SmolLM2",
    modelType: "llama",
    modality: "text",
    exampleRepo: "HuggingFaceTB/SmolLM2-135M-Instruct",
    status: "supported",
  },
  {
    name: "Qwen3",
    modelType: "qwen3",
    modality: "text",
    exampleRepo: "Qwen/Qwen3-0.6B",
    status: "supported",
  },
  {
    name: "LFM2 / LFM2.5",
    modelType: "lfm2",
    modality: "text",
    exampleRepo: "LiquidAI/LFM2.5-350M",
    status: "supported",
  },
  {
    name: "Qwen3.5",
    modelType: "qwen3_5",
    // Images and videos too: its checkpoints hold the vision tower.
    modality: "vision-language",
    exampleRepo: "Qwen/Qwen3.5-0.8B",
    status: "supported",
  },
  {
    name: "LFM3",
    modelType: "lfm3",
    modality: "text",
    exampleRepo: "LiquidAI/LFM3-1.7B",
    status: "supported",
  },
  {
    name: "SmolVLM / SmolVLM2",
    modelType: "idefics3",
    modality: "vision-language",
    exampleRepo: "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
    status: "supported",
  },
  {
    name: "LFM2-VL / LFM2.5-VL",
    modelType: "lfm2_vl",
    modality: "vision-language",
    exampleRepo: "LiquidAI/LFM2.5-VL-450M",
    status: "supported",
  },
];
