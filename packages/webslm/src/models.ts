/** Public model API: {@link loadModel}, {@link Model} and {@link Session}. */

import { EngineClient } from "./client.js";
import { WebslmError, abortError, isAborted, toWebslmError } from "./errors.js";
import type {
  LoadResult,
  WireGenerateOptions,
  WireGenerationResult,
  WireScoreResult,
  WireSource,
} from "./protocol.js";
import { isNode } from "./runtime.js";
import type {
  ChatMessage,
  ChatStream,
  CompletionOptions,
  Device,
  FetchFile,
  GenerateOptions,
  GenerationResult,
  LoadModelOptions,
  ModelInfo,
  ModelSource,
  Quant,
  ScoreOptions,
  ScoreOutput,
  StepOptions,
} from "./types.js";

const QUANTS: readonly Quant[] = ["q8", "q4", "f32"];

/** Resolves `device` to the backend that will run, or throws. */
export function resolveDevice(device: Device | undefined): "cpu" {
  switch (device ?? "auto") {
    case "auto":
    case "cpu":
      return "cpu";
    case "webgpu":
      throw new WebslmError(
        "UNSUPPORTED_DEVICE",
        'the WebGPU backend is not yet available in this release; use device "cpu" or "auto"',
      );
    default:
      throw new WebslmError("INVALID_ARGUMENT", `unknown device "${String(device)}"`);
  }
}

/** Normalized form of a {@link ModelSource}. */
export type NormalizedSource =
  | { readonly kind: "hub"; readonly repo: string; readonly revision?: string; readonly hubUrl?: string }
  | { readonly kind: "files"; readonly files: NonNullable<Extract<ModelSource, { files: unknown }>["files"]> }
  | { readonly kind: "fetch"; readonly fetch: FetchFile };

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
    if (!("config.json" in files)) {
      throw new WebslmError("INVALID_ARGUMENT", "`files` must include config.json");
    }
    return { kind: "files", files };
  }
  if (typeof source.fetch !== "function") {
    throw new WebslmError("INVALID_ARGUMENT", "`fetch` must be a function");
  }
  return { kind: "fetch", fetch: source.fetch };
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
 * Hub checkpoints are downloaded once into the cache (OPFS in browsers,
 * `~/.cache/webslm` in Node) and read from it afterwards, without network.
 */
export async function loadModel(
  source: string | ModelSource,
  options: LoadModelOptions = {},
): Promise<Model> {
  const device = resolveDevice(options.device);
  const quant = options.quant ?? "q8";
  if (!QUANTS.includes(quant)) {
    throw new WebslmError("INVALID_ARGUMENT", `quant must be one of ${QUANTS.join(", ")}`);
  }
  const normalized = normalizeSource(source, options.revision);
  if (isAborted(options.signal)) throw abortError(options.signal);
  if (normalized.kind === "hub" && !isNode()) requestPersistentStorage();

  const client = await EngineClient.start(options.worker === false ? { worker: false } : {});
  let wire: WireSource;
  switch (normalized.kind) {
    case "hub":
      wire = {
        kind: "hub",
        repo: normalized.repo,
        ...(normalized.revision === undefined ? {} : { revision: normalized.revision }),
        ...(normalized.hubUrl === undefined ? {} : { hubUrl: normalized.hubUrl }),
        ...(options.token === undefined ? {} : { token: options.token }),
      };
      break;
    case "files":
      wire = { kind: "files", files: normalized.files };
      break;
    case "fetch":
      wire = { kind: "fetch" };
      break;
  }
  try {
    const result = await client.request<LoadResult>(
      {
        type: "load",
        source: wire,
        options: {
          quant,
          ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
          ...(options.cacheDir === undefined ? {} : { cacheDir: options.cacheDir }),
        },
      },
      {
        ...(options.onProgress === undefined ? {} : { onProgress: options.onProgress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(normalized.kind === "fetch" ? { onRead: normalized.fetch } : {}),
      },
    );
    return new Model(client, result.model, { ...result.info, device });
  } catch (error) {
    await client.terminate().catch(() => {});
    if (isAborted(options.signal)) throw abortError(options.signal);
    throw toWebslmError(error);
  }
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
  return out;
}

function checkMessages(messages: readonly ChatMessage[]): ChatMessage[] {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new WebslmError("INVALID_ARGUMENT", "messages must be a non-empty array");
  }
  return messages.map((m) => {
    if (typeof m?.role !== "string" || typeof m.content !== "string") {
      throw new WebslmError("INVALID_ARGUMENT", "each message needs a string `role` and `content`");
    }
    return { role: m.role, content: m.content };
  });
}

/** Shared implementation of a streamed generation. */
class GenerationStream implements ChatStream {
  readonly result: Promise<GenerationResult>;
  readonly #queue: string[] = [];
  #wake: (() => void) | undefined;
  #done = false;
  #error: unknown;
  readonly #stop: () => void;

  constructor(
    run: (onDelta: (text: string) => void) => Promise<WireGenerationResult>,
    stop: () => void,
    signal?: AbortSignal,
  ) {
    this.#stop = stop;
    const onAbort = () => this.stop();
    if (isAborted(signal)) queueMicrotask(onAbort);
    signal?.addEventListener("abort", onAbort, { once: true });
    this.result = run((text) => {
      if (text === "") return;
      this.#queue.push(text);
      this.#notify();
    })
      .then((r) => {
        const { length: _length, ...rest } = r;
        void _length;
        return rest;
      })
      .catch((error: unknown) => {
        this.#error = toWebslmError(error);
        throw this.#error;
      })
      .finally(() => {
        signal?.removeEventListener("abort", onAbort);
        this.#done = true;
        this.#notify();
      });
    // Iterating is enough: a caller that never awaits `result` must not see
    // an unhandled rejection.
    this.result.catch(() => {});
  }

  #notify(): void {
    const wake = this.#wake;
    this.#wake = undefined;
    wake?.();
  }

  stop(): void {
    if (!this.#done) this.#stop();
  }

  async *#iterate(): AsyncGenerator<string> {
    try {
      for (;;) {
        const next = this.#queue.shift();
        if (next !== undefined) {
          yield next;
          continue;
        }
        if (this.#done) {
          if (this.#error !== undefined) throw this.#error;
          return;
        }
        await new Promise<void>((resolve) => {
          this.#wake = resolve;
        });
      }
    } finally {
      // `break` out of a for-await loop stops the generation.
      this.stop();
    }
  }

  [Symbol.asyncIterator](): AsyncIterator<string> {
    return this.#iterate();
  }
}

/** Operations shared by {@link Model} (its default session) and {@link Session}. */
abstract class Conversation {
  protected readonly client: EngineClient;
  protected readonly modelId: number;
  protected abstract readonly sessionId: number | undefined;
  protected abstract readonly hasChatTemplate: boolean;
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
  chat(messages: readonly ChatMessage[], options: GenerateOptions = {}): ChatStream {
    const checked = checkMessages(messages);
    return this.#stream(
      { type: "chat", messages: checked },
      wireOptions(options),
      options.signal,
    );
  }

  /**
   * Generates a whole answer. A string prompt is sent as a user message when
   * the checkpoint has a chat template (pass `raw: true` to complete it as
   * plain text); an array is a conversation. Rejects with `ABORTED` when the
   * signal fires.
   */
  async generate(
    prompt: string | readonly ChatMessage[],
    options: CompletionOptions = {},
  ): Promise<string> {
    let stream: ChatStream;
    if (typeof prompt !== "string") stream = this.chat(prompt, options);
    else if (options.raw === true || !this.hasChatTemplate) {
      stream = this.#stream({ type: "generate", prompt }, wireOptions(options), options.signal);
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
    body: { type: "chat"; messages: ChatMessage[] } | { type: "generate"; prompt: string },
    options: WireGenerateOptions,
    signal: AbortSignal | undefined,
  ): ChatStream {
    const session = this.sessionId === undefined ? {} : { session: this.sessionId };
    // Stopping aborts the request; the engine then ends the generation
    // normally, with `finishReason: "aborted"`.
    const controller = new AbortController();
    return new GenerationStream(
      async (onDelta) => {
        const result = await this.client.request<WireGenerationResult>(
          { ...body, model: this.modelId, ...session, options },
          { onDelta, signal: controller.signal },
        );
        this.onLength(result.length);
        return result;
      },
      () => controller.abort(),
      signal,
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
    messages: readonly ChatMessage[],
    templateKwargs: Readonly<Record<string, unknown>> = {},
  ): Promise<string> {
    return this.client.request<string>({
      type: "renderChat",
      model: this.modelId,
      messages: checkMessages(messages),
      templateKwargs,
    });
  }
}

/** A loaded model. Its own `chat`/`generate` use a default session. */
export class Model extends Conversation {
  readonly #info: ModelInfo;
  readonly #sessions = new Set<Session>();
  #unloaded = false;
  protected readonly sessionId = undefined;

  /** @internal */
  constructor(client: EngineClient, modelId: number, info: ModelInfo) {
    super(client, modelId);
    this.#info = info;
  }

  protected get hasChatTemplate(): boolean {
    return this.#info.hasChatTemplate;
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

  /** Starts an independent session (its own KV cache) for low-level use. */
  async session(): Promise<Session> {
    const id = await this.client.request<number>({ type: "createSession", model: this.modelId });
    const session = new Session(this.client, this.modelId, id, this.#info, () =>
      this.#sessions.delete(session),
    );
    this.#sessions.add(session);
    return session;
  }

  /** Frees the model and stops its worker. Every later call rejects with `DISPOSED`. */
  async unload(): Promise<void> {
    if (this.#unloaded) return;
    this.#unloaded = true;
    try {
      await this.client.request({ type: "unload", model: this.modelId });
    } catch {
      // The worker may already be gone.
    }
    await this.client.terminate();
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

  /** Keeps the first `length` positions (recurrent models such as LFM2 can only `reset`). */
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
  { name: "Qwen3.5", modality: "text", status: "planned" },
  { name: "LFM3", modality: "text", status: "planned" },
  {
    name: "SmolVLM",
    modelType: "idefics3",
    modality: "vision-language",
    exampleRepo: "HuggingFaceTB/SmolVLM-256M-Instruct",
    status: "planned",
  },
];
