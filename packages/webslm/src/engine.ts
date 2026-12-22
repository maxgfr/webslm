/**
 * The engine side of the worker protocol: owns the WebAssembly instance,
 * the loaded models and their sessions, and answers {@link Request}s.
 *
 * It runs in a dedicated Worker in browsers, a `worker_threads` worker in
 * Node, or on the calling thread when `worker: false`. One engine can hold
 * several models, each with several sessions.
 *
 * A model keeps reading its source after the load: applying or removing a
 * LoRA adapter reads the affected base matrices again. Reads of a `fetch`
 * source are forwarded to the page under the request being served.
 *
 * In Node, a model runs on the native engine (the Node-API addon, downloaded on first use
 * and verified, see `native.ts`) when it is available, the source is a hub model and `backend` allows it; otherwise
 * on the WebAssembly engine. Both take the same options and report the same
 * descriptions: the requests below are served the same way for both.
 */

import type { WasmImageModel, WasmModel, WasmSession, WasmTrainer } from "../wasm/simd/webslm_wasm.js";
import { openStore, type CacheStore, type CacheWriter } from "./cache/index.js";
import { weightCachePath } from "./cache/models.js";
import { DEFAULT_PREFIX_CACHE_BYTES, PREFIX_CACHE_DIR, PrefixKvStore } from "./cache/prefix.js";
import { prepareHubCheckpoint } from "./download.js";
import { WebslmError, abortError, deserializeError, serializeError } from "./errors.js";
import { SAFETENSORS_INDEX, isGgufFile, pickGgufFile } from "./hub.js";

/** Whether a read is of the weights (safetensors or GGUF), for progress. */
function isWeightFile(path: string): boolean {
  return (path.endsWith(".safetensors") && path !== SAFETENSORS_INDEX) || isGgufFile(path);
}

/**
 * The GGUF file a source loads: the one it names, else the preferred one of
 * a file list without safetensors weights (a GGUF repository).
 */
function ggufFileOf(source: WireSource, opened: { readonly list?: readonly string[] }): string | undefined {
  if (source.file !== undefined) return source.file;
  const list = opened.list ?? [];
  return list.some((f) => f.endsWith(".safetensors")) ? undefined : pickGgufFile(list);
}
import type { ImageModelInfo } from "./image.js";
import type {
  ImageLoadResult,
  LoadResult,
  Request,
  WireLoadOptions,
  Response,
  WireEmbedResult,
  WireTranscription,
  WireGenerationResult,
  WireImageLoadOptions,
  WireImageResult,
  WireLoraResult,
  WireScoreResult,
  WireSource,
} from "./protocol.js";
import { scoreTransferables } from "./protocol.js";
import type {
  NativeAddon,
  NativeCancelToken,
  NativeImageModel,
  NativeModel,
  NativeModelInfo,
  NativeSession,
  NativeTrainer,
} from "./native.js";
import { installNodeWebWorker, nodePoolAvailable } from "./node-web-worker.js";
import { installPoolWorkerFactory } from "./pool.js";
import { importNode, isNode, now, yieldToEventLoop } from "./runtime.js";
import type { TrainStep, WireTrainResult } from "./train.js";
import type {
  Activations,
  Backend,
  CpuInfo,
  DecisionResult,
  FileData,
  LoadedFile,
  LoadProgress,
  LoraInfo,
  ModelInfo,
  WeightCacheInfo,
} from "./types.js";
import {
  defaultThreadCount,
  type FlavourBindings,
  importFlavour,
  readFlavourModule,
  resolveFlavour,
  selectWasmFlavour,
  type WasmFlavour,
} from "./wasm-flavour.js";

/** Incremental SHA-256 (the wasm `Sha256Hasher`, or Node's own). */
interface Hasher {
  update(bytes: Uint8Array): void;
  /** Hex digest of everything fed so far; resets the hasher. */
  finish(): string;
  free(): void;
}

/** Third argument of the wasm token callback. */
interface TokenInfo {
  readonly logprob?: number;
  readonly topLogprobs?: readonly (readonly [number, number])[];
  readonly forced?: boolean;
}

/** How the engine talks back to the page. */
export interface EngineHost {
  post(message: Response, transfer?: Transferable[]): void;
}

type Reader = (path: string, start?: number, end?: number) => Promise<Uint8Array | null>;

/** The request a model's source reads currently serve. */
interface ActiveRequest {
  id: number;
  signal: AbortSignal;
}

/** A model on one of the engines; both answer the same calls. */
type ModelHandle =
  | { readonly runtime: "wasm"; readonly model: WasmModel }
  | { readonly runtime: "native"; readonly model: NativeModel; readonly addon: NativeAddon };

type SessionHandle = WasmSession | NativeSession;

/** A text-to-image pipeline on one of the engines. */
type ImageHandle =
  | { readonly runtime: "wasm"; readonly model: WasmImageModel }
  | { readonly runtime: "native"; readonly model: NativeImageModel; readonly addon: NativeAddon };

interface LoadedImageModel {
  readonly handle: ImageHandle;
  /** Generations run one at a time, in order. */
  queue: Promise<unknown>;
}

interface LoadedModel {
  readonly handle: ModelHandle;
  readonly sessions: Map<number, SessionHandle>;
  info: ModelInfo;
  /** Where reads of the model's source report progress and forward `fetch` reads. */
  readonly active: ActiveRequest;
  /** Applies and removals of adapters, one at a time. */
  adapterQueue: Promise<unknown>;
  /** What a trainer loads the weights from: the source opened (WebAssembly engine) or the checkpoint directory (native). */
  readonly trainSource?: OpenedSource;
  readonly trainDir?: string;
  readonly threads?: number;
  /** The persistent prefix cache of a WebAssembly model, closed on unload. */
  readonly prefixStore?: PrefixKvStore;
}

/** A source opened for the engine: reads, and what is known of its files. */
interface OpenedSource {
  readonly read: Reader;
  readonly list?: string[];
  readonly sizes: Map<string, number>;
  readonly hashes: Map<string, string>;
  readonly repo?: string;
  readonly revision?: string;
  readonly fromCache: boolean;
  /** Why another GGUF file than the repository's default is used ({@link ModelInfo.fileNote}). */
  readonly fileNote?: string;
  /** The store a hub checkpoint was downloaded to. */
  readonly store?: CacheStore;
}

/** What the engine reports about the converted-weight cache. */
interface WasmWeightCacheOutcome {
  readonly status: "hit" | "written" | "failed" | "unused";
  readonly weights: number;
  readonly bytes: number;
  readonly misses: number;
}

/** The converted-weight cache of one load, on the JavaScript side. */
interface OpenedWeightCache {
  readonly handle: InstanceType<EngineWasm["bindings"]["JsWeightCache"]>;
  /** Commits or discards the file, from what the load reports. */
  settle(outcome: WasmWeightCacheOutcome): Promise<WeightCacheInfo>;
  /** Discards a file being written (the load failed). */
  abort(): Promise<void>;
}

/** Whether `WEBSLM_QUANT_CACHE=0` turns the converted-weight cache off (Node). */
function weightCacheDisabledByEnv(): boolean {
  const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env;
  return env?.["WEBSLM_QUANT_CACHE"]?.trim() === "0";
}

/** The instantiated engine: its bindings and how it runs. */
export interface EngineWasm {
  readonly bindings: FlavourBindings;
  readonly flavour: WasmFlavour;
  /** Threads the CPU kernels use (1 unless `flavour` is `"threads"`). */
  readonly threads: number;
  /** Why `flavour` is not the one preferred (builds that are not installed). */
  readonly note?: string;
}

/** How {@link initEngineWasm} instantiates the engine. */
export interface EngineWasmOptions {
  /** Defaults to {@link selectWasmFlavour}. */
  readonly flavour?: WasmFlavour;
  /** Size of the `threads` pool; defaults to {@link defaultThreadCount}. */
  readonly threads?: number;
  /** The `.wasm` module, instead of the file shipped with the flavour. */
  readonly source?: BufferSource | URL | string;
}

let wasmReady: Promise<EngineWasm> | undefined;

/** Where {@link initEngineWasm} gets the builds from (tests pass their own). */
interface FlavourFiles {
  readonly load: (flavour: WasmFlavour) => Promise<FlavourBindings>;
  readonly read: (flavour: WasmFlavour) => Promise<BufferSource>;
}

/**
 * Instantiates the WebAssembly module once per realm (later calls share it,
 * whatever their options), and for the `threads` flavour starts its pool of
 * workers. Unless `flavour` asks for a build, one that cannot start (the
 * `threads` build reserves up to 4 GiB of shared memory, which a device may
 * refuse) falls back to the next simpler one.
 */
export function initEngineWasm(
  options: EngineWasmOptions = {},
  files: FlavourFiles = { load: importFlavour, read: readFlavourModule },
): Promise<EngineWasm> {
  wasmReady ??= (async () => {
    let preferred = options.flavour ?? selectWasmFlavour();
    if (isNode() && preferred === "threads") {
      if (!(await nodePoolAvailable())) {
        if (options.flavour === "threads") {
          throw new WebslmError(
            "INVALID_ARGUMENT",
            "the threads build runs from the compiled package (dist/) only",
          );
        }
        preferred = "relaxed";
      } else {
        // The threads bindings expect a Web Worker environment, even to load.
        await installNodeWebWorker();
      }
    }
    let threads = 1;
    const start = async (flavour: WasmFlavour): Promise<FlavourBindings> => {
      const bindings = await files.load(flavour);
      let source = flavour === preferred ? options.source : undefined;
      // Node's fetch cannot read file: URLs.
      if (source === undefined && isNode()) source = await files.read(flavour);
      await bindings.default(source === undefined ? undefined : { module_or_path: source });
      if (flavour === "threads" && bindings.startThreadPool !== undefined) {
        const count = options.threads ?? (await defaultThreadCount());
        installPoolWorkerFactory();
        await bindings.startThreadPool(count);
        threads = count;
      }
      return bindings;
    };
    const { flavour, bindings, note } = await resolveFlavour(preferred, options.flavour !== undefined, start);
    return { bindings, flavour, threads, ...(note === undefined ? {} : { note }) };
  })();
  wasmReady.catch(() => {
    wasmReady = undefined;
  });
  return wasmReady;
}

const FLAVOUR_NAMES: Readonly<Record<WasmFlavour, string>> = {
  simd: "SIMD128",
  relaxed: "relaxed SIMD",
  threads: "relaxed SIMD",
};

/**
 * Human-readable CPU backend, e.g. `"CPU (wasm, relaxed SIMD, 8 threads)"`,
 * `"CPU (wasm, SIMD128, 1 thread, deterministic, f32 activations)"` or
 * `"CPU (native, neon-i8mm, 10 threads)"`.
 */
export function describeCpu(cpu: CpuInfo, activations: Activations = "quantized"): string {
  const threads = cpu.threads === 1 ? "1 thread" : `${cpu.threads} threads`;
  const mode = cpu.deterministic ? ", deterministic" : "";
  const precision = activations === "f32" ? ", f32 activations" : "";
  const build = cpu.flavour === "native" ? `native, ${cpu.kernels}` : `wasm, ${FLAVOUR_NAMES[cpu.flavour]}`;
  return `CPU (${build}, ${threads}${mode}${precision})`;
}

export class Engine {
  readonly #host: EngineHost;
  readonly #models = new Map<number, LoadedModel>();
  readonly #imageModels = new Map<number, LoadedImageModel>();
  readonly #controllers = new Map<number, AbortController>();
  readonly #pendingReads = new Map<
    number,
    { resolve: (bytes: Uint8Array | null) => void; reject: (error: unknown) => void }
  >();
  #nextModel = 1;
  #nextSession = 1;
  #nextRead = 1;

  constructor(host: EngineHost) {
    this.#host = host;
  }

  /** Handles one message from the page. Answers are posted through the host. */
  handle(request: Request): void {
    if (request.type === "abort") {
      this.#controllers.get(request.target)?.abort();
      return;
    }
    if (request.type === "readResult") {
      const pending = this.#pendingReads.get(request.readId);
      if (pending === undefined) return;
      this.#pendingReads.delete(request.readId);
      if (request.error !== undefined) pending.reject(deserializeError(request.error));
      else pending.resolve(request.bytes ?? null);
      return;
    }
    const controller = new AbortController();
    this.#controllers.set(request.id, controller);
    this.#dispatch(request, controller.signal)
      .then(
        ([value, transfer]) => this.#host.post({ type: "result", id: request.id, value }, transfer),
        (error: unknown) => {
          const err = controller.signal.aborted ? abortError(controller.signal) : error;
          this.#host.post({ type: "error", id: request.id, error: serializeError(err) });
        },
      )
      .finally(() => this.#controllers.delete(request.id));
  }

  async #dispatch(request: Request, signal: AbortSignal): Promise<[unknown, Transferable[]?]> {
    switch (request.type) {
      case "load":
        return [await this.#load(request.id, request.source, request.adapter, request.options, signal)];
      case "applyAdapter":
        return [await this.#applyAdapter(request, signal)];
      case "removeAdapter":
        return [await this.#removeAdapter(request.id, request.model, signal)];
      case "chat":
      case "generate":
        return [await this.#generate(request, signal)];
      case "createSession": {
        const model = this.#model(request.model);
        const id = this.#nextSession++;
        model.sessions.set(id, await model.handle.model.createSession());
        return [id];
      }
      case "forkSession": {
        const model = this.#model(request.model);
        const fork = await this.#session(request.model, request.session).fork();
        const id = this.#nextSession++;
        model.sessions.set(id, fork);
        return [id];
      }
      case "scoreContinuations": {
        const session = this.#session(request.model, request.session);
        const runtime = this.#model(request.model).handle.runtime;
        const scores = (
          (await session.scoreContinuations(request.prefix, JSON.stringify(request.continuations))) as Float32Array[]
        ).map((a) => transferable(a, runtime));
        return [scores, scores.map((a) => a.buffer as ArrayBuffer)];
      }
      case "shiftContext": {
        const session = this.#session(request.model, request.session);
        return [(await session.shiftContext(request.keep, request.drop)) as number];
      }
      case "disposeSession": {
        const model = this.#model(request.model);
        model.sessions.get(request.session)?.free();
        model.sessions.delete(request.session);
        return [true];
      }
      case "score":
      case "step": {
        const session = this.#session(request.model, request.session);
        const options = JSON.stringify(request.options);
        const result = (await (request.type === "score"
          ? session.score(request.ids, options)
          : session.step(request.token, options))) as WireScoreResult;
        const runtime = this.#model(request.model).handle.runtime;
        const raw: WireScoreResult = {
          ...result,
          ...(result.logits === undefined ? {} : { logits: transferable(result.logits, runtime) }),
          hidden: Object.fromEntries(Object.entries(result.hidden).map(([i, a]) => [i, transferable(a, runtime)])),
        };
        return [raw, scoreTransferables(raw)];
      }
      case "truncate": {
        const session = this.#session(request.model, request.session);
        await session.truncate(request.length);
        return [session.length];
      }
      case "reset": {
        const model = this.#model(request.model);
        if (request.session === undefined) await model.handle.model.reset();
        else await this.#session(request.model, request.session).reset();
        return [0];
      }
      case "tokenize": {
        const { handle } = this.#model(request.model);
        const ids = transferable(await handle.model.tokenize(request.text, request.addSpecialTokens), handle.runtime);
        return [ids, [ids.buffer as ArrayBuffer]];
      }
      case "detokenize":
        return [
          await this.#model(request.model).handle.model.detokenize(request.ids, request.skipSpecialTokens),
        ];
      case "renderChat":
        return [
          await this.#model(request.model).handle.model.renderChat(
            JSON.stringify(request.messages),
            JSON.stringify(request.templateKwargs),
          ),
        ];
      case "decide": {
        const { handle } = this.#model(request.model);
        const result = await handle.model.decide(
          JSON.stringify(request.request), JSON.stringify(request.options),
        ) as (Omit<DecisionResult, "probs"> & { probs: number[] })[];
        const value = result.map((item) => ({ ...item, probs: Float32Array.from(item.probs) }));
        return [value, value.map((item) => item.probs.buffer)];
      }
      case "embed": {
        const { handle } = this.#model(request.model);
        const result = (await handle.model.embed(
          JSON.stringify(request.texts),
          JSON.stringify(request.options),
        )) as WireEmbedResult;
        const data = transferable(result.data, handle.runtime);
        const tokens = transferable(result.tokens, handle.runtime);
        const value: WireEmbedResult = { data, dimensions: result.dimensions, tokens };
        return [value, [data.buffer as ArrayBuffer, tokens.buffer as ArrayBuffer]];
      }
      case "loadImage":
        return [await this.#loadImage(request, signal)];
      case "generateImage": {
        const result = await this.#generateImage(request, signal);
        return [result, result.rgba.buffer instanceof ArrayBuffer ? [result.rgba.buffer] : []];
      }
      case "transcribe":
        return [await this.#transcribe(request, signal)];
      case "train":
        return [await this.#train(request, signal)];
      case "unload": {
        const image = this.#imageModels.get(request.model);
        if (image !== undefined) {
          image.handle.model.free();
          this.#imageModels.delete(request.model);
          return [true];
        }
        const model = this.#models.get(request.model);
        if (model !== undefined) {
          for (const session of model.sessions.values()) session.free();
          model.handle.model.free();
          this.#models.delete(request.model);
          await model.prefixStore?.close().catch(() => {});
        }
        return [true];
      }
      default:
        throw new WebslmError("INVALID_ARGUMENT", `unexpected request "${request.type}"`);
    }
  }

  #model(id: number): LoadedModel {
    const model = this.#models.get(id);
    if (model === undefined) throw new WebslmError("DISPOSED", "this model was unloaded");
    return model;
  }

  #session(modelId: number, sessionId: number): SessionHandle {
    const session = this.#model(modelId).sessions.get(sessionId);
    if (session === undefined) throw new WebslmError("DISPOSED", "this session was disposed");
    return session;
  }

  async #generate(
    request: Extract<Request, { type: "chat" | "generate" }>,
    signal: AbortSignal,
  ): Promise<WireGenerationResult> {
    const model = this.#model(request.model);
    if (model.handle.runtime === "native") return this.#generateNative(request, model.handle, signal);
    const target =
      request.session === undefined ? model.handle.model : (this.#session(request.model, request.session) as WasmSession);
    const started = now();
    let first: number | undefined;
    let last = started;
    const onDelta = async (text: string, token: number, info?: TokenInfo): Promise<boolean> => {
      last = now();
      first ??= last;
      this.#host.post({
        type: "delta",
        id: request.id,
        text,
        token,
        ...(info?.logprob === undefined ? {} : { logprob: info.logprob }),
        ...(info?.topLogprobs === undefined ? {} : { topLogprobs: info.topLogprobs }),
        ...(info?.forced === true ? { forced: true } : {}),
      });
      // Let `abort` messages in before the next token.
      await yieldToEventLoop();
      return !signal.aborted;
    };
    // The prompt runs in pieces, so that an abort can stop a long prefill.
    const onPrefill = async (done: number, total: number): Promise<boolean> => {
      this.#host.post({ type: "prefill", id: request.id, done, total });
      await yieldToEventLoop();
      return !signal.aborted;
    };
    const options = JSON.stringify(request.options);
    const summary = (await (request.type === "chat"
      ? request.media === undefined
        ? target.chat(JSON.stringify(request.messages), options, onDelta, onPrefill)
        : target.chatWithMedia(
            JSON.stringify(request.messages),
            options,
            request.media.meta,
            request.media.data,
            onDelta,
            onPrefill,
          )
      : target.generate(request.prompt, options, onDelta, onPrefill))) as Omit<
      WireGenerationResult,
      "timeToFirstTokenMs" | "tokensPerSecond"
    >;
    return withTimings(summary, started, first, last);
  }

  /**
   * Transcribes speech: pieces of text stream as `delta` messages (`token`
   * -1), and the signal stops the transcription before its next token.
   */
  async #transcribe(request: Extract<Request, { type: "transcribe" }>, signal: AbortSignal): Promise<WireTranscription> {
    const { handle } = this.#model(request.model);
    const options = JSON.stringify(request.options);
    const post = (text: string) => this.#host.post({ type: "delta", id: request.id, text, token: -1 });
    if (handle.runtime === "wasm") {
      const onText = async (text: string): Promise<boolean> => {
        // An empty text only asks whether to go on (between two windows).
        if (text !== "") post(text);
        // Let `abort` messages in before the next token.
        await yieldToEventLoop();
        return !signal.aborted;
      };
      return (await handle.model.transcribe(request.audio, options, onText)) as WireTranscription;
    }
    if (handle.model.transcribe === undefined) {
      throw new WebslmError("UNSUPPORTED_TASK", "this build of the native engine cannot transcribe");
    }
    const cancel: NativeCancelToken = new handle.addon.CancelToken();
    const onAbort = () => cancel.cancel();
    signal.addEventListener("abort", onAbort, { once: true });
    if (signal.aborted) cancel.cancel();
    // The result and the text come through different queues: wait for
    // every piece the result counts.
    let received = 0;
    let expected = Number.POSITIVE_INFINITY;
    let allReceived = () => {};
    const done = new Promise<void>((resolve) => {
      allReceived = resolve;
    });
    const onText = (text: string) => {
      post(text);
      received += 1;
      if (received >= expected) allReceived();
    };
    try {
      const { pieces, ...result } = (await handle.model.transcribe(request.audio, options, onText, cancel)) as
        WireTranscription & { pieces: number };
      expected = pieces;
      if (received < expected) await done;
      return result;
    } finally {
      signal.removeEventListener("abort", onAbort);
    }
  }

  /**
   * A generation on the native engine: tokens arrive from the model's thread
   * through a threadsafe function, and the signal cancels the call (before
   * its next token, or the next piece of its prompt).
   */
  async #generateNative(
    request: Extract<Request, { type: "chat" | "generate" }>,
    handle: Extract<ModelHandle, { runtime: "native" }>,
    signal: AbortSignal,
  ): Promise<WireGenerationResult> {
    const target =
      request.session === undefined ? handle.model : (this.#session(request.model, request.session) as NativeSession);
    const cancel: NativeCancelToken = new handle.addon.CancelToken();
    const onAbort = () => cancel.cancel();
    signal.addEventListener("abort", onAbort, { once: true });
    if (signal.aborted) cancel.cancel();
    const started = now();
    let first: number | undefined;
    let last = started;
    // The result and the tokens come through different queues: the result
    // waits for every token it counts, so that the stream gets them all.
    let received = 0;
    let expected = Number.POSITIVE_INFINITY;
    let allReceived = () => {};
    const done = new Promise<void>((resolve) => {
      allReceived = resolve;
    });
    const onDelta = (text: string, token: number, info: TokenInfo | null) => {
      last = now();
      first ??= last;
      this.#host.post({
        type: "delta",
        id: request.id,
        text,
        token,
        ...(info?.logprob === undefined ? {} : { logprob: info.logprob }),
        ...(info?.topLogprobs === undefined ? {} : { topLogprobs: info.topLogprobs }),
        ...(info?.forced === true ? { forced: true } : {}),
      });
      received += 1;
      if (received >= expected) allReceived();
    };
    const onPrefill = (doneTokens: number, total: number) => {
      this.#host.post({ type: "prefill", id: request.id, done: doneTokens, total });
    };
    const options = JSON.stringify(request.options);
    try {
      const summary = (await (request.type === "chat"
        ? request.media === undefined
          ? target.chat(JSON.stringify(request.messages), options, onDelta, onPrefill, cancel)
          : target.chatWithMedia(
              JSON.stringify(request.messages),
              options,
              request.media.meta,
              request.media.data,
              onDelta,
              onPrefill,
              cancel,
            )
        : target.generate(request.prompt, options, onDelta, onPrefill, cancel))) as Omit<
        WireGenerationResult,
        "timeToFirstTokenMs" | "tokensPerSecond"
      >;
      expected = summary.tokens.length;
      if (received < expected) await done;
      return withTimings(summary, started, first, last);
    } finally {
      signal.removeEventListener("abort", onAbort);
    }
  }

  /**
   * Opens a source: downloads a hub checkpoint (or adapter) into the cache,
   * hashes files held by the page, or forwards reads to the page. `active`
   * names the request reads are served for (it changes after the load).
   */
  async #openSource(
    active: ActiveRequest,
    source: WireSource,
    cacheDir: string | undefined,
    progress: (p: LoadProgress) => void,
    createHasher: () => Hasher,
    target?: "adapter" | "decoder",
  ): Promise<OpenedSource> {
    const sizes = new Map<string, number>();
    const hashes = new Map<string, string>();
    switch (source.kind) {
      case "hub": {
        const store = await openStore(cacheDir === undefined ? {} : { cacheDir });
        const hubOptions: Parameters<typeof prepareHubCheckpoint>[2] = {
          store,
          signal: active.signal,
          onProgress: progress,
          createHasher,
          ...(source.hubUrl === undefined ? {} : { hubUrl: source.hubUrl }),
          ...(source.token === undefined ? {} : { token: source.token }),
        };
        const checkpoint = await prepareHubCheckpoint(source.repo, source.revision, {
          ...hubOptions,
          ...(source.file === undefined ? {} : { file: source.file }),
        });
        for (const [file, info] of Object.entries(checkpoint.info)) {
          sizes.set(file, info.size);
          if (info.sha256 !== undefined) hashes.set(file, info.sha256);
        }
        return {
          read: checkpoint.read,
          list: [...checkpoint.files],
          sizes,
          hashes,
          repo: checkpoint.repo,
          revision: checkpoint.sha,
          fromCache: checkpoint.fromCache,
          ...(checkpoint.fileNote === undefined ? {} : { fileNote: checkpoint.fileNote }),
          store,
        };
      }
      case "files": {
        const files = source.files;
        for (const [name, data] of Object.entries(files)) {
          sizes.set(name, fileSize(data));
          if (active.signal.aborted) throw abortError(active.signal);
          hashes.set(name, await hashFile(data, createHasher));
        }
        return {
          read: async (path, start, end) => {
            const data = files[path];
            return data === undefined ? null : readFileData(data, start, end);
          },
          list: Object.keys(files),
          sizes,
          hashes,
          fromCache: true,
        };
      }
      case "fetch":
        return {
          read: (path, start, end) => this.#remoteRead(active.id, path, start, end, target),
          sizes,
          hashes,
          fromCache: false,
        };
    }
  }

  /**
   * The engine-side source of `opened`: honours the active request's
   * signal and reports the weight bytes read as the `"load"` phase.
   */
  #jsSource(
    opened: OpenedSource,
    active: ActiveRequest,
    progress: (p: LoadProgress) => void,
    bindings: EngineWasm["bindings"],
  ): { source: InstanceType<EngineWasm["bindings"]["JsSource"]>; weightTotal: number } {
    const weightFiles = (opened.list ?? []).filter(isWeightFile);
    const weightTotal = weightFiles.reduce((n, f) => n + (opened.sizes.get(f) ?? 0), 0);
    let weightRead = 0;
    let lastReport = 0;
    const read = async (path: string, start?: number, end?: number) => {
      if (active.signal.aborted) throw abortError(active.signal);
      const bytes = await opened.read(path, start, end);
      if (bytes !== null && isWeightFile(path)) {
        weightRead += bytes.length;
        const t = now();
        if (t - lastReport > 50) {
          lastReport = t;
          progress({
            phase: "load",
            file: path,
            loadedBytes: weightRead,
            totalBytes: weightTotal,
            overallLoadedBytes: weightRead,
            overallTotalBytes: weightTotal,
          });
        }
      }
      return bytes;
    };
    const list = opened.list;
    return { source: new bindings.JsSource(read, list === undefined ? undefined : () => list), weightTotal };
  }

  /**
   * The converted-weight cache of a hub checkpoint in `quant`, in the store
   * it was downloaded to: `<repo>/<sha>/quantized/<format>/weights.webslmq`,
   * the command-line tool's layout. Only OPFS and the Node cache directory
   * hold it (the Cache API keeps a file in memory until it is complete).
   */
  async #openWeightCache(
    opened: OpenedSource,
    options: WireLoadOptions,
    progress: (p: LoadProgress) => void,
    bindings: EngineWasm["bindings"],
  ): Promise<OpenedWeightCache | undefined> {
    const { store, repo, revision } = opened;
    if (
      options.weightCache === false ||
      weightCacheDisabledByEnv() ||
      store === undefined ||
      repo === undefined ||
      revision === undefined ||
      (store.kind !== "opfs" && store.kind !== "fs")
    ) {
      return undefined;
    }
    const path = weightCachePath(repo, revision, options.quant);
    const size = (await store.size(path).catch(() => undefined)) ?? 0;
    let writer: CacheWriter | undefined;
    let read = 0;
    let lastReport = 0;
    const handle = new bindings.JsWeightCache(
      `${repo}@${revision}`,
      size,
      async (start: number, end: number) => {
        const bytes = await store.read(path, start, end);
        read += bytes.length;
        const t = now();
        if (t - lastReport > 50) {
          lastReport = t;
          progress({
            phase: "load",
            file: path.split("/").pop() ?? path,
            loadedBytes: read,
            totalBytes: size,
            overallLoadedBytes: read,
            overallTotalBytes: size,
          });
        }
        return bytes;
      },
      async (chunk: Uint8Array) => {
        writer ??= await store.openWriter(path, 0);
        await writer.write(chunk);
      },
    );
    const discard = async () => {
      await writer?.abort().catch(() => {});
      await store.remove(path).catch(() => {});
    };
    return {
      handle,
      settle: async (outcome) => {
        if (outcome.status === "written" && writer !== undefined) {
          try {
            await writer.close();
            return { status: "written", bytes: outcome.bytes };
          } catch {
            await discard();
            return { status: "failed", bytes: 0 };
          }
        }
        // A damaged file (weights it holds could not be read) or a partial
        // one is removed, to be written again by the next load. Weights it
        // does not hold (an MTP head after a plain load) leave it in use.
        if (writer !== undefined || (outcome.status === "hit" && outcome.misses > 0)) await discard();
        if (outcome.status === "hit") return { status: "hit", bytes: outcome.bytes };
        return { status: outcome.status === "failed" ? "failed" : "off", bytes: 0 };
      },
      abort: async () => {
        if (writer !== undefined) await discard();
      },
    };
  }

  async #load(
    requestId: number,
    source: WireSource,
    adapterSource: WireSource | undefined,
    options: WireLoadOptions,
    signal: AbortSignal,
  ): Promise<LoadResult> {
    const started = now();
    const active: ActiveRequest = { id: requestId, signal };
    const progress = (p: LoadProgress) => this.#host.post({ type: "progress", id: active.id, progress: p });
    const native = await chooseNative(options.backend ?? "auto", source, options.wasmFlavour, options.cacheDir);
    if (native.addon !== undefined) {
      // The native engine needs no WebAssembly: hash downloads with Node's own SHA-256.
      const createHasher = await nodeSha256();
      const opened = await this.#openSource(active, source, options.cacheDir, progress, createHasher);
      const adapter =
        adapterSource === undefined
          ? undefined
          : await this.#openSource(active, adapterSource, options.cacheDir, progress, createHasher, "adapter");
      return this.#loadNative(native.addon, opened, adapter, options, active, started, progress, ggufFileOf(source, opened));
    }
    const engine = await initEngineWasm({
      ...(options.wasmFlavour === undefined ? {} : { flavour: options.wasmFlavour }),
      ...(options.threads === undefined ? {} : { threads: options.threads }),
    });
    const { WasmModel } = engine.bindings;
    const wasmHasher = () => new engine.bindings.Sha256Hasher();

    const opened = await this.#openSource(active, source, options.cacheDir, progress, wasmHasher);
    const adapter =
      adapterSource === undefined
        ? undefined
        : await this.#openSource(active, adapterSource, options.cacheDir, progress, wasmHasher, "adapter");
    const { source: jsSource, weightTotal } = this.#jsSource(opened, active, progress, engine.bindings);
    const gguf = ggufFileOf(source, opened);
    // A GGUF file usually holds its weights in the format they load in: no
    // converted-weight cache (whose files are keyed by repository).
    const weightCache =
      gguf === undefined ? await this.#openWeightCache(opened, options, progress, engine.bindings) : undefined;
    let wasm: WasmModel;
    try {
      wasm = await WasmModel.load(
        jsSource,
        JSON.stringify({
          // `auto` on a GGUF file: the engine keeps the file's own format.
          ...(options.quant === "auto" ? {} : { format: options.quant }),
          ...(options.defaultQuant === true || options.autoQuant === true ? { defaultFormat: true } : {}),
          ...(gguf === undefined ? {} : { ggufFile: gguf }),
          device: options.device ?? "auto",
          ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
          ...(options.kvCache === undefined ? {} : { kvCache: options.kvCache }),
          ...(options.kvResidual === undefined ? {} : { kvResidual: options.kvResidual }),
          ...(options.kvBudget === undefined ? {} : { kvBudget: options.kvBudget }),
          ...(options.deterministic === true ? { deterministic: true } : {}),
          ...(options.vision === false ? { vision: false } : {}),
          ...(options.mtp === true ? { mtp: true } : {}),
          ...(options.activations === undefined ? {} : { activations: options.activations }),
          ...(options.adapterScale === undefined ? {} : { adapterScale: options.adapterScale }),
          ...(options.adapterMode === undefined ? {} : { adapterMode: options.adapterMode }),
        }),
        adapter === undefined ? undefined : this.#jsSource(adapter, active, () => {}, engine.bindings).source,
        weightCache?.handle,
      );
    } catch (error) {
      await weightCache?.abort();
      throw error;
    }
    const cacheOutcome = (wasm.info() as { weightCache: WasmWeightCacheOutcome }).weightCache;
    const weightCacheInfo: WeightCacheInfo =
      weightCache === undefined ? { status: "off", bytes: 0 } : await weightCache.settle(cacheOutcome);
    if (signal.aborted) {
      wasm.free();
      throw abortError(signal);
    }

    const raw = wasm.info() as Omit<
      ModelInfo,
      | "repo"
      | "revision"
      | "device"
      | "backend"
      | "quant"
      | "fromCache"
      | "loadTimeMs"
      | "files"
      | "cpu"
      | "lora"
      | "weightCache"
    > & {
      weightCache?: unknown;
      backend: string;
      weightFormat: string;
      kernels: string;
      deterministic: boolean;
      threads: number;
      deviceNote?: string;
      adapter?: string;
      lora?: LoraInfo;
      files: { file: string; sha256?: string | null; bytesRead: number; reads: number }[];
    };
    const files: LoadedFile[] = raw.files.map((f) => {
      const sha256 = f.sha256 ?? opened.hashes.get(f.file);
      const size = opened.sizes.get(f.file);
      return {
        file: f.file,
        bytesRead: f.bytesRead,
        ...(sha256 === undefined || sha256 === null ? {} : { sha256 }),
        ...(size === undefined ? {} : { sizeBytes: size }),
      };
    });
    const {
      weightFormat,
      kernels,
      deterministic,
      threads,
      backend,
      deviceNote,
      adapter: gpuAdapter,
      lora,
      files: _files,
      weightCache: _weightCache,
      ...rest
    } = raw;
    void _files;
    void _weightCache;
    const cpu: CpuInfo = {
      flavour: engine.flavour,
      kernels,
      threads,
      deterministic,
      ...(engine.note === undefined ? {} : { flavourNote: engine.note }),
    };
    const gpu = backend === "webgpu";
    const { repo, revision, fileNote } = opened;
    const info: ModelInfo = {
      ...rest,
      ...(repo === undefined ? {} : { repo }),
      ...(revision === undefined ? {} : { revision }),
      ...(fileNote === undefined ? {} : { fileNote }),
      device: gpu ? "webgpu" : "cpu",
      runtime: "wasm",
      ...(native.note === undefined ? {} : { runtimeNote: native.note }),
      backend: gpu
        ? `WebGPU${gpuAdapter === undefined ? "" : ` (${gpuAdapter})`}`
        : describeCpu(cpu, rest.activations),
      ...(gpu ? {} : { cpu }),
      ...(deviceNote === undefined ? {} : { deviceNote }),
      ...(lora === undefined || adapter === undefined ? {} : { lora: withOrigin(lora, adapter) }),
      quant: weightFormat,
      files,
      fromCache: opened.fromCache,
      weightCache: weightCacheInfo,
      loadTimeMs: now() - started,
    };
    let prefixStore: PrefixKvStore | undefined;
    if (options.prefixCache !== undefined) {
      // What changes the values and the model cannot see itself: it adds
      // its architecture, backend, weight format, KV storage and file hashes.
      const fingerprint = [
        "engine=wasm",
        `flavour=${engine.flavour}`,
        `kernels=${kernels}`,
        `activations=${rest.activations}`,
        `deterministic=${deterministic}`,
        `device=${gpu ? `webgpu ${gpuAdapter ?? ""}` : "cpu"}`,
        ...(repo === undefined || revision === undefined ? [] : [`source=${repo}@${revision}`]),
        ...(gguf === undefined ? [] : [`gguf=${gguf}`]),
        ...files.map((f) => `file=${f.file}:${f.sizeBytes ?? "?"}:${f.sha256 ?? "?"}`),
        ...(lora === undefined ? [] : [`lora=${JSON.stringify(lora)}`]),
      ];
      const store =
        opened.store ?? (await openStore(options.cacheDir === undefined ? {} : { cacheDir: options.cacheDir }));
      prefixStore = new PrefixKvStore(store, {
        maxBytes: options.prefixCache.maxBytes ?? DEFAULT_PREFIX_CACHE_BYTES,
      });
      wasm.setPrefixCache(prefixStore, JSON.stringify(fingerprint));
    }
    const id = this.#nextModel++;
    this.#models.set(id, {
      handle: { runtime: "wasm", model: wasm },
      sessions: new Map(),
      info,
      active,
      adapterQueue: Promise.resolve(),
      ...(gguf === undefined ? { trainSource: opened } : {}),
      ...(prefixStore === undefined ? {} : { prefixStore }),
    });
    progress({
      phase: "ready",
      loadedBytes: weightTotal,
      totalBytes: weightTotal,
      overallLoadedBytes: weightTotal,
      overallTotalBytes: weightTotal,
    });
    return { model: id, info };
  }

  /**
   * Loads a hub checkpoint on the native engine, from the snapshot directory
   * the download wrote (the command-line tool's layout), with its
   * converted-weight cache next to it.
   */
  async #loadNative(
    addon: NativeAddon,
    opened: OpenedSource,
    adapter: OpenedSource | undefined,
    options: WireLoadOptions,
    active: ActiveRequest,
    started: number,
    progress: (p: LoadProgress) => void,
    gguf?: string,
  ): Promise<LoadResult> {
    const snapshot = await snapshotDirectory(opened);
    if (snapshot === undefined) {
      throw new WebslmError("ENGINE", "the native engine needs the model in the cache directory");
    }
    // A GGUF file is loaded by its path (its directory holds the tokenizer files).
    const dir = gguf === undefined ? snapshot : await joinFsPath(snapshot, gguf);
    // Block-quantized weights only, as the WebAssembly engine keeps them
    // (float formats convert quickly).
    const cache =
      options.weightCache !== false &&
      !weightCacheDisabledByEnv() &&
      (options.autoQuant === true || options.quant !== "f32") &&
      opened.repo !== undefined &&
      opened.revision !== undefined
        ? gguf === undefined
          ? { weightCacheDir: await joinFsPath(dir, "quantized"), weightCacheKey: `${opened.repo}@${opened.revision}` }
          : {
              weightCacheDir: await joinFsPath(snapshot, "quantized", gguf),
              weightCacheKey: `${opened.repo}@${opened.revision}/${gguf}`,
            }
        : {};
    const adapterDir = adapter === undefined ? undefined : await adapterDirectory(adapter);
    const weightTotal = [...opened.sizes]
      .filter(([file]) => isWeightFile(file))
      .reduce((n, [, size]) => n + size, 0);
    progress({ phase: "load", loadedBytes: 0, totalBytes: weightTotal, overallLoadedBytes: 0, overallTotalBytes: weightTotal });
    let model: NativeModel;
    try {
      model = await addon.NativeModel.load(
        dir,
        JSON.stringify({
          format: options.autoQuant === true ? "auto" : options.quant,
          ...(options.defaultQuant === true ? { defaultFormat: true } : {}),
          device: options.device ?? "auto",
          ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
          ...(options.kvCache === undefined ? {} : { kvCache: options.kvCache }),
          ...(options.kvResidual === undefined ? {} : { kvResidual: options.kvResidual }),
          ...(options.kvBudget === undefined ? {} : { kvBudget: options.kvBudget }),
          ...(options.deterministic === true ? { deterministic: true } : {}),
          ...(options.vision === false ? { vision: false } : {}),
          ...(options.mtp === true ? { mtp: true } : {}),
          ...(options.activations === undefined ? {} : { activations: options.activations }),
          ...(options.adapterScale === undefined ? {} : { adapterScale: options.adapterScale }),
          ...(options.adapterMode === undefined ? {} : { adapterMode: options.adapterMode }),
        }),
        {
          ...cache,
          ...(adapterDir === undefined ? {} : { adapterDir: adapterDir.path }),
          ...(options.threads === undefined ? {} : { threads: options.threads }),
          ...(await nativePrefixCache(opened, options)),
        },
      );
    } finally {
      await adapterDir?.dispose();
    }
    if (active.signal.aborted) {
      model.free();
      throw abortError(active.signal);
    }
    const info = nativeModelInfo(model.info(), opened, adapter, now() - started);
    const id = this.#nextModel++;
    this.#models.set(id, {
      handle: { runtime: "native", model, addon },
      sessions: new Map(),
      info,
      active,
      adapterQueue: Promise.resolve(),
      ...(gguf === undefined ? { trainDir: dir } : {}),
      ...(options.threads === undefined ? {} : { threads: options.threads }),
    });
    progress({
      phase: "ready",
      loadedBytes: weightTotal,
      totalBytes: weightTotal,
      overallLoadedBytes: weightTotal,
      overallTotalBytes: weightTotal,
    });
    return { model: id, info };
  }

  /**
   * Runs `run` once the model's previous adapter change is done, with the
   * model's source reads attributed to request `id`.
   */
  #exclusive<T>(model: LoadedModel, id: number, signal: AbortSignal, run: () => Promise<T>): Promise<T> {
    const next = model.adapterQueue.then(async () => {
      model.active.id = id;
      model.active.signal = signal;
      return run();
    });
    model.adapterQueue = next.catch(() => {});
    return next;
  }

  async #applyAdapter(
    request: Extract<Request, { type: "applyAdapter" }>,
    signal: AbortSignal,
  ): Promise<WireLoraResult> {
    const model = this.#model(request.model);
    return this.#exclusive(model, request.id, signal, async () => {
      const progress = (p: LoadProgress) => this.#host.post({ type: "progress", id: request.id, progress: p });
      const active: ActiveRequest = { id: request.id, signal };
      const options = JSON.stringify(request.options.scale === undefined ? {} : { scale: request.options.scale });
      let opened: OpenedSource;
      let applied: LoraInfo;
      if (model.handle.runtime === "native") {
        opened = await this.#openSource(active, request.source, request.options.cacheDir, progress, await nodeSha256(), "adapter");
        const dir = await adapterDirectory(opened);
        try {
          applied = (await model.handle.model.applyAdapter(dir.path, options)) as LoraInfo;
        } finally {
          await dir.dispose();
        }
      } else {
        const engine = await initEngineWasm();
        const createHasher = () => new engine.bindings.Sha256Hasher();
        opened = await this.#openSource(active, request.source, request.options.cacheDir, progress, createHasher, "adapter");
        const adapter = this.#jsSource(opened, active, () => {}, engine.bindings).source;
        applied = (await model.handle.model.applyAdapter(adapter, options)) as LoraInfo;
      }
      const lora = withOrigin(applied, opened);
      model.info = { ...model.info, lora };
      return lora;
    });
  }

  async #removeAdapter(id: number, modelId: number, signal: AbortSignal): Promise<WireLoraResult | null> {
    const model = this.#model(modelId);
    return this.#exclusive(model, id, signal, async () => {
      const removed = (await model.handle.model.removeAdapter()) as LoraInfo | null;
      const { lora, ...info } = model.info;
      model.info = info;
      return removed === null ? null : (lora ?? removed);
    });
  }

  /**
   * Trains on the model's weights: a trainer loads its own f32 copy from
   * the model's source, takes the groups, runs the steps (reporting each)
   * and exports the delta. The model itself is left unchanged.
   */
  async #train(request: Extract<Request, { type: "train" }>, signal: AbortSignal): Promise<WireTrainResult> {
    const model = this.#model(request.model);
    return this.#exclusive(model, request.id, signal, async () => {
      let trainer: WasmTrainer | NativeTrainer;
      if (model.handle.runtime === "native") {
        const { addon } = model.handle;
        if (addon.NativeTrainer === undefined) {
          throw new WebslmError("UNSUPPORTED_TASK", "this build of the native engine cannot train");
        }
        if (model.trainDir === undefined) {
          throw new WebslmError("UNSUPPORTED_TASK", "training needs a safetensors checkpoint (not a GGUF file)");
        }
        trainer = await addon.NativeTrainer.load(model.trainDir, request.options, model.threads ?? null);
      } else {
        if (model.trainSource === undefined) {
          throw new WebslmError("UNSUPPORTED_TASK", "training needs a safetensors checkpoint (not a GGUF file)");
        }
        const engine = await initEngineWasm();
        const { source } = this.#jsSource(model.trainSource, model.active, () => {}, engine.bindings);
        trainer = await engine.bindings.WasmTrainer.load(source, request.options);
      }
      try {
        for (const group of request.groups) {
          const index = trainer.addGroup(group.options);
          for (const e of group.examples) {
            trainer.addExample(index, e.ids, e.weights, e.teacher, e.k, e.teacherIds, e.teacherValues);
          }
        }
        await trainer.commit();
        const steps: TrainStep[] = [];
        for (let i = 0; i < request.steps; i++) {
          if (signal.aborted) throw abortError(signal);
          const step = (await trainer.step()) as TrainStep;
          steps.push(step);
          this.#host.post({ type: "trainStep", id: request.id, step });
        }
        const files = (await trainer.files(request.format ?? "peft", request.baseModel)) as Record<string, Uint8Array>;
        const info = trainer.info() as WireTrainResult["info"];
        return { files, steps, info };
      } finally {
        trainer.free();
      }
    });
  }

  /**
   * Loads a text-to-image pipeline (and a standalone decoder): on the
   * native engine from the snapshot directories the download wrote, else
   * on the WebAssembly engine. Image models are compute-bound: `auto` takes
   * the GPU whenever there is one.
   */
  async #loadImage(request: Extract<Request, { type: "loadImage" }>, signal: AbortSignal): Promise<ImageLoadResult> {
    const started = now();
    const { options } = request;
    const active: ActiveRequest = { id: request.id, signal };
    const progress = (p: LoadProgress) => this.#host.post({ type: "progress", id: active.id, progress: p });
    let native = await chooseNative(options.backend ?? "auto", request.source, options.wasmFlavour, options.cacheDir);
    if (native.addon !== undefined && request.decoder !== undefined && request.decoder.kind !== "hub") {
      if (options.backend === "native") {
        throw new WebslmError("UNSUPPORTED_DEVICE", 'backend "native": the native engine loads hub decoders only');
      }
      native = { note: "auto: WebAssembly (the native engine loads hub decoders only)" };
    }
    if (native.addon !== undefined && native.addon.NativeImageModel === undefined) {
      if (options.backend === "native") {
        throw new WebslmError("UNSUPPORTED_DEVICE", 'backend "native": this native engine has no image models');
      }
      native = { note: "auto: WebAssembly (this native engine has no image models)" };
    }
    let handle: ImageHandle;
    let raw: Record<string, unknown>;
    let opened: OpenedSource;
    const loadOptions = JSON.stringify({
      format: options.quant,
      ...(options.textQuant === undefined ? {} : { textFormat: options.textQuant }),
      device: options.device ?? "auto",
    });
    if (native.addon?.NativeImageModel !== undefined) {
      const createHasher = await nodeSha256();
      opened = await this.#openSource(active, request.source, options.cacheDir, progress, createHasher);
      const decoder =
        request.decoder === undefined
          ? undefined
          : await this.#openSource(active, request.decoder, options.cacheDir, progress, createHasher, "decoder");
      const dir = await snapshotDirectory(opened);
      const decoderDir = decoder === undefined ? undefined : await snapshotDirectory(decoder);
      if (dir === undefined || (decoder !== undefined && decoderDir === undefined)) {
        throw new WebslmError("ENGINE", "the native engine needs the model in the cache directory");
      }
      const model = await native.addon.NativeImageModel.load(dir, loadOptions, {
        ...(decoderDir === undefined ? {} : { decoderDir }),
        ...(options.threads === undefined ? {} : { threads: options.threads }),
      });
      handle = { runtime: "native", model, addon: native.addon };
      raw = model.info();
    } else {
      const engine = await initEngineWasm({
        ...(options.wasmFlavour === undefined ? {} : { flavour: options.wasmFlavour }),
        ...(options.threads === undefined ? {} : { threads: options.threads }),
      });
      const createHasher = () => new engine.bindings.Sha256Hasher();
      opened = await this.#openSource(active, request.source, options.cacheDir, progress, createHasher);
      const decoder =
        request.decoder === undefined
          ? undefined
          : await this.#openSource(active, request.decoder, options.cacheDir, progress, createHasher, "decoder");
      const { source } = this.#jsSource(opened, active, progress, engine.bindings);
      const decoderSource =
        decoder === undefined ? undefined : this.#jsSource(decoder, active, () => {}, engine.bindings).source;
      const model = await engine.bindings.WasmImageModel.load(source, loadOptions, decoderSource);
      handle = { runtime: "wasm", model };
      raw = model.info() as Record<string, unknown>;
    }
    if (signal.aborted) {
      handle.model.free();
      throw abortError(signal);
    }
    const info = imageModelInfo(raw, handle.runtime, opened, native.note, now() - started);
    const id = this.#nextModel++;
    this.#imageModels.set(id, { handle, queue: Promise.resolve() });
    progress({ phase: "ready", loadedBytes: 0, totalBytes: 0, overallLoadedBytes: 0, overallTotalBytes: 0 });
    return { model: id, info };
  }

  /** Generates an image, after the model's earlier generations. */
  async #generateImage(
    request: Extract<Request, { type: "generateImage" }>,
    signal: AbortSignal,
  ): Promise<WireImageResult> {
    const model = this.#imageModels.get(request.model);
    if (model === undefined) throw new WebslmError("DISPOSED", "this image model was unloaded");
    const run = async (): Promise<WireImageResult> => {
      if (signal.aborted) throw abortError(signal);
      const started = now();
      const options = JSON.stringify(request.options);
      // The native engine's progress events and its result come through
      // different queues: a successful result waits for all of them
      // (encoding, one per step, decoding).
      let received = 0;
      const expected = (request.options.steps ?? 1) + 2;
      let allReceived = () => {};
      const done = new Promise<void>((resolve) => {
        allReceived = resolve;
      });
      const onProgress = (phase: string, step: number, steps: number) => {
        received += 1;
        if (received >= expected) allReceived();
        this.#host.post({
          type: "imageProgress",
          id: request.id,
          phase: phase as "encoding" | "denoising" | "decoding",
          step,
          steps,
        });
        return !signal.aborted;
      };
      const { handle } = model;
      let image: { width: number; height: number; seed: number; rgba: Uint8Array };
      if (handle.runtime === "native") {
        const cancel: NativeCancelToken = new handle.addon.CancelToken();
        const onAbort = () => cancel.cancel();
        signal.addEventListener("abort", onAbort, { once: true });
        try {
          image = await handle.model.generate(request.prompt, options, onProgress, cancel);
          if (received < expected) await done;
        } finally {
          signal.removeEventListener("abort", onAbort);
        }
        // Node-API memory cannot be transferred to another thread.
        image = { ...image, rgba: image.rgba.slice() };
      } else {
        image = (await handle.model.generate(request.prompt, options, onProgress)) as typeof image;
      }
      return { ...image, timeMs: now() - started };
    };
    const next = model.queue.then(run);
    model.queue = next.catch(() => {});
    return next;
  }

  #remoteRead(
    requestId: number,
    path: string,
    start?: number,
    end?: number,
    target?: "adapter" | "decoder",
  ): Promise<Uint8Array | null> {
    const readId = this.#nextRead++;
    return new Promise((resolve, reject) => {
      this.#pendingReads.set(readId, { resolve, reject });
      this.#host.post({
        type: "read",
        id: requestId,
        readId,
        path,
        ...(start === undefined ? {} : { start }),
        ...(end === undefined ? {} : { end }),
        ...(target === undefined ? {} : { target }),
      });
    });
  }
}

/** What `loadImage` reports, from what the engine describes. */
function imageModelInfo(
  raw: Record<string, unknown>,
  runtime: "wasm" | "native",
  opened: OpenedSource,
  runtimeNote: string | undefined,
  loadTimeMs: number,
): ImageModelInfo {
  const str = (key: string) => (typeof raw[key] === "string" ? (raw[key] as string) : undefined);
  const device = str("device") === "cpu" ? "cpu" : runtime === "native" ? "gpu" : "webgpu";
  const adapter = str("adapter");
  const deviceNote = str("deviceNote");
  const backend =
    runtime === "native"
      ? (adapter ?? device)
      : device === "cpu"
        ? "WebAssembly CPU"
        : `WebGPU${adapter === undefined ? "" : ` (${adapter})`}`;
  const num = (key: string, fallback: number) => (typeof raw[key] === "number" ? (raw[key] as number) : fallback);
  const decoder = str("decoder");
  const quant = str("weightFormat") ?? "f16";
  return {
    pipeline: str("pipeline") ?? "",
    decoder: decoder === "kl" || decoder === "dc" ? decoder : "tiny",
    scheduler: str("scheduler") ?? "",
    sizeMultiple: num("sizeMultiple", 8),
    defaultSize: num("defaultSize", 512),
    defaultSteps: num("defaultSteps", 1),
    defaultGuidance: num("defaultGuidance", 0),
    device,
    backend,
    runtime,
    quant,
    textQuant: str("textFormat") ?? quant,
    ...(opened.repo === undefined ? {} : { repo: opened.repo }),
    ...(opened.revision === undefined ? {} : { revision: opened.revision }),
    ...(deviceNote === undefined ? {} : { deviceNote }),
    ...(runtimeNote === undefined ? {} : { runtimeNote }),
    fromCache: opened.fromCache,
    loadTimeMs,
  };
}

/** `lora` with the hub repository and revision it came from, when known. */
function withOrigin(lora: LoraInfo, source: Pick<OpenedSource, "repo" | "revision">): LoraInfo {
  return {
    ...lora,
    ...(source.repo === undefined ? {} : { repo: source.repo }),
    ...(source.revision === undefined ? {} : { revision: source.revision }),
  };
}

function fileSize(data: FileData): number {
  return data instanceof Blob ? data.size : data.byteLength;
}

async function readFileData(data: FileData, start?: number, end?: number): Promise<Uint8Array> {
  const size = fileSize(data);
  const s = start ?? 0;
  const e = end ?? size;
  if (s < 0 || e < s || e > size) throw new RangeError(`range ${s}..${e} is outside the ${size}-byte file`);
  if (data instanceof Blob) return new Uint8Array(await data.slice(s, e).arrayBuffer());
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  return bytes.subarray(s, e);
}

const HASH_CHUNK = 16 * 1024 * 1024;

async function hashFile(data: FileData, createHasher: () => Hasher): Promise<string> {
  const hasher = createHasher();
  try {
    const size = fileSize(data);
    for (let offset = 0; offset < size; offset += HASH_CHUNK) {
      hasher.update(await readFileData(data, offset, Math.min(size, offset + HASH_CHUNK)));
    }
    return hasher.finish();
  } finally {
    hasher.free();
  }
}

/** `summary` with the timings measured on this side. */
function withTimings(
  summary: Omit<WireGenerationResult, "timeToFirstTokenMs" | "tokensPerSecond">,
  started: number,
  first: number | undefined,
  last: number,
): WireGenerationResult {
  const decoded = summary.generatedTokens - 1;
  const decodeSeconds = first === undefined ? 0 : (last - first) / 1000;
  return {
    ...summary,
    timeToFirstTokenMs: first === undefined ? 0 : first - started,
    tokensPerSecond: decoded > 0 && decodeSeconds > 0 ? decoded / decodeSeconds : 0,
  };
}

/** The engine `backend` picks for `source`: the native addon, or why not. */
export async function chooseNative(
  backend: Backend,
  source: WireSource,
  wasmFlavour?: WasmFlavour,
  cacheDir?: string,
): Promise<{ readonly addon?: NativeAddon; readonly note?: string }> {
  if (backend === "wasm") return {};
  // Asking for a WebAssembly build asks for WebAssembly.
  if (backend === "auto" && wasmFlavour !== undefined) return {};
  const unsupported = (reason: string) => {
    if (backend === "native") throw new WebslmError("UNSUPPORTED_DEVICE", `backend "native": ${reason}`);
    return { note: `auto: WebAssembly (${reason})` };
  };
  if (!isNode()) {
    // Browsers have only the WebAssembly engine: nothing to explain under auto.
    if (backend === "native") throw new WebslmError("UNSUPPORTED_DEVICE", 'backend "native": the native engine runs in Node only');
    return {};
  }
  const { loadNativeAddon, nativeAutoAllowed } = await import("./native.js");
  const process = (globalThis as unknown as { process: { versions: Record<string, string | undefined> } }).process;
  if (backend === "auto" && !nativeAutoAllowed(process)) {
    return { note: 'auto: WebAssembly (in Deno, backend: "native" loads the native engine, with --allow-ffi)' };
  }
  if (source.kind !== "hub") {
    return unsupported("the native engine loads hub models, from the cache directory");
  }
  const available = await loadNativeAddon(cacheDir);
  if (available.addon === undefined) return unsupported(available.reason);
  return { addon: available.addon };
}

interface PathModule {
  join(...parts: string[]): string;
}

/**
 * The native engine's prefix cache settings: entries in `prefix-kv/` of the
 * cache directory the checkpoint is in (the command-line tool's).
 */
async function nativePrefixCache(
  opened: OpenedSource,
  options: WireLoadOptions,
): Promise<{ prefixCacheDir?: string; prefixCacheBytes?: number; prefixCacheMemoryBytes?: number }> {
  const root = (opened.store as { root?: unknown } | undefined)?.root;
  if (options.prefixCache === undefined || typeof root !== "string") return {};
  const { maxBytes, memoryBytes } = options.prefixCache;
  return {
    prefixCacheDir: await joinFsPath(root, PREFIX_CACHE_DIR),
    ...(maxBytes === undefined ? {} : { prefixCacheBytes: maxBytes }),
    ...(memoryBytes === undefined ? {} : { prefixCacheMemoryBytes: memoryBytes }),
  };
}

async function joinFsPath(...parts: string[]): Promise<string> {
  return (await importNode<PathModule>("path")).join(...parts);
}

/** The directory of a hub snapshot in the Node cache directory, if that is where it is. */
async function snapshotDirectory(opened: OpenedSource): Promise<string | undefined> {
  const root = (opened.store as { root?: unknown } | undefined)?.root;
  if (opened.store?.kind !== "fs" || typeof root !== "string" || opened.repo === undefined) return undefined;
  if (opened.revision === undefined) return undefined;
  return joinFsPath(root, ...opened.repo.split("/"), opened.revision);
}

/**
 * A directory holding a LoRA adapter's files for the native engine: the
 * snapshot of a hub adapter, else a temporary copy of its two files
 * (`dispose` removes it).
 */
async function adapterDirectory(
  opened: OpenedSource,
): Promise<{ readonly path: string; dispose(): Promise<void> }> {
  const snapshot = await snapshotDirectory(opened);
  if (snapshot !== undefined) return { path: snapshot, dispose: async () => {} };
  const fs = await importNode<{
    mkdtemp(prefix: string): Promise<string>;
    writeFile(path: string, data: Uint8Array): Promise<void>;
    rm(path: string, options: { recursive: true; force: true }): Promise<void>;
  }>("fs/promises");
  const os = await importNode<{ tmpdir(): string }>("os");
  const dir = await fs.mkdtemp(await joinFsPath(os.tmpdir(), "webslm-adapter-"));
  const dispose = () => fs.rm(dir, { recursive: true, force: true });
  try {
    for (const file of ["adapter_config.json", "adapter_model.safetensors"]) {
      const bytes = await opened.read(file);
      if (bytes === null) throw new WebslmError("INVALID_ADAPTER", `the adapter has no ${file}`);
      await fs.writeFile(await joinFsPath(dir, file), bytes);
    }
  } catch (error) {
    await dispose();
    throw error;
  }
  return { path: dir, dispose };
}

const NATIVE_CACHE_STATUS: Readonly<Record<string, WeightCacheInfo["status"]>> = {
  hit: "hit",
  written: "written",
  failed: "failed",
};

/** The {@link ModelInfo} of a model on the native engine. */
export function nativeModelInfo(
  raw: NativeModelInfo,
  opened: Pick<OpenedSource, "repo" | "revision" | "hashes" | "sizes" | "fromCache" | "fileNote">,
  adapter: Pick<OpenedSource, "repo" | "revision"> | undefined,
  loadTimeMs: number,
): ModelInfo {
  const {
    device,
    weightFormat,
    kernels,
    deterministic,
    threads,
    backend: _backend,
    deviceNote,
    adapter: gpuAdapter,
    lora,
    files: rawFiles,
    weightCache,
    ...rest
  } = raw as unknown as {
    device: "gpu" | "cpu";
    weightFormat: string;
    kernels: string;
    deterministic: boolean;
    threads: number;
    backend: string;
    deviceNote?: string;
    adapter?: string;
    lora?: LoraInfo;
    files: { file: string; sha256?: string | null; bytesRead: number }[];
    weightCache: { status: string; bytes: number };
  } & Omit<
    ModelInfo,
    | "repo"
    | "revision"
    | "device"
    | "runtime"
    | "backend"
    | "quant"
    | "fromCache"
    | "loadTimeMs"
    | "files"
    | "cpu"
    | "lora"
    | "weightCache"
  >;
  void _backend;
  const files: LoadedFile[] = rawFiles.map((f) => {
    const sha256 = f.sha256 ?? opened.hashes.get(f.file);
    const size = opened.sizes.get(f.file);
    return {
      file: f.file,
      bytesRead: f.bytesRead,
      ...(sha256 === undefined || sha256 === null ? {} : { sha256 }),
      ...(size === undefined ? {} : { sizeBytes: size }),
    };
  });
  const gpu = device === "gpu";
  const cpu: CpuInfo = { flavour: "native", kernels, threads, deterministic };
  const status = NATIVE_CACHE_STATUS[weightCache.status] ?? "off";
  const { repo, revision, fileNote } = opened;
  return {
    ...rest,
    ...(repo === undefined ? {} : { repo }),
    ...(revision === undefined ? {} : { revision }),
    ...(fileNote === undefined ? {} : { fileNote }),
    device: gpu ? "gpu" : "cpu",
    runtime: "native",
    backend: gpu
      ? `GPU (native${gpuAdapter === undefined ? "" : `, ${gpuAdapter}`})`
      : describeCpu(cpu, rest.activations),
    ...(gpu ? {} : { cpu }),
    ...(deviceNote === undefined ? {} : { deviceNote }),
    ...(lora === undefined || adapter === undefined ? {} : { lora: withOrigin(lora, adapter) }),
    quant: weightFormat,
    files,
    fromCache: opened.fromCache,
    weightCache: { status, bytes: status === "hit" || status === "written" ? weightCache.bytes : 0 },
    loadTimeMs,
  };
}

/** SHA-256 hashers on `node:crypto`, for loads that never start the WebAssembly engine. */
async function nodeSha256(): Promise<() => Hasher> {
  const crypto = await importNode<{
    createHash(algorithm: "sha256"): { update(bytes: Uint8Array): unknown; digest(encoding: "hex"): string };
  }>("crypto");
  return () => {
    let hash = crypto.createHash("sha256");
    return {
      update: (bytes) => {
        hash.update(bytes);
      },
      finish: () => {
        const digest = hash.digest("hex");
        hash = crypto.createHash("sha256");
        return digest;
      },
      free: () => {},
    };
  };
}

/**
 * `array` in a buffer `postMessage` can transfer: the native engine's typed
 * arrays wrap memory Node-API allocated outside the JavaScript heap, which
 * cannot be transferred to another thread, so they are copied; the
 * WebAssembly engine's are plain JavaScript arrays already.
 */
function transferable<T extends Float32Array | Uint32Array>(array: T, runtime: ModelHandle["runtime"]): T {
  return runtime === "native" ? (array.slice() as T) : array;
}
