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
 */

import type { WasmModel, WasmSession } from "../wasm/simd/webslm_wasm.js";
import { openStore, type CacheStore, type CacheWriter } from "./cache/index.js";
import { weightCachePath } from "./cache/models.js";
import { prepareHubCheckpoint } from "./download.js";
import { WebslmError, abortError, deserializeError, serializeError } from "./errors.js";
import { SAFETENSORS_INDEX } from "./hub.js";
import type {
  LoadResult,
  Request,
  WireLoadOptions,
  Response,
  WireGenerationResult,
  WireLoraResult,
  WireScoreResult,
  WireSource,
} from "./protocol.js";
import { scoreTransferables } from "./protocol.js";
import { installNodeWebWorker, nodePoolAvailable } from "./node-web-worker.js";
import { installPoolWorkerFactory } from "./pool.js";
import { isNode, now, yieldToEventLoop } from "./runtime.js";
import type {
  Activations,
  CpuInfo,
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
  readFlavourModule,
  resolveFlavour,
  selectWasmFlavour,
  type WasmFlavour,
} from "./wasm-flavour.js";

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

interface LoadedModel {
  readonly wasm: WasmModel;
  readonly sessions: Map<number, WasmSession>;
  info: ModelInfo;
  /** Where reads of the model's source report progress and forward `fetch` reads. */
  readonly active: ActiveRequest;
  /** Applies and removals of adapters, one at a time. */
  adapterQueue: Promise<unknown>;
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

/**
 * Instantiates the WebAssembly module once per realm (later calls share it,
 * whatever their options), and for the `threads` flavour starts its pool of
 * workers.
 */
export function initEngineWasm(options: EngineWasmOptions = {}): Promise<EngineWasm> {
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
    const { flavour, bindings, note } = await resolveFlavour(preferred, options.flavour !== undefined);
    let source = options.source;
    // Node's fetch cannot read file: URLs.
    if (source === undefined && isNode()) source = await readFlavourModule(flavour);
    await bindings.default(source === undefined ? undefined : { module_or_path: source });
    let threads = 1;
    if (flavour === "threads" && bindings.startThreadPool !== undefined) {
      threads = options.threads ?? (await defaultThreadCount());
      installPoolWorkerFactory();
      await bindings.startThreadPool(threads);
    }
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
 * Human-readable CPU backend, e.g. `"CPU (wasm, relaxed SIMD, 8 threads)"` or
 * `"CPU (wasm, SIMD128, 1 thread, deterministic, f32 activations)"`.
 */
export function describeCpu(cpu: CpuInfo, activations: Activations = "quantized"): string {
  const threads = cpu.threads === 1 ? "1 thread" : `${cpu.threads} threads`;
  const mode = cpu.deterministic ? ", deterministic" : "";
  const precision = activations === "f32" ? ", f32 activations" : "";
  return `CPU (wasm, ${FLAVOUR_NAMES[cpu.flavour]}, ${threads}${mode}${precision})`;
}

export class Engine {
  readonly #host: EngineHost;
  readonly #models = new Map<number, LoadedModel>();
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
        model.sessions.set(id, model.wasm.createSession());
        return [id];
      }
      case "forkSession": {
        const model = this.#model(request.model);
        const fork = this.#session(request.model, request.session).fork();
        const id = this.#nextSession++;
        model.sessions.set(id, fork);
        return [id];
      }
      case "scoreContinuations": {
        const session = this.#session(request.model, request.session);
        const scores = (await session.scoreContinuations(
          request.prefix,
          JSON.stringify(request.continuations),
        )) as Float32Array[];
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
        const raw = (await (request.type === "score"
          ? session.score(request.ids, options)
          : session.step(request.token, options))) as WireScoreResult;
        return [raw, scoreTransferables(raw)];
      }
      case "truncate": {
        const session = this.#session(request.model, request.session);
        session.truncate(request.length);
        return [session.length];
      }
      case "reset": {
        const model = this.#model(request.model);
        if (request.session === undefined) model.wasm.reset();
        else this.#session(request.model, request.session).reset();
        return [0];
      }
      case "tokenize": {
        const ids = this.#model(request.model).wasm.tokenize(request.text, request.addSpecialTokens);
        return [ids, [ids.buffer as ArrayBuffer]];
      }
      case "detokenize":
        return [this.#model(request.model).wasm.detokenize(request.ids, request.skipSpecialTokens)];
      case "renderChat":
        return [
          this.#model(request.model).wasm.renderChat(
            JSON.stringify(request.messages),
            JSON.stringify(request.templateKwargs),
          ),
        ];
      case "unload": {
        const model = this.#models.get(request.model);
        if (model !== undefined) {
          for (const session of model.sessions.values()) session.free();
          model.wasm.free();
          this.#models.delete(request.model);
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

  #session(modelId: number, sessionId: number): WasmSession {
    const session = this.#model(modelId).sessions.get(sessionId);
    if (session === undefined) throw new WebslmError("DISPOSED", "this session was disposed");
    return session;
  }

  async #generate(
    request: Extract<Request, { type: "chat" | "generate" }>,
    signal: AbortSignal,
  ): Promise<WireGenerationResult> {
    const model = this.#model(request.model);
    const target = request.session === undefined ? model.wasm : this.#session(request.model, request.session);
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
      ? target.chat(JSON.stringify(request.messages), options, onDelta, onPrefill)
      : target.generate(request.prompt, options, onDelta, onPrefill))) as Omit<
      WireGenerationResult,
      "timeToFirstTokenMs" | "tokensPerSecond"
    >;
    const decoded = summary.generatedTokens - 1;
    const decodeSeconds = first === undefined ? 0 : (last - first) / 1000;
    return {
      ...summary,
      timeToFirstTokenMs: first === undefined ? 0 : first - started,
      tokensPerSecond: decoded > 0 && decodeSeconds > 0 ? decoded / decodeSeconds : 0,
    };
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
    bindings: EngineWasm["bindings"],
    target?: "adapter",
  ): Promise<OpenedSource> {
    const { Sha256Hasher } = bindings;
    const sizes = new Map<string, number>();
    const hashes = new Map<string, string>();
    switch (source.kind) {
      case "hub": {
        const store = await openStore(cacheDir === undefined ? {} : { cacheDir });
        const hubOptions: Parameters<typeof prepareHubCheckpoint>[2] = {
          store,
          signal: active.signal,
          onProgress: progress,
          createHasher: () => new Sha256Hasher(),
          ...(source.hubUrl === undefined ? {} : { hubUrl: source.hubUrl }),
          ...(source.token === undefined ? {} : { token: source.token }),
        };
        const checkpoint = await prepareHubCheckpoint(source.repo, source.revision, hubOptions);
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
          store,
        };
      }
      case "files": {
        const files = source.files;
        for (const [name, data] of Object.entries(files)) {
          sizes.set(name, fileSize(data));
          if (active.signal.aborted) throw abortError(active.signal);
          hashes.set(name, await hashFile(data, () => new Sha256Hasher()));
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
    const weightFiles = (opened.list ?? []).filter((f) => f.endsWith(".safetensors"));
    const weightTotal = weightFiles.reduce((n, f) => n + (opened.sizes.get(f) ?? 0), 0);
    let weightRead = 0;
    let lastReport = 0;
    const read = async (path: string, start?: number, end?: number) => {
      if (active.signal.aborted) throw abortError(active.signal);
      const bytes = await opened.read(path, start, end);
      if (bytes !== null && path.endsWith(".safetensors") && path !== SAFETENSORS_INDEX) {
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
        // A stale file (weights it lacks were converted again) or a
        // partial one is removed, to be written again by the next load.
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
    const engine = await initEngineWasm({
      ...(options.wasmFlavour === undefined ? {} : { flavour: options.wasmFlavour }),
      ...(options.threads === undefined ? {} : { threads: options.threads }),
    });
    const { WasmModel } = engine.bindings;

    const opened = await this.#openSource(active, source, options.cacheDir, progress, engine.bindings);
    const adapter =
      adapterSource === undefined
        ? undefined
        : await this.#openSource(active, adapterSource, options.cacheDir, progress, engine.bindings, "adapter");
    const { source: jsSource, weightTotal } = this.#jsSource(opened, active, progress, engine.bindings);
    const weightCache = await this.#openWeightCache(opened, options, progress, engine.bindings);
    let wasm: WasmModel;
    try {
      wasm = await WasmModel.load(
        jsSource,
        JSON.stringify({
          format: options.quant,
          device: options.device ?? "auto",
          ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
          ...(options.deterministic === true ? { deterministic: true } : {}),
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
    const { repo, revision } = opened;
    const info: ModelInfo = {
      ...rest,
      ...(repo === undefined ? {} : { repo }),
      ...(revision === undefined ? {} : { revision }),
      device: gpu ? "webgpu" : "cpu",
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
    const id = this.#nextModel++;
    this.#models.set(id, { wasm, sessions: new Map(), info, active, adapterQueue: Promise.resolve() });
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
      const engine = await initEngineWasm();
      const progress = (p: LoadProgress) => this.#host.post({ type: "progress", id: request.id, progress: p });
      const active: ActiveRequest = { id: request.id, signal };
      const opened = await this.#openSource(
        active,
        request.source,
        request.options.cacheDir,
        progress,
        engine.bindings,
        "adapter",
      );
      const adapter = this.#jsSource(opened, active, () => {}, engine.bindings).source;
      const options = JSON.stringify(request.options.scale === undefined ? {} : { scale: request.options.scale });
      const lora = withOrigin((await model.wasm.applyAdapter(adapter, options)) as LoraInfo, opened);
      model.info = { ...model.info, lora };
      return lora;
    });
  }

  async #removeAdapter(id: number, modelId: number, signal: AbortSignal): Promise<WireLoraResult | null> {
    const model = this.#model(modelId);
    return this.#exclusive(model, id, signal, async () => {
      const removed = (await model.wasm.removeAdapter()) as LoraInfo | null;
      const { lora, ...info } = model.info;
      model.info = info;
      return removed === null ? null : (lora ?? removed);
    });
  }

  #remoteRead(
    requestId: number,
    path: string,
    start?: number,
    end?: number,
    target?: "adapter",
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

/** `lora` with the hub repository and revision it came from, when known. */
function withOrigin(lora: LoraInfo, source: OpenedSource): LoraInfo {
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

async function hashFile(
  data: FileData,
  createHasher: () => { update(bytes: Uint8Array): void; finish(): string; free(): void },
): Promise<string> {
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
