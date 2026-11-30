/**
 * The engine side of the worker protocol: owns the WebAssembly instance,
 * the loaded models and their sessions, and answers {@link Request}s.
 *
 * It runs in a dedicated Worker in browsers, a `worker_threads` worker in
 * Node, or on the calling thread when `worker: false`. One engine can hold
 * several models, each with several sessions.
 */

import type { WasmModel, WasmSession } from "../wasm/simd/webslm_wasm.js";
import { openStore } from "./cache/index.js";
import { prepareHubCheckpoint } from "./download.js";
import { WebslmError, abortError, deserializeError, serializeError } from "./errors.js";
import { SAFETENSORS_INDEX } from "./hub.js";
import type {
  LoadResult,
  Request,
  WireLoadOptions,
  Response,
  WireGenerationResult,
  WireScoreResult,
  WireSource,
} from "./protocol.js";
import { scoreTransferables } from "./protocol.js";
import { installNodeWebWorker, nodePoolAvailable } from "./node-web-worker.js";
import { isNode, now, yieldToEventLoop } from "./runtime.js";
import type { CpuInfo, FileData, LoadedFile, LoadProgress, ModelInfo } from "./types.js";
import {
  defaultThreadCount,
  type FlavourBindings,
  importFlavour,
  readFlavourModule,
  selectWasmFlavour,
  type WasmFlavour,
} from "./wasm-flavour.js";

/** How the engine talks back to the page. */
export interface EngineHost {
  post(message: Response, transfer?: Transferable[]): void;
}

type Reader = (path: string, start?: number, end?: number) => Promise<Uint8Array | null>;

interface LoadedModel {
  readonly wasm: WasmModel;
  readonly sessions: Map<number, WasmSession>;
  readonly info: ModelInfo;
}

/** The instantiated engine: its bindings and how it runs. */
export interface EngineWasm {
  readonly bindings: FlavourBindings;
  readonly flavour: WasmFlavour;
  /** Threads the CPU kernels use (1 unless `flavour` is `"threads"`). */
  readonly threads: number;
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
    const { flavour, bindings } = await importBindings(preferred, options.flavour !== undefined);
    let source = options.source;
    // Node's fetch cannot read file: URLs.
    if (source === undefined && isNode()) source = await readFlavourModule(flavour);
    await bindings.default(source === undefined ? undefined : { module_or_path: source });
    let threads = 1;
    if (flavour === "threads" && bindings.startThreadPool !== undefined) {
      threads = options.threads ?? (await defaultThreadCount());
      await bindings.startThreadPool(threads);
    }
    return { bindings, flavour, threads };
  })();
  wasmReady.catch(() => {
    wasmReady = undefined;
  });
  return wasmReady;
}

/** Fallbacks when a flavour was not built (development builds). */
const FALLBACK: Readonly<Record<WasmFlavour, WasmFlavour[]>> = {
  threads: ["threads", "relaxed", "simd"],
  relaxed: ["relaxed", "simd"],
  simd: ["simd"],
};

/**
 * Imports `preferred` when `forced`; otherwise, when the bindings of the
 * preferred flavour are missing, falls back to a simpler one.
 */
async function importBindings(
  preferred: WasmFlavour,
  forced: boolean,
): Promise<{ flavour: WasmFlavour; bindings: FlavourBindings }> {
  if (forced) return { flavour: preferred, bindings: await importFlavour(preferred) };
  const candidates = FALLBACK[preferred];
  let lastError: unknown;
  for (const flavour of candidates) {
    try {
      return { flavour, bindings: await importFlavour(flavour) };
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError;
}

const FLAVOUR_NAMES: Readonly<Record<WasmFlavour, string>> = {
  simd: "SIMD128",
  relaxed: "relaxed SIMD",
  threads: "relaxed SIMD",
};

/** Human-readable CPU backend, e.g. `"CPU (wasm, relaxed SIMD, 8 threads)"`. */
export function describeCpu(cpu: CpuInfo): string {
  const threads = cpu.threads === 1 ? "1 thread" : `${cpu.threads} threads`;
  const mode = cpu.deterministic ? ", deterministic" : "";
  return `CPU (wasm, ${FLAVOUR_NAMES[cpu.flavour]}, ${threads}${mode})`;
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
        return [await this.#load(request.id, request.source, request.options, signal)];
      case "chat":
      case "generate":
        return [await this.#generate(request, signal)];
      case "createSession": {
        const model = this.#model(request.model);
        const id = this.#nextSession++;
        model.sessions.set(id, model.wasm.createSession());
        return [id];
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
    const onDelta = async (text: string, token: number): Promise<boolean> => {
      last = now();
      first ??= last;
      this.#host.post({ type: "delta", id: request.id, text, token });
      // Let `abort` messages in before the next token.
      await yieldToEventLoop();
      return !signal.aborted;
    };
    const options = JSON.stringify(request.options);
    const summary = (await (request.type === "chat"
      ? target.chat(JSON.stringify(request.messages), options, onDelta)
      : target.generate(request.prompt, options, onDelta))) as Omit<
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

  async #load(
    requestId: number,
    source: WireSource,
    options: WireLoadOptions,
    signal: AbortSignal,
  ): Promise<LoadResult> {
    const started = now();
    const progress = (p: LoadProgress) => this.#host.post({ type: "progress", id: requestId, progress: p });
    const engine = await initEngineWasm({
      ...(options.wasmFlavour === undefined ? {} : { flavour: options.wasmFlavour }),
      ...(options.threads === undefined ? {} : { threads: options.threads }),
    });
    const { JsSource, Sha256Hasher, WasmModel } = engine.bindings;

    let reader: Reader;
    let list: string[] | undefined;
    const sizes = new Map<string, number>();
    const hashes = new Map<string, string>();
    let repo: string | undefined;
    let revision: string | undefined;
    let fromCache = false;

    switch (source.kind) {
      case "hub": {
        const store = await openStore(options.cacheDir === undefined ? {} : { cacheDir: options.cacheDir });
        const hubOptions: Parameters<typeof prepareHubCheckpoint>[2] = {
          store,
          signal,
          onProgress: progress,
          createHasher: () => new Sha256Hasher(),
          ...(source.hubUrl === undefined ? {} : { hubUrl: source.hubUrl }),
          ...(source.token === undefined ? {} : { token: source.token }),
        };
        const checkpoint = await prepareHubCheckpoint(source.repo, source.revision, hubOptions);
        reader = checkpoint.read;
        list = [...checkpoint.files];
        for (const [file, info] of Object.entries(checkpoint.info)) {
          sizes.set(file, info.size);
          if (info.sha256 !== undefined) hashes.set(file, info.sha256);
        }
        repo = checkpoint.repo;
        revision = checkpoint.sha;
        fromCache = checkpoint.fromCache;
        break;
      }
      case "files": {
        const files = source.files;
        list = Object.keys(files);
        for (const [name, data] of Object.entries(files)) {
          sizes.set(name, fileSize(data));
          if (signal.aborted) throw abortError(signal);
          hashes.set(name, await hashFile(data, () => new Sha256Hasher()));
        }
        reader = async (path, start, end) => {
          const data = files[path];
          return data === undefined ? null : readFileData(data, start, end);
        };
        fromCache = true;
        break;
      }
      case "fetch":
        reader = (path, start, end) => this.#remoteRead(requestId, path, start, end);
        break;
    }

    // Count weight bytes read, for the "load" phase.
    const weightFiles = (list ?? []).filter((f) => f.endsWith(".safetensors"));
    const weightTotal = weightFiles.reduce((n, f) => n + (sizes.get(f) ?? 0), 0);
    let weightRead = 0;
    let lastReport = 0;
    const read = async (path: string, start?: number, end?: number) => {
      if (signal.aborted) throw abortError(signal);
      const bytes = await reader(path, start, end);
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

    const jsSource = new JsSource(read, list === undefined ? undefined : () => list);
    const wasm = await WasmModel.load(
      jsSource,
      JSON.stringify({
        format: options.quant,
        device: options.device ?? "auto",
        ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
        ...(options.deterministic === true ? { deterministic: true } : {}),
      }),
    );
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
    > & {
      backend: string;
      weightFormat: string;
      kernels: string;
      deterministic: boolean;
      threads: number;
      deviceNote?: string;
      adapter?: string;
      files: { file: string; sha256?: string | null; bytesRead: number; reads: number }[];
    };
    const files: LoadedFile[] = raw.files.map((f) => {
      const sha256 = f.sha256 ?? hashes.get(f.file);
      const size = sizes.get(f.file);
      return {
        file: f.file,
        bytesRead: f.bytesRead,
        ...(sha256 === undefined || sha256 === null ? {} : { sha256 }),
        ...(size === undefined ? {} : { sizeBytes: size }),
      };
    });
    const { weightFormat, kernels, deterministic, threads, backend, deviceNote, adapter, files: _files, ...rest } =
      raw;
    void _files;
    const cpu: CpuInfo = { flavour: engine.flavour, kernels, threads, deterministic };
    const gpu = backend === "webgpu";
    const info: ModelInfo = {
      ...rest,
      ...(repo === undefined ? {} : { repo }),
      ...(revision === undefined ? {} : { revision }),
      device: gpu ? "webgpu" : "cpu",
      backend: gpu ? `WebGPU${adapter === undefined ? "" : ` (${adapter})`}` : describeCpu(cpu),
      ...(gpu ? {} : { cpu }),
      ...(deviceNote === undefined ? {} : { deviceNote }),
      quant: weightFormat,
      files,
      fromCache,
      loadTimeMs: now() - started,
    };
    const id = this.#nextModel++;
    this.#models.set(id, { wasm, sessions: new Map(), info });
    progress({
      phase: "ready",
      loadedBytes: weightTotal,
      totalBytes: weightTotal,
      overallLoadedBytes: weightTotal,
      overallTotalBytes: weightTotal,
    });
    return { model: id, info };
  }

  #remoteRead(requestId: number, path: string, start?: number, end?: number): Promise<Uint8Array | null> {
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
      });
    });
  }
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
