/** Public types of the webslm API. */

import type { WasmFlavour } from "./wasm-flavour.js";

/**
 * Where the model runs. `"auto"` (the default) picks WebGPU for models above
 * ~100M parameters when an adapter is available, the CPU otherwise.
 */
export type Device = "auto" | "cpu" | "webgpu";

/** How weight matrices are stored once loaded. */
export type Quant = "q8" | "q4" | "f32";

/** Checkpoint files held by the page: bytes from OPFS, IndexedDB, an upload, a training job... */
export type FileData = Blob | ArrayBuffer | Uint8Array;

/**
 * Reads a file of the checkpoint (`range` is `[start, end)`, end exclusive),
 * for custom stores: OPFS, IndexedDB, a mirror. Resolve to `null` (or reject
 * with an error whose `code` is `"NOT_FOUND"`) when the file does not exist:
 * optional files such as `generation_config.json` are probed this way.
 */
export type FetchFile = (
  path: string,
  range?: readonly [number, number],
) => Promise<ArrayBuffer | Uint8Array | null | undefined>;

/** Where a checkpoint comes from. A plain string is a Hugging Face repository id. */
export type ModelSource =
  /** A Hugging Face repository, downloaded once into the local cache. */
  | { readonly hub: string; readonly revision?: string; readonly hubUrl?: string }
  /** Files by name: `"config.json"`, `"tokenizer.json"`, `"model.safetensors"`... */
  | { readonly files: Readonly<Record<string, FileData>> }
  /** A custom store. */
  | { readonly fetch: FetchFile };

/**
 * A PEFT LoRA adapter: a Hugging Face repository id (a string or
 * `{ hub }`), files by name (`adapter_config.json` and
 * `adapter_model.safetensors`) or a custom store.
 */
export type AdapterSource = string | ModelSource;

/** Options of {@link Model.applyAdapter}. */
export interface ApplyAdapterOptions {
  /** Multiplies the adapter's effect: `1` (default) applies it as trained, `0` leaves the base unchanged. */
  readonly scale?: number;
  /** Revision of a hub adapter given as a string. */
  readonly revision?: string;
  /** Hugging Face access token for a gated or private adapter repository. */
  readonly token?: string;
  /** Reports downloading the adapter and reading the affected base weights. */
  readonly onProgress?: (progress: LoadProgress) => void;
  readonly signal?: AbortSignal;
}

/** A LoRA adapter merged into a model's weights. */
export interface LoraInfo {
  /** Modules whose weights changed, e.g. `"model.layers.0.self_attn.q_proj"`. */
  readonly modules: readonly string[];
  readonly scale: number;
  /** Largest rank over the modules. */
  readonly rank: number;
  /** `base_model_name_or_path` from `adapter_config.json`. */
  readonly baseModel?: string;
  /** Hub repository id, when the adapter came from the hub. */
  readonly repo?: string;
  /** Commit sha of the hub revision, when the adapter came from the hub. */
  readonly revision?: string;
}

/** Progress of a model load. */
export interface LoadProgress {
  /**
   * `"resolve"`: looking up the revision; `"download"`: fetching files into
   * the cache; `"load"`: reading weights into the engine; `"ready"`: done.
   */
  readonly phase: "resolve" | "download" | "load" | "ready";
  /** File being processed, when there is one. */
  readonly file?: string;
  /** Bytes of `file` done so far. */
  readonly loadedBytes: number;
  /** Size of `file`, when known. */
  readonly totalBytes: number;
  /** Bytes done across all files of the phase. */
  readonly overallLoadedBytes: number;
  /** Size of all files of the phase. */
  readonly overallTotalBytes: number;
  /** Whether `file` was already in the cache. */
  readonly cached?: boolean;
}

export interface LoadModelOptions {
  /**
   * Defaults to `"auto"`: WebGPU for models above ~100M parameters when an
   * adapter is available, the CPU otherwise. `"webgpu"` falls back to the CPU
   * when no GPU device can be created; {@link ModelInfo.deviceNote} says why.
   */
  readonly device?: Device;
  /**
   * Weight format. Defaults to `"q8"`; `"q4"` (4-bit, 16-value blocks) is
   * smaller and less accurate.
   */
  readonly quant?: Quant;
  /** Revision of a hub source given as a string (branch, tag or commit sha). */
  readonly revision?: string;
  /** Hugging Face access token, for gated or private repositories. Sent to the hub only. */
  readonly token?: string;
  /** Largest number of positions a session holds. Defaults to min(4096, model maximum). */
  readonly contextLength?: number;
  /**
   * A PEFT LoRA adapter merged into the weights as they load (in f32,
   * before quantization). It can be swapped or removed later with
   * {@link Model.applyAdapter} and {@link Model.removeAdapter}.
   */
  readonly adapter?: AdapterSource;
  /** Scale of {@link LoadModelOptions.adapter} (default `1`). */
  readonly adapterScale?: number;
  readonly onProgress?: (progress: LoadProgress) => void;
  readonly signal?: AbortSignal;
  /**
   * Run the engine in a dedicated worker (default `true`): a module Worker in
   * browsers, `worker_threads` in Node. `false` runs it on the calling thread.
   */
  readonly worker?: boolean;
  /**
   * Where the cache lives in Node (default `WEBSLM_CACHE_DIR` or
   * `~/.cache/webslm`). Ignored in browsers, which use OPFS.
   */
  readonly cacheDir?: string;
  /**
   * Run on CPU kernels whose results are bit-identical in every WebAssembly
   * build and natively (the `webslm` CLI and the Rust crates), at some cost
   * in speed for `f32`, `f16` and `bf16` weights. Same weights and prompt,
   * same logits, whatever the browser, CPU or thread count.
   */
  readonly deterministic?: boolean;
  /**
   * WebAssembly build to run (advanced; defaults to the fastest one the
   * environment supports: `"threads"` when the page is cross-origin
   * isolated or in Node, `"relaxed"` with relaxed SIMD, else `"simd"`). Each
   * worker instantiates one build: the first model loaded in it decides.
   */
  readonly wasmFlavour?: WasmFlavour;
  /**
   * Size of the thread pool of the `"threads"` build. Defaults to the number
   * of logical cores, at most 8.
   */
  readonly threads?: number;
}

/** How the CPU backend runs a model. */
export interface CpuInfo {
  /** The WebAssembly build. */
  readonly flavour: WasmFlavour;
  /** CPU kernel set, e.g. `"relaxed-simd"`. */
  readonly kernels: string;
  /** Threads the kernels use. */
  readonly threads: number;
  /** Whether the deterministic kernels run (see {@link LoadModelOptions.deterministic}). */
  readonly deterministic: boolean;
}

export interface ChatMessage {
  readonly role: "system" | "user" | "assistant" | (string & {});
  readonly content: string;
}

/** Options of a generation. Unset sampling options come from the checkpoint's `generation_config.json`. */
export interface GenerateOptions {
  /** Largest number of new tokens (default 512). */
  readonly maxTokens?: number;
  /** `0` is greedy decoding. */
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly minP?: number;
  readonly repetitionPenalty?: number;
  /** Seed of the sampler, for reproducible sampling. */
  readonly seed?: number;
  /** Strings that end the generation (not included in the output). */
  readonly stop?: readonly string[];
  /** Extra chat template variables, e.g. `{ enable_thinking: false }` for Qwen3. */
  readonly templateKwargs?: Readonly<Record<string, unknown>>;
  /** Keep generating past stop tokens (for comparisons with reference implementations). */
  readonly ignoreStopTokens?: boolean;
  readonly signal?: AbortSignal;
}

/** Options of {@link Model.generate}. */
export interface CompletionOptions extends GenerateOptions {
  /**
   * Complete the prompt as raw text, without the chat template. By default a
   * string prompt is sent as a user message when the checkpoint has a chat
   * template.
   */
  readonly raw?: boolean;
  /** Called with each text delta. */
  readonly onDelta?: (delta: string) => void;
}

/** Why a generation ended. */
export type FinishReason = "stop" | "stop_string" | "length" | "context_full" | "aborted";

/** Summary of the last generation of a stream. */
export interface GenerationResult {
  readonly text: string;
  /** Every sampled token id, the final stop token included. */
  readonly tokens: readonly number[];
  readonly finishReason: FinishReason;
  /** Tokens in the rendered prompt. */
  readonly promptTokens: number;
  /** Prompt tokens served from the session's cache. */
  readonly reusedTokens: number;
  readonly generatedTokens: number;
  /** Milliseconds from the call to the first token. */
  readonly timeToFirstTokenMs: number;
  /** Decode speed after the first token. */
  readonly tokensPerSecond: number;
}

/** A streamed generation: iterate it for text deltas, await `result` for the summary. */
export interface ChatStream extends AsyncIterable<string> {
  /** Resolves when the generation ends (rejects with its error). */
  readonly result: Promise<GenerationResult>;
  /** Stops the generation; the stream ends with `finishReason: "aborted"`. */
  stop(): void;
}

/** Options of {@link Session.score}. */
export interface ScoreOptions {
  /** Logits of every position, of the last one (default) or none. */
  readonly logits?: "all" | "last" | "none";
  /**
   * Hidden states to return, indexed like `transformers`' `output_hidden_states`:
   * `0` is the embedding output and `i` the residual stream after layer `i`
   * (counted from 1), all before the final norm.
   */
  readonly hiddenStates?: readonly number[];
  readonly signal?: AbortSignal;
}

/** Options of {@link Session.step}. */
export interface StepOptions {
  /** Return the logits (default `true`). */
  readonly logits?: boolean;
  readonly hiddenStates?: readonly number[];
  readonly signal?: AbortSignal;
}

/** Result of {@link Session.score} and {@link Session.step}. */
export interface ScoreOutput {
  /** Row-major `[positions, vocabSize]` (or `[1, vocabSize]` for `"last"`). */
  readonly logits?: Float32Array;
  /** Row-major `[positions, hiddenSize]` per requested index. */
  readonly hidden: Readonly<Record<number, Float32Array>>;
  readonly positions: number;
  readonly vocabSize: number;
  readonly hiddenSize: number;
  /** Positions in the session's cache after the call. */
  readonly length: number;
}

/** A file read while loading. */
export interface LoadedFile {
  readonly file: string;
  /** Hex SHA-256 of the whole file, when known. */
  readonly sha256?: string;
  readonly bytesRead: number;
  readonly sizeBytes?: number;
}

/**
 * Sampling defaults of a checkpoint, read from its `generation_config.json`.
 * Fields the file does not set are absent. The engine applies them when
 * `doSample` is `true` (greedy decoding otherwise), unless a generation
 * overrides them.
 */
export interface GenerationConfig {
  readonly doSample?: boolean;
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly minP?: number;
  readonly repetitionPenalty?: number;
}

/** Description of a loaded model. */
export interface ModelInfo {
  /** Hub repository id, when loaded from the hub. */
  readonly repo?: string;
  /** Commit sha of the hub revision, when loaded from the hub. */
  readonly revision?: string;
  readonly modelType: string;
  readonly architecture: string;
  /** Backend actually used, e.g. `"cpu"`. */
  readonly device: Exclude<Device, "auto">;
  /**
   * Human-readable backend, e.g. `"CPU (wasm, relaxed SIMD, 8 threads)"` or
   * `"WebGPU (Apple M3)"`.
   */
  readonly backend: string;
  /** How the CPU backend runs, when the model runs on it. */
  readonly cpu?: CpuInfo;
  /** Why the requested device was not used, when it was not (no WebGPU, small model under `"auto"`). */
  readonly deviceNote?: string;
  /** The LoRA adapter merged into the weights, if any. */
  readonly lora?: LoraInfo;
  readonly quant: string;
  readonly hiddenSize: number;
  readonly numLayers: number;
  readonly vocabSize: number;
  readonly contextLength: number;
  readonly tiesEmbeddings: boolean;
  readonly hasRecurrentState: boolean;
  readonly hasChatTemplate: boolean;
  readonly stopTokens: readonly number[];
  readonly tokenizer: { readonly vocabSize: number; readonly stopTokenStrings: readonly string[] };
  /** Sampling defaults from the checkpoint's `generation_config.json` (empty when it has none). */
  readonly generationConfig: GenerationConfig;
  readonly files: readonly LoadedFile[];
  /** Whether every file came from the local cache (no download). */
  readonly fromCache: boolean;
  /** Milliseconds spent downloading and loading. */
  readonly loadTimeMs: number;
}
