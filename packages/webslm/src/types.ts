/** Public types of the webslm API. */

import type { KvCacheType } from "./memory.js";
import type { EngineHandle } from "./models.js";
import type { WasmFlavour } from "./wasm-flavour.js";

/**
 * Where the model runs. `"auto"` (the default) picks the GPU for models above
 * ~100M parameters when an adapter is available, the CPU otherwise. `"gpu"`
 * is the GPU of the engine that runs: WebGPU in browsers, Metal, Vulkan or
 * DX12 with the native engine in Node; `"webgpu"` is a synonym kept for
 * existing code. A loaded model reports `"webgpu"` (WebAssembly engine),
 * `"gpu"` (native engine) or `"cpu"`.
 */
export type Device = "auto" | "cpu" | "gpu" | "webgpu";

/**
 * The `speculative` option of a generation (see
 * {@link GenerateOptions.speculative}).
 */
export type SpeculativeMode = "off" | "auto" | "mtp" | `mtp:${number}` | number | boolean;

/**
 * Which build of the engine runs a model in Node (see
 * {@link LoadModelOptions.backend}): `"native"` is the Node-API addon of the
 * engine (native SIMD kernels on every core, the GPU through Metal, Vulkan or
 * DX12), downloaded on first use from the GitHub Release of this version and
 * checked against the SHA-256 the package carries; `"wasm"` the WebAssembly
 * build (the only one in browsers). `"auto"` (the default) picks `"native"`
 * when the addon is available (cached, or downloaded and verified) and the
 * source is a hub model, else `"wasm"`.
 */
export type Backend = "auto" | "native" | "wasm";

/** How weight matrices are stored once loaded. */
export type Quant = "q8" | "q4" | "f32";

/**
 * Precision of the activations multiplied against quantized weights (`"q8"`,
 * `"q4"`). `"quantized"` (the default) quantizes them once per matmul on the
 * CPU (exact integer dot products, fastest); `"f32"` keeps them in f32 and
 * dequantizes the weights instead. WebGPU always uses f32 activations.
 */
export type Activations = "quantized" | "f32";

/**
 * How LoRA adapters run on a model. `"unmerged"` (the default) keeps the
 * adapter beside the weights and adds its delta in f32 (`y = W·x + s·B(A·x)`,
 * PEFT's definition): the weights and the adapter each keep their precision,
 * so `quant: "q8"` with `activations: "f32"` on Q8_0-exact weights gives the
 * logits of `quant: "f32"` with the same adapter bit for bit on the CPU, and
 * applying, swapping or removing an adapter reads no base weights. It costs
 * two small matmuls per adapted layer (a few percent of decode speed on
 * quantized weights). `"merged"` merges the adapter into the weights before
 * they are quantized: no decode cost, but `W + s·B·A` is quantized again,
 * which loses part of the adapter.
 */
export type AdapterMode = "unmerged" | "merged";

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

/**
 * Where a checkpoint comes from. A plain string is a Hugging Face repository id.
 *
 * `file` names a GGUF file of the source to load instead of safetensors
 * weights (e.g. `"SmolLM2-135M-Instruct-Q8_0.gguf"`): its metadata gives
 * the configuration, the tokenizer (unless a `tokenizer.json` sits next to
 * it) and the chat template. A hub repository or a `files` source holding
 * GGUF files and no safetensors loads its preferred GGUF file (Q8_0, else
 * Q4_K_M, Q4_0...) without it; a `fetch` source needs it.
 */
export type ModelSource =
  /** A Hugging Face repository, downloaded once into the local cache. */
  | { readonly hub: string; readonly revision?: string; readonly hubUrl?: string; readonly file?: string }
  /** Files by name: `"config.json"`, `"tokenizer.json"`, `"model.safetensors"`, `"model.gguf"`... */
  | { readonly files: Readonly<Record<string, FileData>>; readonly file?: string }
  /** A custom store. */
  | { readonly fetch: FetchFile; readonly file?: string };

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

/** A LoRA adapter applied to a model. */
export interface LoraInfo {
  /** Adapted modules, e.g. `"model.layers.0.self_attn.q_proj"`. */
  readonly modules: readonly string[];
  readonly scale: number;
  /** Largest rank over the modules. */
  readonly rank: number;
  /** `base_model_name_or_path` from `adapter_config.json`. */
  readonly baseModel?: string;
  /** How the adapter runs (see {@link AdapterMode}). */
  readonly mode: AdapterMode;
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

/** Settings of the persistent prefix KV cache (see {@link LoadModelOptions.prefixCache}). */
export interface PrefixCacheOptions {
  /**
   * Size limit of the stored entries, in bytes (default 1 GB with the
   * WebAssembly engine, 4 GB on the native engine).
   */
  readonly maxBytes?: number;
  /**
   * Native engine: size limit of the in-memory copy kept in front of the
   * directory, in bytes (default 256 MB, held in the process's memory; `0`
   * reads the directory directly).
   */
  readonly memoryBytes?: number;
}

export interface LoadModelOptions {
  /**
   * Defaults to `"auto"`: the GPU for models above ~100M parameters when an
   * adapter is available (a hardware one with the native engine, which skips
   * software rasterizers and checks the model fits the GPU's memory first),
   * the CPU otherwise. With the WebAssembly engine, `"gpu"` (or `"webgpu"`)
   * falls back to the CPU when no GPU device can be created; with the native
   * engine it fails with `UNSUPPORTED_DEVICE` instead, as `webslm run --device
   * gpu` does. {@link ModelInfo.deviceNote} says why a device was not used.
   */
  readonly device?: Device;
  /**
   * The engine build in Node (see {@link Backend}). `"native"` fails with
   * `UNSUPPORTED_DEVICE` when the addon is not available (no build for this
   * platform, offline without it in the cache, a failed download or checksum,
   * or a browser); `"wasm"` keeps the WebAssembly build. {@link
   * ModelInfo.runtime} reports which one runs.
   */
  readonly backend?: Backend;
  /**
   * Weight format. Defaults to `"q8"`; `"q4"` (4-bit, 16-value blocks) is
   * smaller and less accurate. `"auto"` estimates the memory of the model
   * before downloading it (config.json and the safetensors headers) and
   * loads Q8_0 unless it does not fit this environment's memory
   * (`navigator.deviceMemory`, the WebGPU adapter limits, the 4 GiB of
   * WebAssembly), then Q4 ({@link ModelInfo.quantNote} says why; see
   * `fitModel`).
   */
  readonly quant?: Quant | "auto";
  /**
   * Precision of the activations against quantized weights (default
   * `"quantized"`). With `"f32"`, `quant: "q8"` on a checkpoint whose
   * matrices hold exact Q8_0 values (a Q8_0 model dequantized to f32) gives
   * the results of `quant: "f32"`, bit for bit on the CPU, at a quarter of
   * the memory; matmuls against quantized weights run slower on the CPU.
   */
  readonly activations?: Activations;
  /** Revision of a hub source given as a string (branch, tag or commit sha). */
  readonly revision?: string;
  /** Hugging Face access token, for gated or private repositories. Sent to the hub only. */
  readonly token?: string;
  /** Largest number of positions a session holds. Defaults to min(4096, model maximum). */
  readonly contextLength?: number;
  /**
   * How full-attention layers store keys and values (default `"f32"`).
   * `"int8"` quantizes them in the KIVI layout (keys per channel, values
   * per token, the most recent {@link LoadModelOptions.kvResidual} positions
   * kept in f32): about 3 times less memory at 4096 positions, on the CPU
   * and WebGPU, at a small cost in accuracy. `"int4"` stores 4-bit codes
   * with f16 scales, keys per channel over groups of 32 positions (KIVI),
   * values per position after a rotation (a Walsh–Hadamard transform with
   * random signs) that spreads their outlier channels: about 6 times less
   * memory at 4096 positions,
   * at a larger cost in accuracy (see the README). Sliding-window and recurrent
   * layers keep their own small states. Encoders (embedding models) have
   * no KV cache and ignore this and the other KV options.
   */
  readonly kvCache?: KvCacheType;
  /** Int8 or int4 KV cache: the most recent positions kept in f32 (default 128, rounded up to a multiple of 32). */
  readonly kvResidual?: number;
  /**
   * Opt-in KV eviction: most positions a full-attention layer keeps (at
   * least 16). Past it, the cache drops positions instead of growing: it
   * keeps the first 4 (attention sinks), the most recent quarter of the
   * budget, and the keys least similar to their head's mean key (KeyDiff),
   * so generation goes on past the budget in bounded memory. Off by
   * default; deterministic. Answers that need a detail from the middle of a
   * long prompt may lose it.
   */
  readonly kvBudget?: number;
  /**
   * A PEFT LoRA adapter applied at load, in {@link LoadModelOptions.adapterMode}.
   * It can be swapped or removed later with {@link Model.applyAdapter} and
   * {@link Model.removeAdapter}.
   */
  readonly adapter?: AdapterSource;
  /** Scale of {@link LoadModelOptions.adapter} (default `1`). */
  readonly adapterScale?: number;
  /**
   * How LoRA adapters run on this model, the one given at load and those
   * applied later (default `"unmerged"`; see {@link AdapterMode}).
   */
  readonly adapterMode?: AdapterMode;
  readonly onProgress?: (progress: LoadProgress) => void;
  readonly signal?: AbortSignal;
  /**
   * Run the engine in a dedicated worker (default `true`): a module Worker in
   * browsers, `worker_threads` in Node. `false` runs it on the calling thread.
   */
  readonly worker?: boolean;
  /**
   * Load into an engine shared with other models (from `createEngine()`)
   * instead of starting one: several models in one worker. `worker` is then
   * ignored, and `unload()` keeps the engine running.
   */
  readonly engine?: EngineHandle;
  /**
   * Where the cache lives in Node (default `WEBSLM_CACHE_DIR`, else the
   * command-line tool's cache directory: `~/Library/Caches/webslm` on macOS,
   * `%LOCALAPPDATA%\webslm\cache` on Windows, `$XDG_CACHE_HOME/webslm` or
   * `~/.cache/webslm` on Linux). Ignored in browsers, which use OPFS.
   */
  readonly cacheDir?: string;
  /**
   * Keep the converted (Q8_0 or 4-bit) weights of a hub model in the cache
   * (OPFS in browsers, the cache directory in Node), so that the next load
   * reads them instead of converting the checkpoint again; `info().weightCache`
   * reports what the load did. Default `true`; `WEBSLM_QUANT_CACHE=0` turns
   * it off in Node, as for the command-line tool.
   */
  readonly weightCache?: boolean;
  /**
   * Keep the state of the model at block boundaries of prompts (a long
   * system prompt, the history of a conversation) in a persistent prefix KV
   * cache, so that a later prompt starting with the same tokens, in this or
   * another session or after a reload, loads that state instead of running
   * the model over them again ({@link GenerationResult.restoredTokens}).
   * Entries live in the cache (OPFS in browsers, `<cacheDir>/prefix-kv` in
   * Node, shared with `webslm run --prefix-cache`), keyed by the model, its
   * revision, weight format, KV storage and engine; a hit generates the same
   * tokens as a run without the cache. Off by default; `true` keeps up to
   * 1 GB of entries (4 GB on the native engine), evicting the least
   * recently used. Remove them with `clearPrefixCache()`.
   */
  readonly prefixCache?: boolean | PrefixCacheOptions;
  /**
   * Run on CPU kernels whose results are bit-identical in every WebAssembly
   * build and natively (the `webslm` CLI and the Rust crates), at some cost
   * in speed for `f32`, `f16` and `bf16` weights. Same weights and prompt,
   * same logits, whatever the browser, CPU or thread count.
   */
  readonly deterministic?: boolean;
  /**
   * `false` loads a vision-language checkpoint without its vision encoder,
   * as a text-only model, to save its memory (Qwen3.5-0.8B's encoder has
   * 100M parameters). Default `true`.
   */
  readonly vision?: boolean;
  /**
   * Load the multi-token prediction head of checkpoints that ship one
   * (Qwen3.5), so that `speculative: "mtp"` (and `"auto"`) can draft with
   * it. Default `false`: the head costs memory (about 57 MB on
   * Qwen3.5-0.8B in Q8, plus a one-layer KV cache per generation).
   * Ignored for checkpoints without a head.
   */
  readonly mtp?: boolean;
  /**
   * WebAssembly build to run (advanced; defaults to the fastest one the
   * environment supports: `"threads"` when the page is cross-origin
   * isolated or in Node, `"relaxed"` with relaxed SIMD, else `"simd"`). Each
   * worker instantiates one build: the first model loaded in it decides.
   * A build missing from a package built from source (see the README)
   * fails with `UNSUPPORTED_DEVICE`; the automatic choice skips it. Under
   * `backend: "auto"`, naming a build runs WebAssembly.
   */
  readonly wasmFlavour?: WasmFlavour;
  /**
   * Size of the thread pool of the `"threads"` build. Defaults to the number
   * of logical cores, at most 8. On the native engine, the size of its CPU
   * thread pool (default: the available cores, capped by the cgroup CPU
   * quota), set by the first native load of the process.
   */
  readonly threads?: number;
}

/** How the CPU backend runs a model. */
export interface CpuInfo {
  /** The WebAssembly build, or `"native"` for the native engine. */
  readonly flavour: WasmFlavour | "native";
  /** CPU kernel set, e.g. `"relaxed-simd"`. */
  readonly kernels: string;
  /** Threads the kernels use. */
  readonly threads: number;
  /** Whether the deterministic kernels run (see {@link LoadModelOptions.deterministic}). */
  readonly deterministic: boolean;
  /**
   * Why the WebAssembly build is not the one the environment supports best:
   * the automatic choice skipped builds that are not installed (a package
   * built from source with only some flavours).
   */
  readonly flavourNote?: string;
}

export interface ChatMessage {
  readonly role: "system" | "user" | "assistant" | (string & {});
  /** The text of the message. */
  readonly content: string;
  /**
   * Images and videos sent with the message, placed before its text
   * (vision-language models, see `ModelInfo.vision`).
   */
  readonly media?: readonly MediaPart[];
}

/** An image or a video of a message. */
export type MediaPart =
  | { readonly type: "image"; readonly image: ImageInput }
  | { readonly type: "video"; readonly video: VideoInput };

/** One part of a {@link MultimodalMessage}. */
export type ContentPart = { readonly type: "text"; readonly text: string } | MediaPart;

/**
 * A message whose content interleaves text, images and videos in any
 * order, as `Model.chat`, `Session.chat` and `generate` also take.
 */
export interface MultimodalMessage {
  readonly role: "system" | "user" | "assistant" | (string & {});
  readonly content: readonly ContentPart[];
}

/** What the chat methods take: a {@link ChatMessage} or a {@link MultimodalMessage}. */
export type ChatInputMessage = ChatMessage | MultimodalMessage;

/**
 * Decoded RGBA pixels, row by row (`channels`: 4 by default; 3 for RGB, 1
 * for gray).
 */
export interface RawImage {
  readonly data: Uint8Array | Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  readonly channels?: 1 | 3 | 4;
}

/**
 * An image: a URL (`https:`, `data:`, `blob:`), the bytes of a PNG, JPEG,
 * WebP or GIF file, a `Blob`, an `ImageBitmap`, `ImageData`, an image,
 * canvas or video element (its current frame), or decoded pixels. In Node,
 * image files are decoded by the native engine; the WebAssembly engine
 * takes pixels there.
 */
export type ImageInput =
  | string
  | URL
  | Uint8Array
  | ArrayBuffer
  | Blob
  | ImageBitmap
  | ImageData
  | HTMLImageElement
  | HTMLCanvasElement
  | HTMLVideoElement
  | OffscreenCanvas
  | RawImage;

/** Frames of a video, already sampled. */
export interface VideoFrames {
  readonly frames: readonly ImageInput[];
  /** Frames per second of `frames` (the timestamps are `i / fps`). */
  readonly fps?: number;
  /** Time of each frame in seconds (in place of `fps`). */
  readonly timestamps?: readonly number[];
  /** Length of the whole video in seconds. */
  readonly duration?: number;
}

/**
 * A video: a `<video>` element, a URL or a `Blob` (sampled in the browser
 * by seeking a `<video>` element, see {@link MediaOptions}), or frames.
 */
export type VideoInput = HTMLVideoElement | string | URL | Blob | VideoFrames;

/** How the images and videos of a conversation are read. */
export interface MediaOptions {
  /** Most frames sampled from a video (default 32). */
  readonly maxFrames?: number;
  /** Frames sampled per second of video (default 2; the model's processor may keep fewer). */
  readonly fps?: number;
  /**
   * Longest image side the processor scales images to, in place of the
   * checkpoint's (SmolVLM): smaller values give fewer tiles and tokens.
   */
  readonly longestEdge?: number;
  /**
   * Processor settings replacing the checkpoint's (`preprocessor_config.json`
   * keys, e.g. `{ max_image_tokens: 64 }` for LFM2-VL).
   */
  readonly processor?: Readonly<Record<string, unknown>>;
}

/**
 * Options of a generation. Unset sampling options come from the model card's
 * recommendation for the curated models (`CURATED_MODELS`, see
 * `recommendedSampling`), else from the checkpoint's `generation_config.json`
 * (greedy decoding when it does not ask for sampling).
 */
export interface GenerateOptions {
  /** Largest number of new tokens (default 512). */
  readonly maxTokens?: number;
  /** `0` is greedy decoding (and turns the recommended sampling off). */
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
  /** Penalty on tokens already generated, once each (OpenAI's presence penalty; 0 disables). */
  readonly presencePenalty?: number;
  /** Penalty on tokens already generated, per occurrence (OpenAI's frequency penalty; 0 disables). */
  readonly frequencyPenalty?: number;
  /** Token ids that end the generation, besides the checkpoint's own (left out of the text). */
  readonly stopTokens?: readonly number[];
  /**
   * Per-token log-probabilities, passed to `onToken`: `true` for the chosen
   * token's, a number `n` for those of the `n` most likely tokens too (at
   * most 20). They are the model's own (before temperature, penalties and
   * constraints).
   */
  readonly logprobs?: boolean | number;
  /**
   * Answer with a JSON object: the output is constrained token by token to
   * valid JSON (a reasoning block before it stays free). Generation ends as
   * soon as the object is closed; `maxTokens` can still cut it.
   */
  readonly json?: boolean;
  /**
   * Answer with JSON following this JSON schema. Supported: `type` (or a
   * list of types, each listed once), `properties`, `required`,
   * `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`,
   * `const`. Keywords it cannot enforce (`pattern`, `format`, `minimum`,
   * `anyOf`, `$ref`...) are rejected with `INVALID_ARGUMENT`.
   */
  readonly schema?: Readonly<Record<string, unknown>> | boolean;
  /**
   * Most tokens of a reasoning block (`<think>…</think>`, Qwen3): the engine
   * then closes it and the model goes on with its answer.
   */
  readonly thinkingBudget?: number;
  /** Stop (`finishReason: "loop"`) when the output starts repeating itself. */
  readonly loopDetection?: boolean;
  /**
   * When the context is full, drop the oldest tokens (keeping the first
   * `keep`, by default the system message) and go on, instead of stopping
   * with `"context_full"`.
   */
  readonly contextShift?: boolean | { readonly keep?: number };
  /**
   * Speculative decoding: the same tokens, several per forward pass when
   * the drafted ones hold. `"off"` (the default); `"auto"` (drafts from the
   * text itself, which pays off when the answer repeats its context: code
   * edits, extraction, summaries; with the MTP head loaded, see
   * {@link LoadModelOptions.mtp}, it drafts with the head otherwise; as
   * many drafted tokens per pass as pay off on this device, none when
   * nothing does); the number of tokens to draft per pass (1 to 15);
   * `"mtp"` (drafts of the checkpoint's multi-token prediction head, as
   * many as pay off) or `"mtp:k"` (k per pass), which need the head;
   * `true` is `"auto"`. Steps that need every logit (`logprobs`, `json`,
   * `schema`) run one token at a time. See `acceptedTokens` and
   * `draftedTokens` in the result.
   */
  readonly speculative?: SpeculativeMode;
  /** How the images and videos of the messages are read (vision-language models). */
  readonly media?: MediaOptions;
  /**
   * Called with every generated token. Returning `false` stops the
   * generation right there (`finishReason: "aborted"`): the output ends
   * with this token.
   */
  readonly onToken?: (token: GeneratedToken) => boolean | void;
  /** Progress of the prompt, processed in pieces before the first token. */
  readonly onPrefill?: (progress: { readonly done: number; readonly total: number }) => void;
  readonly signal?: AbortSignal;
}

/** A generated token, as {@link GenerateOptions.onToken} sees it. */
export interface GeneratedToken {
  readonly id: number;
  /** Text this token completes (may be empty, or include held-back text). */
  readonly text: string;
  /** Natural log of its probability, when `logprobs` is set. */
  readonly logprob?: number;
  /** The most likely tokens at this position, when `logprobs` is a number. */
  readonly topLogprobs?: readonly { readonly id: number; readonly logprob: number }[];
  /** Whether the engine forced this token (thinking budget) instead of sampling it. */
  readonly forced: boolean;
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
export type FinishReason = "stop" | "stop_string" | "length" | "context_full" | "loop" | "aborted";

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
  /**
   * Of {@link GenerationResult.reusedTokens}, those loaded from the
   * persistent prefix cache ({@link LoadModelOptions.prefixCache}).
   */
  readonly restoredTokens?: number;
  readonly generatedTokens: number;
  /** Tokens dropped from the context by `contextShift`. */
  readonly droppedTokens: number;
  /** Forward passes that verified drafted tokens (`speculative`). */
  readonly speculativePasses: number;
  /** Tokens drafted and verified by those passes. */
  readonly draftedTokens: number;
  /** Drafted tokens the model confirmed: `acceptedTokens / draftedTokens` is the acceptance rate. */
  readonly acceptedTokens: number;
  /**
   * WebGPU kernel dispatches recorded for the tokens after the first
   * (`decodeDispatches / (generatedTokens - 1)` per decoded token, the
   * number decode speed follows on small models); absent on the CPU.
   */
  readonly decodeDispatches?: number;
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

/** What a load did with the converted-weight cache. */
export interface WeightCacheInfo {
  /**
   * `"hit"`: the converted weights were read from the cache instead of
   * converting the checkpoint; `"written"`: they were converted and stored
   * for the next load; `"failed"`: storing them failed (nothing is kept);
   * `"off"`: not used (turned off, a float format such as `"f32"`, a source
   * other than the hub, or storage that cannot hold it).
   */
  readonly status: "hit" | "written" | "failed" | "off";
  /** Bytes read from the cache, or stored in it. */
  readonly bytes: number;
}

/** Memory of a loaded model ({@link ModelInfo.memory}), in bytes. */
export interface ModelMemory {
  /** Weights in their stored formats. */
  readonly weights: number;
  /** KV caches and recurrent states of one session at {@link ModelMemory.contextLength} positions. */
  readonly kvCache: number;
  /** What one more position adds to the KV cache (0 once {@link LoadModelOptions.kvBudget} caps it). */
  readonly kvPerToken: number;
  /** How full-attention layers store keys and values ({@link LoadModelOptions.kvCache}). */
  readonly kvCacheType: KvCacheType;
  /** Positions an int8 or int4 KV cache keeps in f32. */
  readonly kvResidual?: number;
  /** The KV eviction budget ({@link LoadModelOptions.kvBudget}), when on. */
  readonly kvBudget?: number;
  /** Activations of a prefill batch. */
  readonly scratch: number;
  /** Weights, KV cache and scratch together. */
  readonly total: number;
  /** Positions {@link ModelMemory.kvCache} is sized for. */
  readonly contextLength: number;
  /** Bytes the device holds with good performance, when known. */
  readonly deviceBudget?: number;
  /** Largest single buffer the device allocates, when limited (KV caches are paged below it). */
  readonly maxBuffer?: number;
}

/** Description of a loaded model. */
/** Pooling of the token vectors of a text into one embedding (sentence-transformers' modes). */
export type Pooling = "cls" | "mean" | "max" | "mean_sqrt_len_tokens" | "weightedmean" | "lasttoken";

/** The embeddings of an encoder, in {@link ModelInfo.embedding}. */
export interface EmbeddingInfo {
  /** Length of an embedding. */
  readonly dimensions: number;
  /** Pooling modes, concatenated in this order (`1_Pooling/config.json`; mean for a plain checkpoint). */
  readonly pooling: readonly Pooling[];
  /** Whether vectors are L2-normalized (a `Normalize` module, or model2vec's `normalize`). */
  readonly normalize: boolean;
  /** Largest number of tokens read from a text; longer texts are cut. */
  readonly maxLength?: number;
}

/** Options of {@link Model.embed}. */
export interface EmbedOptions {
  /** Pooling instead of the model's (static models pool by mean only). */
  readonly pooling?: Pooling;
  /** L2-normalize the vectors, or not, instead of the model's setting. */
  readonly normalize?: boolean;
  readonly signal?: AbortSignal;
}

/** What {@link Model.embed} returns. */
export interface Embeddings {
  /** One vector per text, in order (views on {@link Embeddings.data}). */
  readonly vectors: readonly Float32Array[];
  /** The vectors one after the other. */
  readonly data: Float32Array;
  /** Length of each vector. */
  readonly dimensions: number;
  /** Tokens read from each text (texts longer than the model's limit are cut). */
  readonly tokens: readonly number[];
}

/** What a speech recognition model (Whisper) reads, in {@link ModelInfo.speech}. */
export interface SpeechInfo {
  /** Sample rate the model reads (16000); other rates are resampled. */
  readonly sampleRate: number;
  /** Mel bins of the features (80, or 128 for large-v3 checkpoints). */
  readonly melBins: number;
  /** Seconds of audio per window (30): longer audio is transcribed one window after the other. */
  readonly windowSeconds: number;
  /** Whether the model knows several languages (and translates into English). */
  readonly multilingual: boolean;
  /** Codes of the languages it has tokens for (empty for English-only models). */
  readonly languages: readonly string[];
}

/**
 * Audio for {@link Model.transcribe}: mono PCM samples (`Float32Array`, at
 * {@link TranscribeOptions.sampleRate}, 16 kHz by default), or an encoded
 * file (`ArrayBuffer`, `Uint8Array` or `Blob`). WAV files are decoded by the
 * engine everywhere; browsers decode the other formats (MP3, Ogg, WebM, M4A...)
 * with Web Audio first. In Node, pass PCM or WAV (convert other formats with
 * ffmpeg, e.g. `ffmpeg -i in.mp3 -ac 1 -ar 16000 out.wav`).
 */
export type AudioInput = Float32Array | ArrayBuffer | Uint8Array | Blob;

/** Options of {@link Model.transcribe}. */
export interface TranscribeOptions {
  /**
   * The spoken language: a code (`"en"`), an English name (`"french"`) or a
   * token (`"<|fr|>"`). Default: detected from the first 30 s (ignored by
   * English-only models, which take only English).
   */
  readonly language?: string;
  /** `"transcribe"` (default), or `"translate"` into English (multilingual models). */
  readonly task?: "transcribe" | "translate";
  /** Largest number of tokens per 30 s window (default: the model's limit, 448 positions). */
  readonly maxNewTokens?: number;
  /** Sample rate of PCM input, 4000 to 768000 Hz (default 16000; other rates are resampled). Ignored for files. */
  readonly sampleRate?: number;
  /** Stops the transcription: the promise rejects with an `ABORTED` error. */
  readonly signal?: AbortSignal;
  /** Receives the text as it is generated, piece by piece. */
  readonly onToken?: (text: string) => void;
}

/** One 30 s window of a {@link Transcription}. */
export interface TranscriptionSegment {
  readonly id: number;
  /** Start and end of the window, in seconds. */
  readonly start: number;
  readonly end: number;
  readonly text: string;
  /** Token ids generated for the window (no prompt, no end token). */
  readonly tokens: readonly number[];
}

/** What {@link Model.transcribe} resolves to. */
export interface Transcription {
  /** The whole text, trimmed. */
  readonly text: string;
  /** The language code used (given or detected); absent for English-only models. */
  readonly language?: string;
  /** Length of the audio, in seconds. */
  readonly duration: number;
  readonly segments: readonly TranscriptionSegment[];
  /** Tokens generated, over every window. */
  readonly tokens: number;
}

/** A typed decision question. Noul always orders false before true. */
export type DecisionQuestion =
  | { readonly type: "choice" | "score"; readonly question: string; readonly options: readonly string[] }
  | { readonly type: "noul"; readonly question: string; readonly options?: never };

export interface DecisionRequest {
  readonly state: string;
  readonly questions: readonly DecisionQuestion[];
}

export interface DecisionOptions {
  /** A trained head by default; opt in to generic, uncalibrated LM scoring. */
  readonly mode?: "head" | "lm-scoring";
  /** Reduction of continuation token log-probabilities (LM scoring only). */
  readonly reduction?: "sum" | "mean";
  readonly signal?: AbortSignal;
}

export interface DecisionInfo {
  readonly kind: "head" | "lm-scoring";
  readonly types: readonly DecisionQuestion["type"][];
  readonly temperatures: Readonly<Record<string, number>>;
}

export interface DecisionResult {
  readonly type: DecisionQuestion["type"];
  /** One probability per option, in input order (false, true for noul). */
  readonly probs: Float32Array;
  readonly calibrated: boolean;
  /** Zero-based winning option, for choice. */
  readonly choice?: number;
  readonly confidence?: number;
  /** Expected zero-based level, for score. */
  readonly expected?: number;
  readonly pTrue?: number;
}

export interface ModelInfo {
  /** Hub repository id, when loaded from the hub. */
  readonly repo?: string;
  /** Commit sha of the hub revision, when loaded from the hub. */
  readonly revision?: string;
  /**
   * Set when a hub source that names no GGUF `file` runs one from the cache
   * without network access, and the repository runs another one by default,
   * or may: which file is used, and why.
   */
  readonly fileNote?: string;
  readonly modelType: string;
  readonly architecture: string;
  /**
   * Device actually used: `"cpu"`, `"webgpu"` (the WebAssembly engine on
   * WebGPU) or `"gpu"` (the native engine on Metal, Vulkan or DX12).
   */
  readonly device: Exclude<Device, "auto">;
  /** The engine build that runs the model (see {@link LoadModelOptions.backend}). */
  readonly runtime: Exclude<Backend, "auto">;
  /** Why `backend: "auto"` did not pick the native engine, in Node. */
  readonly runtimeNote?: string;
  /**
   * Human-readable backend, e.g. `"CPU (wasm, relaxed SIMD, 8 threads)"`,
   * `"WebGPU (Apple M3)"`, `"CPU (native, neon-i8mm, 10 threads)"` or
   * `"GPU (native, Apple M5, Metal)"`.
   */
  readonly backend: string;
  /** How the CPU backend runs, when the model runs on it. */
  readonly cpu?: CpuInfo;
  /** Why the requested device was not used, when it was not (no WebGPU, small model under `"auto"`). */
  readonly deviceNote?: string;
  /** The LoRA adapter merged into the weights, if any. */
  readonly lora?: LoraInfo;
  readonly quant: string;
  /** Why `quant: "auto"` did not load Q8_0, when it did not. */
  readonly quantNote?: string;
  /** Precision of the activations against quantized weights (`"f32"` on WebGPU). */
  readonly activations: Activations;
  readonly hiddenSize: number;
  readonly numLayers: number;
  readonly vocabSize: number;
  readonly contextLength: number;
  readonly tiesEmbeddings: boolean;
  readonly hasRecurrentState: boolean;
  readonly hasChatTemplate: boolean;
  /**
   * What a vision-language model takes besides text: images, and videos
   * when its processor samples them (absent for text models).
   */
  readonly vision?: { readonly images: boolean; readonly videos: boolean };
  /**
   * What `embed` returns by default, for an encoder (an embedding model:
   * BERT, ModernBERT, model2vec); absent for language models.
   */
  readonly embedding?: EmbeddingInfo;
  readonly decision?: DecisionInfo;
  /**
   * What `transcribe` reads, for a speech recognition model (Whisper);
   * absent for other models.
   */
  readonly speech?: SpeechInfo;
  readonly stopTokens: readonly number[];
  readonly tokenizer: { readonly vocabSize: number; readonly stopTokenStrings: readonly string[] };
  /** Sampling defaults from the checkpoint's `generation_config.json` (empty when it has none). */
  readonly generationConfig: GenerationConfig;
  readonly files: readonly LoadedFile[];
  /** Whether every file came from the local cache (no download). */
  readonly fromCache: boolean;
  /** What the load did with the converted-weight cache ({@link LoadModelOptions.weightCache}). */
  readonly weightCache: WeightCacheInfo;
  /** Memory of the model, estimated at load: weights, KV cache and scratch, against the device's limits. */
  readonly memory: ModelMemory;
  /** Milliseconds spent downloading and loading. */
  readonly loadTimeMs: number;
}
