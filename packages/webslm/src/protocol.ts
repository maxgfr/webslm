/**
 * Messages between the page (client) and the engine (worker).
 *
 * Every request carries an `id`; the engine answers with exactly one
 * `result` or `error` for it, possibly preceded by `progress`, `delta` and
 * `read` messages. `abort` and `readResult` get no answer.
 */

import type { SerializedError } from "./errors.js";
import type {
  Activations,
  AdapterMode,
  Backend,
  DecisionRequest,
  DecisionOptions,
  FileData,
  LoadProgress,
  LoraInfo,
  ModelInfo,
  SpeculativeMode,
} from "./types.js";
import type { ImageModelInfo, ImagePhase, ImageQuant, ImageTextQuant } from "./image.js";
import type { KvCacheType } from "./memory.js";
import type { TrainStep, WireTrainGroup } from "./train.js";
import type { WasmFlavour } from "./wasm-flavour.js";

/** A model source in a form that can be posted to a worker. */
export type WireSource =
  | {
      readonly kind: "hub";
      readonly repo: string;
      readonly revision?: string;
      readonly hubUrl?: string;
      readonly token?: string;
      /** A GGUF file of the repository. */
      readonly file?: string;
    }
  | { readonly kind: "files"; readonly files: Readonly<Record<string, FileData>>; readonly file?: string }
  /** Reads are forwarded to the page with `read` messages. */
  | { readonly kind: "fetch"; readonly file?: string };

export interface WireLoadOptions {
  readonly quant: string;
  /**
   * The caller asked for `quant: "auto"` (and resolved it to `quant` for the
   * WebAssembly engine): the native engine decides again, against the
   * machine's memory and GPU.
   */
  readonly autoQuant?: boolean;
  /**
   * `quant` is the default, not the caller's choice: an encoder then loads
   * in f32 (small models, embeddings compared across texts).
   */
  readonly defaultQuant?: boolean;
  /** `"auto"`, `"cpu"`, `"gpu"` or `"webgpu"`; the engine reports what it used. */
  readonly device?: string;
  /** `"auto"` (default), `"native"` or `"wasm"`. */
  readonly backend?: Backend;
  readonly contextLength?: number;
  readonly kvCache?: KvCacheType;
  readonly kvResidual?: number;
  readonly kvBudget?: number;
  /** Scale of the adapter of a `load` request. */
  readonly adapterScale?: number;
  readonly adapterMode?: AdapterMode;
  readonly cacheDir?: string;
  /** `false` turns the converted-weight cache off. */
  readonly weightCache?: boolean;
  /** The persistent prefix KV cache: on with these limits when set. */
  readonly prefixCache?: { readonly maxBytes?: number; readonly memoryBytes?: number };
  readonly deterministic?: boolean;
  readonly vision?: boolean;
  readonly mtp?: boolean;
  readonly activations?: Activations;
  readonly wasmFlavour?: WasmFlavour;
  readonly threads?: number;
}

/** Load options of a text-to-image pipeline. */
export interface WireImageLoadOptions {
  readonly quant: ImageQuant;
  readonly textQuant?: ImageTextQuant;
  /** `"auto"`, `"cpu"`, `"gpu"` or `"webgpu"`. */
  readonly device?: string;
  readonly backend?: Backend;
  readonly cacheDir?: string;
  readonly wasmFlavour?: WasmFlavour;
  readonly threads?: number;
}

/** Image options as sent to the engine (no signal). */
export interface WireImageOptions {
  readonly width?: number;
  readonly height?: number;
  readonly steps?: number;
  readonly guidance?: number;
  readonly seed?: number;
  readonly negativePrompt?: string;
}

/** Generation options as sent to the engine (no signal). */
export interface WireGenerateOptions {
  readonly maxTokens?: number;
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly minP?: number;
  readonly repetitionPenalty?: number;
  readonly seed?: number;
  readonly stop?: readonly string[];
  readonly templateKwargs?: Readonly<Record<string, unknown>>;
  readonly ignoreStopTokens?: boolean;
  readonly addSpecialTokens?: boolean;
  readonly presencePenalty?: number;
  readonly frequencyPenalty?: number;
  readonly stopTokenIds?: readonly number[];
  /** Alternatives per token; present: log-probabilities are returned. */
  readonly logprobs?: number;
  readonly json?: boolean;
  readonly schema?: Readonly<Record<string, unknown>> | boolean;
  readonly thinkingBudget?: number;
  readonly loopDetection?: boolean;
  readonly contextShift?: boolean | { readonly keep?: number };
  readonly speculative?: SpeculativeMode;
  readonly media?: {
    readonly maxFrames?: number;
    readonly fps?: number;
    readonly longestEdge?: number;
    readonly processor?: Readonly<Record<string, unknown>>;
  };
}

export interface WireMessage {
  readonly role: string;
  /** Text, or parts whose images and videos travel in {@link WireMedia}. */
  readonly content: string | readonly WirePart[];
}

/** A content part as the engine reads it. */
export type WirePart =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "image" }
  | { readonly type: "video" };

/**
 * The images and videos of a `chat` request, one per image or video part
 * in order: `meta` is a JSON array describing each (see `media.ts`),
 * `data` their pixels or image files back to back.
 */
export interface WireMedia {
  readonly meta: string;
  readonly data: Uint8Array;
}

type WithId<T> = T & { readonly id: number };

export type Request = WithId<
  | {
      readonly type: "load";
      readonly source: WireSource;
      /** A LoRA adapter applied at load. */
      readonly adapter?: WireSource;
      readonly options: WireLoadOptions;
    }
  | {
      readonly type: "applyAdapter";
      readonly model: number;
      readonly source: WireSource;
      readonly options: { readonly scale?: number; readonly cacheDir?: string };
    }
  | { readonly type: "removeAdapter"; readonly model: number }
  | {
      readonly type: "chat";
      readonly model: number;
      readonly session?: number;
      readonly messages: readonly WireMessage[];
      readonly media?: WireMedia;
      readonly options: WireGenerateOptions;
    }
  | {
      readonly type: "generate";
      readonly model: number;
      readonly session?: number;
      readonly prompt: string;
      readonly options: WireGenerateOptions;
    }
  | { readonly type: "createSession"; readonly model: number }
  | { readonly type: "forkSession"; readonly model: number; readonly session: number }
  | {
      readonly type: "scoreContinuations";
      readonly model: number;
      readonly session: number;
      readonly prefix: Uint32Array;
      readonly continuations: readonly (readonly number[])[];
    }
  | {
      readonly type: "shiftContext";
      readonly model: number;
      readonly session: number;
      readonly keep: number;
      readonly drop: number;
    }
  | { readonly type: "disposeSession"; readonly model: number; readonly session: number }
  | {
      readonly type: "score";
      readonly model: number;
      readonly session: number;
      readonly ids: Uint32Array;
      readonly options: { readonly logits?: string; readonly hiddenStates?: readonly number[] };
    }
  | {
      readonly type: "step";
      readonly model: number;
      readonly session: number;
      readonly token: number;
      readonly options: { readonly logits?: boolean; readonly hiddenStates?: readonly number[] };
    }
  | { readonly type: "truncate"; readonly model: number; readonly session: number; readonly length: number }
  | { readonly type: "reset"; readonly model: number; readonly session?: number }
  | {
      readonly type: "tokenize";
      readonly model: number;
      readonly text: string;
      readonly addSpecialTokens: boolean;
    }
  | {
      readonly type: "detokenize";
      readonly model: number;
      readonly ids: Uint32Array;
      readonly skipSpecialTokens: boolean;
    }
  | {
      readonly type: "renderChat";
      readonly model: number;
      readonly messages: readonly WireMessage[];
      readonly templateKwargs: Readonly<Record<string, unknown>>;
    }
  | {
      readonly type: "decide";
      readonly model: number;
      readonly request: DecisionRequest;
      readonly options: Omit<DecisionOptions, "signal">;
    }
  | {
      readonly type: "embed";
      readonly model: number;
      readonly texts: readonly string[];
      readonly options: { readonly pooling?: string; readonly normalize?: boolean };
    }
  | {
      readonly type: "loadImage";
      readonly source: WireSource;
      /** A standalone autoencoder replacing the pipeline's decoder. */
      readonly decoder?: WireSource;
      readonly options: WireImageLoadOptions;
    }
  | {
      readonly type: "generateImage";
      readonly model: number;
      readonly prompt: string;
      readonly options: WireImageOptions;
    }
  | {
      readonly type: "transcribe";
      readonly model: number;
      /** Mono PCM samples, or the bytes of a WAV file. */
      readonly audio: Float32Array | Uint8Array;
      readonly options: WireTranscribeOptions;
    }
  | {
      readonly type: "train";
      readonly model: number;
      /** `TrainOptionsJs` as JSON. */
      readonly options: string;
      readonly steps: number;
      readonly groups: readonly WireTrainGroup[];
      readonly format?: "peft" | "dense";
      readonly baseModel?: string;
    }
  | { readonly type: "unload"; readonly model: number }
  | { readonly type: "abort"; readonly target: number }
  | {
      readonly type: "readResult";
      readonly readId: number;
      readonly bytes?: Uint8Array | null;
      readonly error?: SerializedError;
    }
>;

export type RequestType = Request["type"];

export type Response =
  | { readonly type: "result"; readonly id: number; readonly value: unknown }
  | { readonly type: "error"; readonly id: number; readonly error: SerializedError }
  | { readonly type: "progress"; readonly id: number; readonly progress: LoadProgress }
  | {
      readonly type: "delta";
      readonly id: number;
      readonly text: string;
      readonly token: number;
      readonly logprob?: number;
      /** `[token id, log-probability]` pairs, most likely first. */
      readonly topLogprobs?: readonly (readonly [number, number])[];
      readonly forced?: boolean;
    }
  | { readonly type: "prefill"; readonly id: number; readonly done: number; readonly total: number }
  | {
      readonly type: "imageProgress";
      readonly id: number;
      readonly phase: ImagePhase;
      readonly step: number;
      readonly steps: number;
    }
  | { readonly type: "trainStep"; readonly id: number; readonly step: TrainStep }
  | {
      readonly type: "read";
      readonly id: number;
      readonly readId: number;
      readonly path: string;
      readonly start?: number;
      readonly end?: number;
      /**
       * `"adapter"` for files of the LoRA adapter, `"decoder"` for those of
       * an image model's standalone decoder, absent for the model's own.
       */
      readonly target?: "adapter" | "decoder";
    };

/** Value of an `applyAdapter` result (`removeAdapter` resolves to it or `null`). */
export type WireLoraResult = LoraInfo;

/** Options of a `transcribe` request (no signal, no callback). */
export interface WireTranscribeOptions {
  readonly language?: string;
  readonly task?: "transcribe" | "translate";
  readonly maxNewTokens?: number;
  readonly sampleRate?: number;
}

/**
 * Value of a `transcribe` result. Its text streams as `delta` messages
 * (`token` is -1: pieces of text, not tokens).
 */
export interface WireTranscription {
  readonly text: string;
  readonly language: string | null;
  readonly duration: number;
  readonly segments: readonly {
    readonly id: number;
    readonly start: number;
    readonly end: number;
    readonly text: string;
    readonly tokens: readonly number[];
  }[];
  readonly tokens: number;
  readonly stopped: boolean;
}

/** Value of an `embed` result. */
export interface WireEmbedResult {
  readonly data: Float32Array;
  readonly dimensions: number;
  readonly tokens: Uint32Array;
}

/** Value of a `load` result. */
export interface LoadResult {
  readonly model: number;
  readonly info: ModelInfo;
}

/** Value of a `loadImage` result. */
export interface ImageLoadResult {
  readonly model: number;
  readonly info: ImageModelInfo;
}

/** Value of a `generateImage` result. */
export interface WireImageResult {
  readonly width: number;
  readonly height: number;
  readonly seed: number;
  /** Row-major 8-bit RGBA pixels. */
  readonly rgba: Uint8Array;
  readonly timeMs: number;
}

/** Value of a `chat` or `generate` result. */
export interface WireGenerationResult {
  readonly text: string;
  readonly tokens: readonly number[];
  readonly finishReason: "stop" | "stop_string" | "length" | "context_full" | "loop" | "aborted";
  readonly promptTokens: number;
  readonly reusedTokens: number;
  readonly restoredTokens?: number;
  readonly generatedTokens: number;
  readonly droppedTokens: number;
  readonly speculativePasses: number;
  readonly draftedTokens: number;
  readonly acceptedTokens: number;
  readonly decodeDispatches?: number;
  readonly length: number;
  readonly timeToFirstTokenMs: number;
  readonly tokensPerSecond: number;
}

/** Value of a `score` or `step` result. */
export interface WireScoreResult {
  readonly logits?: Float32Array;
  readonly hidden: Readonly<Record<number, Float32Array>>;
  readonly positions: number;
  readonly vocabSize: number;
  readonly hiddenSize: number;
  readonly length: number;
}

/** Buffers to transfer (not copy) along with a score result. */
export function scoreTransferables(result: WireScoreResult): ArrayBuffer[] {
  const buffers: ArrayBuffer[] = [];
  const add = (array: Float32Array | undefined) => {
    if (array !== undefined && array.buffer instanceof ArrayBuffer) buffers.push(array.buffer);
  };
  add(result.logits);
  for (const array of Object.values(result.hidden)) add(array);
  return buffers;
}
