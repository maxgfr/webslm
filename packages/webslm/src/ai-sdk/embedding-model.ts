/** The AI SDK embedding model (specification v4) over a webslm encoder. */

import type {
  EmbeddingModelV4,
  EmbeddingModelV4CallOptions,
  EmbeddingModelV4Result,
  SharedV4Warning,
} from "@ai-sdk/provider";

import { WebslmError, toWebslmError } from "../errors.js";
import type { LoadModelOptions, ModelInfo, Pooling } from "../types.js";
import { abortReason, raceAbort, type ModelSlot } from "./loader.js";
import type { WebslmPreloadOptions } from "./language-model.js";

const PROVIDER = "webslm";
const POOLINGS: readonly Pooling[] = ["cls", "mean", "max", "mean_sqrt_len_tokens", "weightedmean", "lasttoken"];

/** Defaults of every `embed` call; a call's `providerOptions.webslm` takes precedence. */
export interface WebslmEmbeddingCallSettings {
  /** Pooling instead of the model's own (sentence-transformers' `1_Pooling`, else mean). */
  readonly pooling?: Pooling;
  /** L2-normalize the vectors, or not, instead of the model's setting. */
  readonly normalize?: boolean;
}

/** Settings of `webslm.embeddingModel(modelId, settings)`: how to load the encoder, and call defaults. */
export interface WebslmEmbeddingSettings
  extends Omit<LoadModelOptions, "signal">,
    WebslmEmbeddingCallSettings {
  /** Most texts in one `doEmbed` call (default 256; `embedMany` splits larger lists). */
  readonly maxEmbeddingsPerCall?: number;
}

/** The fields of {@link WebslmEmbeddingSettings} that are not load options. */
export const EMBEDDING_SETTING_KEYS = ["pooling", "normalize", "maxEmbeddingsPerCall"] as const satisfies readonly (
  | keyof WebslmEmbeddingSettings
)[];

/** `providerOptions.webslm` of a call, read leniently (unknown keys and wrong types are ignored). */
function callSettings(options: EmbeddingModelV4CallOptions): WebslmEmbeddingCallSettings {
  const raw = options.providerOptions?.[PROVIDER];
  if (raw === undefined) return {};
  const out: { -readonly [K in keyof WebslmEmbeddingCallSettings]: WebslmEmbeddingCallSettings[K] } = {};
  if (typeof raw.pooling === "string" && (POOLINGS as readonly string[]).includes(raw.pooling)) {
    out.pooling = raw.pooling as Pooling;
  }
  if (typeof raw.normalize === "boolean") out.normalize = raw.normalize;
  return out;
}

/**
 * An AI SDK embedding model backed by a webslm encoder (BERT, ModernBERT,
 * model2vec), loaded on the first call and shared by every embedding
 * model of the provider with the same id and load options. Calls run one
 * at a time.
 *
 * ```ts
 * import { webslm } from "webslm/ai-sdk";
 * import { embedMany, cosineSimilarity } from "ai";
 *
 * const { embeddings } = await embedMany({
 *   model: webslm.embeddingModel("sentence-transformers/all-MiniLM-L6-v2"),
 *   values: ["A cat sleeps.", "A kitten naps."],
 * });
 * console.log(cosineSimilarity(embeddings[0], embeddings[1]));
 * ```
 */
export class WebslmEmbeddingModel implements EmbeddingModelV4 {
  readonly specificationVersion = "v4" as const;
  readonly provider = PROVIDER;
  readonly modelId: string;
  readonly maxEmbeddingsPerCall: number;
  /** Calls queue on the one model: nothing to gain in parallel. */
  readonly supportsParallelCalls = false;
  readonly #slot: ModelSlot;
  readonly #settings: WebslmEmbeddingSettings;

  /** @internal Built by the provider (`webslm.embeddingModel(id)`). */
  constructor(modelId: string, slot: ModelSlot, settings: WebslmEmbeddingSettings = {}) {
    this.modelId = modelId;
    this.#slot = slot;
    this.#settings = settings;
    const max = settings.maxEmbeddingsPerCall ?? 256;
    if (!Number.isInteger(max) || max < 1) {
      throw new WebslmError("INVALID_ARGUMENT", "maxEmbeddingsPerCall must be a positive integer");
    }
    this.maxEmbeddingsPerCall = max;
  }

  /** Downloads and loads the encoder now instead of at the first call; resolves to its description. */
  async load(options: WebslmPreloadOptions = {}): Promise<ModelInfo> {
    const loaded = await this.#slot.acquire(options.signal, [this.#settings.onProgress, options.onProgress]);
    return loaded.model.info();
  }

  /** Frees the encoder (once the call in progress ends); the next call loads it again. */
  unload(): Promise<void> {
    return this.#slot.unload();
  }

  async doEmbed(options: EmbeddingModelV4CallOptions): Promise<EmbeddingModelV4Result> {
    const signal = options.abortSignal;
    try {
      const loaded = await this.#slot.acquire(signal, [this.#settings.onProgress]);
      const info = loaded.model.info().embedding;
      if (info === undefined) {
        throw new WebslmError(
          "UNSUPPORTED_TASK",
          `${this.modelId} is a language model; use webslm(id) for it, and an encoder for embeddings`,
        );
      }
      const warnings: SharedV4Warning[] = [];
      if (options.dimensions !== undefined && options.dimensions !== info.dimensions) {
        warnings.push({
          type: "unsupported",
          feature: "dimensions",
          details: `${this.modelId} returns ${info.dimensions} dimensions`,
        });
      }
      const call = { ...pickCallSettings(this.#settings), ...callSettings(options) };
      const result = await raceAbort(
        loaded.lock.run(async () => {
          if (signal?.aborted === true) throw abortReason(signal);
          return loaded.model.embed(options.values, {
            ...call,
            ...(signal === undefined ? {} : { signal }),
          });
        }),
        signal,
      );
      return {
        embeddings: result.vectors.map((v) => Array.from(v)),
        usage: { tokens: result.tokens.reduce((a, b) => a + b, 0) },
        warnings,
      };
    } catch (error) {
      if (signal?.aborted === true) throw abortReason(signal);
      if (error instanceof DOMException) throw error;
      throw toWebslmError(error);
    }
  }
}

function pickCallSettings(settings: WebslmEmbeddingSettings): WebslmEmbeddingCallSettings {
  return {
    ...(settings.pooling === undefined ? {} : { pooling: settings.pooling }),
    ...(settings.normalize === undefined ? {} : { normalize: settings.normalize }),
  };
}
