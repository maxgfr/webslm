/**
 * webslm as an [AI SDK](https://ai-sdk.dev) provider: small language models
 * running in the page (or in Node), behind `generateText`, `streamText` and
 * everything else built on the AI SDK's language model interface.
 *
 * ```ts
 * import { webslm } from "webslm/ai-sdk";
 * import { generateText, streamText } from "ai";
 *
 * const { text } = await generateText({
 *   model: webslm("HuggingFaceTB/SmolLM2-360M-Instruct"),
 *   prompt: "Write a haiku about the sea",
 * });
 * ```
 *
 * Encoders (BERT, ModernBERT, model2vec) are embedding models, behind
 * `embed` and `embedMany`:
 *
 * ```ts
 * import { embedMany } from "ai";
 *
 * const { embeddings } = await embedMany({
 *   model: webslm.embeddingModel("sentence-transformers/all-MiniLM-L6-v2"),
 *   values: ["sunny day at the beach", "rainy afternoon in the city"],
 * });
 * ```
 *
 * `ai` (v7) and `@ai-sdk/provider` (v4) are optional peer dependencies of
 * `webslm`: install them to use this entry point.
 *
 * @packageDocumentation
 */

import type { ProviderV4 } from "@ai-sdk/provider";

import { WebslmError } from "../errors.js";
import { loadModel } from "../models.js";
import {
  EMBEDDING_SETTING_KEYS,
  WebslmEmbeddingModel,
  type WebslmEmbeddingSettings,
} from "./embedding-model.js";
import { CALL_SETTING_KEYS, WebslmLanguageModel, type WebslmModelSettings } from "./language-model.js";
import {
  ModelSlot,
  pickLoadOptions,
  slotKey,
  type WebslmEngine,
  type WebslmLoadOptions,
} from "./loader.js";

export {
  CURATED_MODELS,
  curatedModel,
  RECOMMENDED_SAMPLING,
  recommendedSampling,
  type CheckpointTraits,
  type CuratedModel,
  type SamplingDefaults,
  type SamplingSet,
} from "../curated.js";
export { searchModels, type HubModel, type SearchModelsOptions } from "../hub.js";
export { DEFAULT_MODEL } from "../simple.js";
export type { LoadModelOptions, LoadProgress, ModelInfo } from "../types.js";
export {
  WebslmLanguageModel,
  type WebslmCallSettings,
  type WebslmModelSettings,
  type WebslmPreloadOptions,
} from "./language-model.js";
export {
  WebslmEmbeddingModel,
  type WebslmEmbeddingCallSettings,
  type WebslmEmbeddingSettings,
} from "./embedding-model.js";
export type { WebslmEngine, WebslmLoadOptions } from "./loader.js";

/** Options of {@link createWebslm}. */
export interface WebslmProviderSettings {
  /**
   * Load options of every model of the provider (device, quant, cache
   * directory, worker, Hub token...). A model's own settings take precedence.
   */
  readonly loadOptions?: WebslmLoadOptions;
  /** What loads the models (defaults to webslm's `loadModel`). */
  readonly engine?: WebslmEngine;
}

/**
 * An AI SDK provider of webslm models. Call it with a Hugging Face
 * repository id; the language models it returns for one id and the same
 * load options share one loaded model.
 */
export interface WebslmProvider extends ProviderV4 {
  (modelId: string, settings?: WebslmModelSettings): WebslmLanguageModel;
  languageModel(modelId: string, settings?: WebslmModelSettings): WebslmLanguageModel;
  /** An encoder (BERT, ModernBERT, model2vec) as an embedding model, for `embed` and `embedMany`. */
  embeddingModel(modelId: string, settings?: WebslmEmbeddingSettings): WebslmEmbeddingModel;
  /** Frees every model this provider loaded (each loads again on its next call). */
  unloadAll(): Promise<void>;
}

function unsupportedModel(kind: string): never {
  throw new WebslmError("INVALID_ARGUMENT", `webslm provides language and embedding models, not ${kind} models`);
}

function checkModelId(modelId: string): string {
  if (typeof modelId !== "string" || modelId.trim() === "") {
    throw new WebslmError("INVALID_ARGUMENT", "the model id must be a Hugging Face repository id");
  }
  return modelId.trim();
}

/**
 * Creates a provider with its own load options and model cache.
 *
 * ```ts
 * import { createWebslm } from "webslm/ai-sdk";
 *
 * const local = createWebslm({ loadOptions: { device: "cpu", quant: "q4" } });
 * const model = local("Qwen/Qwen3-0.6B", { think: false });
 * ```
 */
export function createWebslm(options: WebslmProviderSettings = {}): WebslmProvider {
  const engine = options.engine ?? { loadModel };
  const slots = new Map<string, ModelSlot>();

  const slotFor = (id: string, loadOptions: WebslmLoadOptions): ModelSlot => {
    const key = slotKey(id, loadOptions);
    let slot = slots.get(key);
    if (slot === undefined) {
      slot = new ModelSlot(engine, id, loadOptions);
      slots.set(key, slot);
    }
    return slot;
  };

  const languageModel = (modelId: string, settings: WebslmModelSettings = {}): WebslmLanguageModel => {
    const id = checkModelId(modelId);
    const loadOptions = { ...options.loadOptions, ...pickLoadOptions(settings, CALL_SETTING_KEYS) };
    return new WebslmLanguageModel(id, slotFor(id, loadOptions), settings);
  };

  const embeddingModel = (modelId: string, settings: WebslmEmbeddingSettings = {}): WebslmEmbeddingModel => {
    const id = checkModelId(modelId);
    const loadOptions = { ...options.loadOptions, ...pickLoadOptions(settings, EMBEDDING_SETTING_KEYS) };
    return new WebslmEmbeddingModel(id, slotFor(id, loadOptions), settings);
  };

  const provider = (modelId: string, settings?: WebslmModelSettings) => languageModel(modelId, settings);
  return Object.assign(provider, {
    specificationVersion: "v4" as const,
    languageModel,
    embeddingModel,
    imageModel: () => unsupportedModel("image"),
    unloadAll: async () => {
      const all = [...slots.values()];
      await Promise.all(all.map((slot) => slot.unload()));
    },
  });
}

/**
 * The default provider: models load with the default options (device
 * `"auto"`, quant `"q8"`, a worker, the offline cache) and are shared by
 * every `webslm(id)` with the same id and options.
 *
 * ```ts
 * import { webslm } from "webslm/ai-sdk";
 * import { streamText } from "ai";
 *
 * const model = webslm("Qwen/Qwen3-0.6B", {
 *   onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes),
 * });
 * const result = streamText({ model, prompt: "Is 97 prime?" });
 * for await (const part of result.fullStream) {
 *   if (part.type === "reasoning-delta") process.stdout.write(part.text);
 *   if (part.type === "text-delta") process.stdout.write(part.text);
 * }
 * ```
 */
export const webslm: WebslmProvider = createWebslm();
