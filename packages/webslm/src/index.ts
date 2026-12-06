/**
 * webslm: small language models in the browser and in Node, straight from
 * their original Hugging Face checkpoints.
 *
 * ```ts
 * import { ask } from "webslm";
 *
 * console.log(await ask("Write a haiku about the sea"));
 * ```
 *
 * The simple API is {@link load}, {@link ask}, {@link stream} and
 * {@link LLM.chat}; {@link loadModel}, {@link Model} and {@link Session} are
 * the advanced layer it is built on. Text-to-image models have
 * {@link generateImage} and {@link loadImageModel}.
 *
 * @packageDocumentation
 */

import type { SafetensorsHeader } from "./safetensors.js";
import { loadWasm } from "./wasm.js";

export {
  ask,
  DEFAULT_MAX_TOKENS,
  DEFAULT_MODEL,
  DEFAULT_TEMPERATURE,
  load,
  splitReasoning,
  stream,
  unloadAll,
  type Answer,
  type AskOptions,
  type Chat,
  type ChatOptions,
  type ChatTurnOptions,
  type LLM,
  type PromptOptions,
  type SharedAskOptions,
  type SharedStreamOptions,
  type TextStream,
} from "./simple.js";
export {
  DEFAULT_IMAGE_MODEL,
  encodePng,
  GeneratedImage,
  generateImage,
  ImageModel,
  loadImageModel,
  unloadImageModels,
  type GenerateImageOptions,
  type ImageGenerationOptions,
  type ImageModelInfo,
  type ImagePhase,
  type ImageProgress,
  type ImageQuant,
  type ImageTextQuant,
  type LoadImageModelOptions,
} from "./image.js";
export {
  detectCapabilities,
  getWebGpuAdapterSummary,
  type Capabilities,
  type CapabilityEnvironment,
  type GpuAdapterLike,
  type GpuLike,
  type WebGpuAdapterSummary,
} from "./capabilities.js";
export {
  createEngine,
  EngineHandle,
  loadModel,
  Model,
  MODEL_FAMILIES,
  Session,
  type ModelFamily,
} from "./models.js";
export type {
  Activations,
  AdapterMode,
  AdapterSource,
  AudioInput,
  ApplyAdapterOptions,
  Backend,
  ChatInputMessage,
  ChatMessage,
  ChatStream,
  ContentPart,
  GeneratedToken,
  CpuInfo,
  CompletionOptions,
  Device,
  DecisionInfo,
  DecisionOptions,
  DecisionQuestion,
  DecisionRequest,
  DecisionResult,
  EmbedOptions,
  Embeddings,
  EmbeddingInfo,
  FetchFile,
  FileData,
  FinishReason,
  GenerateOptions,
  GenerationConfig,
  GenerationResult,
  ImageInput,
  MediaOptions,
  MediaPart,
  MultimodalMessage,
  RawImage,
  VideoFrames,
  VideoInput,
  WeightCacheInfo,
  LoadedFile,
  LoadModelOptions,
  LoadProgress,
  PrefixCacheOptions,
  LoraInfo,
  ModelInfo,
  ModelMemory,
  ModelSource,
  Pooling,
  Quant,
  ScoreOptions,
  ScoreOutput,
  SpeculativeMode,
  SpeechInfo,
  StepOptions,
  TranscribeOptions,
  Transcription,
  TranscriptionSegment,
} from "./types.js";
export { decodeAudio, SPEECH_SAMPLE_RATE } from "./audio.js";
export type {
  TrainExample,
  TrainGroup,
  TrainLoss,
  TrainOptimizer,
  TrainOptions,
  TrainParams,
  TrainResult,
  TrainStep,
  TrainTeacher,
} from "./train.js";
export { WebslmError, type WebslmErrorCode } from "./errors.js";
export {
  CURATED_MODELS,
  curatedModel,
  RECOMMENDED_SAMPLING,
  recommendedSampling,
  type CheckpointTraits,
  type CuratedModel,
  type SamplingDefaults,
  type SamplingSet,
} from "./curated.js";
export {
  checkModel,
  DEFAULT_HUB_URL,
  EMBEDDING_REASON,
  ENCODER_MODEL_TYPES,
  isEmbeddingModel,
  SPEECH_MODEL_TYPES,
  formatParams,
  searchModels,
  SUPPORTED_MODEL_TYPES,
  type CheckModelOptions,
  type HubModel,
  type HubOptions,
  type ModelCheck,
  type SearchModelsOptions,
} from "./hub.js";
export {
  cacheUsage,
  clearPrefixCache,
  deleteCachedModel,
  listCachedModels,
  prefixCacheUsage,
  type CacheOptions,
  type CachedModel,
  type CachedRevision,
  type CacheUsage,
  type PrefixCacheUsage,
} from "./cache-management.js";
export type { Dtype, SafetensorsHeader, TensorInfo } from "./safetensors.js";
export {
  selectWasmFlavour,
  supportsRelaxedSimd,
  supportsWasmThreads,
  type FlavourEnvironment,
  type WasmFlavour,
} from "./wasm-flavour.js";
export { loadWasm, type WasmExports, type WasmSource } from "./wasm.js";
export {
  classifyFit,
  fitModel,
  fitParams,
  getBrowserResources,
  AUTO_QUANTS,
  WASM_MEMORY_LIMIT,
  type BrowserResources,
  type DeviceFit,
  type DeviceLimits,
  type FitChoice,
  type FitLevel,
  type FitModelOptions,
  type ModelFit,
} from "./fit.js";
export {
  estimateModelMemory,
  kvCacheBytes,
  type EstimateFormat,
  type EstimateOptions,
  type KvCacheType,
  type KvLayers,
  type MemoryEstimate,
} from "./memory.js";

/** Version of the Rust engine, read from the WebAssembly module. */
export async function version(): Promise<string> {
  const wasm = await loadWasm();
  return wasm.version();
}

/**
 * Parses the header of a safetensors file with the Rust engine.
 *
 * @param bytes At least the 8-byte length prefix and the whole JSON header.
 * @throws Error if the header is malformed.
 */
export async function parseSafetensorsHeader(bytes: Uint8Array): Promise<SafetensorsHeader> {
  const wasm = await loadWasm();
  return wasm.parseSafetensorsHeader(bytes) as SafetensorsHeader;
}
