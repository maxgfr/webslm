/**
 * webslm: small language models in the browser and in Node, straight from
 * their original Hugging Face checkpoints.
 *
 * @packageDocumentation
 */

import type { SafetensorsHeader } from "./safetensors.js";
import { loadWasm } from "./wasm.js";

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
  loadModel,
  Model,
  MODEL_FAMILIES,
  Session,
  type ModelFamily,
} from "./models.js";
export type {
  ChatMessage,
  ChatStream,
  CompletionOptions,
  Device,
  FetchFile,
  FileData,
  FinishReason,
  GenerateOptions,
  GenerationResult,
  LoadedFile,
  LoadModelOptions,
  LoadProgress,
  ModelInfo,
  ModelSource,
  Quant,
  ScoreOptions,
  ScoreOutput,
  StepOptions,
} from "./types.js";
export { WebslmError, type WebslmErrorCode } from "./errors.js";
export {
  checkModel,
  DEFAULT_HUB_URL,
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
  deleteCachedModel,
  listCachedModels,
  type CacheOptions,
  type CachedModel,
  type CachedRevision,
  type CacheUsage,
} from "./cache-management.js";
export type { Dtype, SafetensorsHeader, TensorInfo } from "./safetensors.js";
export { loadWasm, type WasmExports, type WasmSource } from "./wasm.js";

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
