/**
 * webslm: small language and vision-language models in the browser, straight
 * from their original Hugging Face checkpoints, on WebGPU or the CPU.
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
  type WebGpuAdapterSummary,
} from "./capabilities.js";
export {
  loadModel,
  MODEL_FAMILIES,
  type ChatMessage,
  type Device,
  type GenerateOptions,
  type LoadModelOptions,
  type LoadProgress,
  type Model,
  type ModelFamily,
} from "./models.js";
export type { Dtype, SafetensorsHeader, TensorInfo } from "./safetensors.js";
export { loadWasm, type WasmSource } from "./wasm.js";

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
