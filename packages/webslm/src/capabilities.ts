/**
 * Runtime feature detection, used to pick the fastest available backend.
 */

/** What the current JavaScript environment can do. */
export interface Capabilities {
  /** `navigator.gpu` is exposed. An adapter may still be unavailable. */
  readonly webgpu: boolean;
  /** The page is cross-origin isolated (COOP + COEP), enabling `SharedArrayBuffer`. */
  readonly crossOriginIsolated: boolean;
  /** WebAssembly SIMD128 is supported. Required by the CPU backend. */
  readonly simd: boolean;
  /** Multithreaded WebAssembly is possible (isolation + `SharedArrayBuffer`). */
  readonly threads: boolean;
}

/**
 * The globals read by {@link detectCapabilities}. Defaults to `globalThis`;
 * tests pass a stub instead.
 */
export interface CapabilityEnvironment {
  readonly navigator?: { readonly gpu?: unknown } | undefined;
  readonly crossOriginIsolated?: boolean | undefined;
  readonly WebAssembly?: { validate(bytes: BufferSource): boolean } | undefined;
  readonly SharedArrayBuffer?: unknown;
}

/**
 * Smallest module using a SIMD128 instruction (`i8x16.splat` +
 * `i8x16.popcnt`); it only validates when SIMD is supported.
 */
const SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0xfd, 0x62, 0x0b,
]);

/** Reports which acceleration features are available, synchronously. */
export function detectCapabilities(
  env: CapabilityEnvironment = globalThis as CapabilityEnvironment,
): Capabilities {
  const webgpu = env.navigator?.gpu != null;
  const crossOriginIsolated = env.crossOriginIsolated === true;
  const simd = supportsSimd(env.WebAssembly);
  const threads = crossOriginIsolated && typeof env.SharedArrayBuffer === "function";
  return { webgpu, crossOriginIsolated, simd, threads };
}

function supportsSimd(wasm: CapabilityEnvironment["WebAssembly"]): boolean {
  if (wasm === undefined) return false;
  try {
    return wasm.validate(SIMD_PROBE);
  } catch {
    return false;
  }
}

/** The adapter returned by {@link GpuLike.requestAdapter}. */
export interface GpuAdapterLike {
  readonly info: {
    readonly vendor: string;
    readonly architecture: string;
    readonly device: string;
    readonly description: string;
  };
  readonly features: { has(feature: string): boolean };
  readonly limits: { readonly maxStorageBufferBindingSize: number };
}

/** The subset of `GPU` (`navigator.gpu`) used here, so consumers need no WebGPU typings. */
export interface GpuLike {
  requestAdapter(options?: {
    powerPreference?: "low-power" | "high-performance";
  }): Promise<GpuAdapterLike | null>;
}

/** Description of the WebGPU adapter the browser would hand out. */
export interface WebGpuAdapterSummary {
  readonly vendor: string;
  readonly architecture: string;
  readonly device: string;
  readonly description: string;
  /** Whether `shader-f16` is available, which halves weight bandwidth. */
  readonly shaderF16: boolean;
  /** Largest storage buffer binding, which bounds the size of a weight matrix. */
  readonly maxStorageBufferBindingSize: number;
}

/**
 * Requests a high-performance WebGPU adapter and summarizes it.
 * Resolves to `null` when WebGPU is missing or no adapter is available.
 */
export async function getWebGpuAdapterSummary(
  gpu: GpuLike | undefined = (globalThis as { navigator?: { gpu?: GpuLike } }).navigator?.gpu,
): Promise<WebGpuAdapterSummary | null> {
  if (gpu === undefined) return null;
  let adapter: GpuAdapterLike | null;
  try {
    adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  } catch {
    return null;
  }
  if (adapter === null) return null;
  const { vendor, architecture, device, description } = adapter.info;
  return {
    vendor,
    architecture,
    device,
    description,
    shaderF16: adapter.features.has("shader-f16"),
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
  };
}
