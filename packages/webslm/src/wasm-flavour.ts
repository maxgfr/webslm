/**
 * The WebAssembly builds of the engine, and the choice between them.
 *
 * `cargo xtask build-wasm` produces three flavours in `wasm/<flavour>/`:
 *
 * - `simd`: SIMD128, single-threaded. Runs everywhere WebAssembly SIMD does.
 * - `relaxed`: SIMD128 and relaxed SIMD (`relaxed_dot`, `relaxed_madd`),
 *   single-threaded; faster quantized kernels.
 * - `threads`: relaxed SIMD with shared memory and a pool of Web Workers
 *   (wasm-bindgen-rayon). Needs `SharedArrayBuffer`, so a cross-origin
 *   isolated page in browsers; always available in Node.
 */

import { importNode, isNode } from "./runtime.js";

export type WasmFlavour = "simd" | "relaxed" | "threads";

/** The globals {@link selectWasmFlavour} reads; `globalThis` by default. */
export interface FlavourEnvironment {
  readonly WebAssembly?: { validate(bytes: BufferSource): boolean } | undefined;
  readonly crossOriginIsolated?: boolean | undefined;
  readonly SharedArrayBuffer?: unknown;
  readonly process?: { readonly versions?: { readonly node?: string } } | undefined;
}

const V128_ZERO = [0xfd, 0x0c, ...new Array<number>(16).fill(0)];
const PROBE_BODY = [0x00, ...V128_ZERO, ...V128_ZERO, ...V128_ZERO, 0xfd, 0x85, 0x02, 0x0b];

/**
 * Smallest module using relaxed SIMD: `(func (result v128) (f32x4.relaxed_madd
 * (v128.const 0) (v128.const 0) (v128.const 0)))`. It only validates where
 * relaxed SIMD is supported.
 */
export const RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  // Type section: one function type, () -> v128.
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  // Function section: one function of type 0.
  0x03, 0x02, 0x01, 0x00,
  // Code section.
  0x0a, PROBE_BODY.length + 2, 0x01, PROBE_BODY.length, ...PROBE_BODY,
]);

/** Whether this engine supports relaxed SIMD. */
export function supportsRelaxedSimd(wasm: FlavourEnvironment["WebAssembly"]): boolean {
  if (wasm === undefined) return false;
  try {
    return wasm.validate(RELAXED_SIMD_PROBE);
  } catch {
    return false;
  }
}

/** Whether a pool of workers can share the module's memory. */
export function supportsWasmThreads(env: FlavourEnvironment): boolean {
  if (typeof env.SharedArrayBuffer !== "function") return false;
  return typeof env.process?.versions?.node === "string" || env.crossOriginIsolated === true;
}

/**
 * The fastest flavour this environment runs: `threads` when relaxed SIMD and
 * shared memory are available, else `relaxed`, else `simd`.
 */
export function selectWasmFlavour(
  env: FlavourEnvironment = globalThis as FlavourEnvironment,
): WasmFlavour {
  if (!supportsRelaxedSimd(env.WebAssembly)) return "simd";
  return supportsWasmThreads(env) ? "threads" : "relaxed";
}

/** The bindings of a flavour (the `threads` one adds `startThreadPool`). */
export type FlavourBindings = typeof import("../wasm/simd/webslm_wasm.js") & {
  readonly startThreadPool?: (threads: number) => Promise<void>;
};

/** Imports the bindings of `flavour`. Literal paths let bundlers emit each flavour. */
export async function importFlavour(flavour: WasmFlavour): Promise<FlavourBindings> {
  switch (flavour) {
    case "simd":
      return import("../wasm/simd/webslm_wasm.js");
    case "relaxed":
      return (await import("../wasm/relaxed/webslm_wasm.js")) as unknown as FlavourBindings;
    case "threads":
      return (await import("../wasm/threads/webslm_wasm.js")) as unknown as FlavourBindings;
  }
}

/** Reads the `.wasm` file of `flavour` from disk (Node, where fetch cannot read files). */
export async function readFlavourModule(flavour: WasmFlavour): Promise<Uint8Array<ArrayBuffer>> {
  const fs = await importNode<{ readFile(path: URL): Promise<Uint8Array<ArrayBuffer>> }>("fs/promises");
  // Concatenation, not a template: bundlers must not treat this Node-only
  // path as an asset pattern.
  return fs.readFile(new URL("../wasm/" + flavour + "/webslm_wasm_bg.wasm", import.meta.url));
}

/** Upper bound of the default pool size: past it, memory bandwidth limits decode anyway. */
export const MAX_DEFAULT_THREADS = 8;

/**
 * Default size of the worker pool: the number of logical cores
 * (`navigator.hardwareConcurrency`, or `os.availableParallelism()` in Node),
 * capped at {@link MAX_DEFAULT_THREADS}.
 */
export async function defaultThreadCount(): Promise<number> {
  let cores: number | undefined;
  if (isNode()) {
    const os = await importNode<{ availableParallelism?(): number; cpus(): unknown[] }>("os");
    cores = os.availableParallelism?.() ?? os.cpus().length;
  } else {
    cores = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator
      ?.hardwareConcurrency;
  }
  return Math.max(1, Math.min(cores ?? 1, MAX_DEFAULT_THREADS));
}
