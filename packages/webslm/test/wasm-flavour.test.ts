import { describe, expect, it } from "vitest";

import {
  MAX_DEFAULT_THREADS,
  RELAXED_SIMD_PROBE,
  defaultThreadCount,
  selectWasmFlavour,
  supportsRelaxedSimd,
  supportsWasmThreads,
  type FlavourEnvironment,
} from "../src/wasm-flavour.js";

const relaxed = { validate: () => true };
const noRelaxed = { validate: () => false };

describe("wasm flavour selection", () => {
  it("probes relaxed SIMD with a module the engine validates", () => {
    // Node 20+ ships relaxed SIMD.
    expect(supportsRelaxedSimd(WebAssembly)).toBe(true);
    expect(WebAssembly.validate(RELAXED_SIMD_PROBE)).toBe(true);
    // The probe really depends on the relaxed opcode.
    const broken = RELAXED_SIMD_PROBE.slice();
    broken[broken.length - 3] = 0xff;
    expect(WebAssembly.validate(broken)).toBe(false);
    expect(supportsRelaxedSimd(undefined)).toBe(false);
    expect(
      supportsRelaxedSimd({
        validate: () => {
          throw new Error("no");
        },
      }),
    ).toBe(false);
  });

  it("picks threads only with shared memory", () => {
    const browser = (env: Partial<FlavourEnvironment>): FlavourEnvironment => ({
      WebAssembly: relaxed,
      SharedArrayBuffer,
      crossOriginIsolated: false,
      ...env,
    });
    expect(selectWasmFlavour(browser({ crossOriginIsolated: true }))).toBe("threads");
    expect(selectWasmFlavour(browser({}))).toBe("relaxed");
    expect(selectWasmFlavour(browser({ crossOriginIsolated: true, SharedArrayBuffer: undefined }))).toBe(
      "relaxed",
    );
    expect(selectWasmFlavour(browser({ WebAssembly: noRelaxed, crossOriginIsolated: true }))).toBe("simd");
    // Node: no isolation needed.
    expect(supportsWasmThreads({ SharedArrayBuffer, process: { versions: { node: "24.0.0" } } })).toBe(true);
    expect(selectWasmFlavour()).toBe("threads");
  });

  it("caps the default pool size", async () => {
    const threads = await defaultThreadCount();
    expect(threads).toBeGreaterThanOrEqual(1);
    expect(threads).toBeLessThanOrEqual(MAX_DEFAULT_THREADS);
  });
});
