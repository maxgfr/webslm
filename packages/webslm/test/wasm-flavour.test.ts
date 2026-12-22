import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { flavourState, packProblems, writePlaceholders } from "../scripts/wasm-flavours.mjs";
import { WebslmError } from "../src/errors.js";
import {
  MAX_DEFAULT_THREADS,
  RELAXED_SIMD_PROBE,
  defaultThreadCount,
  importFlavour,
  missingFlavourError,
  resolveFlavour,
  selectWasmFlavour,
  supportsRelaxedSimd,
  supportsWasmThreads,
  type FlavourBindings,
  type FlavourEnvironment,
  type WasmFlavour,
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

describe("missing flavours", () => {
  const fake = { default: async () => ({}) } as unknown as FlavourBindings;
  /** A loader where `missing` flavours are not installed and `broken` ones fail. */
  const loader =
    (missing: readonly WasmFlavour[], broken: readonly WasmFlavour[] = []) =>
    async (flavour: WasmFlavour): Promise<FlavourBindings> => {
      if (missing.includes(flavour)) throw missingFlavourError(flavour);
      if (broken.includes(flavour)) throw new TypeError("Failed to fetch dynamically imported module");
      return fake;
    };

  it("fails with UNSUPPORTED_DEVICE when the requested build is missing", async () => {
    const error = await resolveFlavour("threads", true, loader(["threads"])).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(WebslmError);
    expect((error as WebslmError).code).toBe("UNSUPPORTED_DEVICE");
    expect((error as WebslmError).message).toContain('"threads" WebAssembly build is not installed');
    expect((error as WebslmError).message).toContain("cargo xtask build-wasm --release --flavours threads");
    await expect(resolveFlavour("relaxed", true, loader(["threads"]))).resolves.toEqual({
      flavour: "relaxed",
      bindings: fake,
    });
  });

  it("skips missing builds in the automatic choice and says so", async () => {
    await expect(resolveFlavour("threads", false, loader([]))).resolves.toEqual({
      flavour: "threads",
      bindings: fake,
    });
    const relaxed = await resolveFlavour("threads", false, loader(["threads"]));
    expect(relaxed.flavour).toBe("relaxed");
    expect(relaxed.note).toBe(
      'the "threads" build is not installed (webslm built from source without it); running the "relaxed" build',
    );
    const simd = await resolveFlavour("threads", false, loader(["threads", "relaxed"]));
    expect(simd.flavour).toBe("simd");
    expect(simd.note).toContain('the "threads" build is not installed');
    expect(simd.note).toContain('the "relaxed" build is not installed');
    const broken = await resolveFlavour("relaxed", false, loader([], ["relaxed"]));
    expect(broken.flavour).toBe("simd");
    expect(broken.note).toContain('the "relaxed" build failed to load (Failed to fetch');
    await expect(resolveFlavour("relaxed", false, loader(["relaxed", "simd"]))).rejects.toMatchObject({
      code: "UNSUPPORTED_DEVICE",
    });
  });
});

describe("builds that do not start", () => {
  beforeEach(() => {
    vi.resetModules();
    // A cross-origin isolated browser page: the choice is `threads`.
    vi.stubGlobal("process", Object.create(process, { versions: { value: {} } }));
    vi.stubGlobal("crossOriginIsolated", true);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });
  /** Builds where the `broken` ones fail as they are instantiated. */
  const builds = (broken: readonly WasmFlavour[]) => ({
    load: async (flavour: WasmFlavour) =>
      ({
        flavour,
        default: async () => {
          if (broken.includes(flavour)) throw new RangeError("WebAssembly.Memory(): could not allocate memory");
        },
        startThreadPool: async () => {},
      }) as unknown as FlavourBindings,
    read: async () => new Uint8Array(),
  });

  it("falls back when the shared memory of the threads build is refused", async () => {
    const { initEngineWasm } = await import("../src/engine.js");
    const engine = await initEngineWasm({ threads: 4 }, builds(["threads"]));
    expect(engine).toMatchObject({ flavour: "relaxed", threads: 1, bindings: { flavour: "relaxed" } });
    expect(engine.note).toBe(
      'the "threads" build failed to load (WebAssembly.Memory(): could not allocate memory); running the "relaxed" build',
    );
  });

  it("starts the pool of the threads build when it works", async () => {
    const { initEngineWasm } = await import("../src/engine.js");
    const engine = await initEngineWasm({ threads: 4 }, builds([]));
    expect(engine).toMatchObject({ flavour: "threads", threads: 4 });
    expect(engine.note).toBeUndefined();
  });

  it("reports the failure of a build that was asked for, then can try again", async () => {
    const { initEngineWasm } = await import("../src/engine.js");
    await expect(initEngineWasm({ flavour: "threads" }, builds(["threads"]))).rejects.toThrow("could not allocate");
    await expect(initEngineWasm({}, builds([]))).resolves.toMatchObject({ flavour: "threads" });
  });
});

describe("placeholder builds (scripts/wasm-flavours.mjs)", () => {
  let dir: URL;
  beforeEach(() => {
    dir = pathToFileURL(mkdtempSync(join(tmpdir(), "webslm-flavours-")) + "/");
  });
  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });
  const writeBuild = (flavour: string) => {
    mkdirSync(new URL(`${flavour}/`, dir), { recursive: true });
    for (const file of ["webslm_wasm.js", "webslm_wasm.d.ts", "webslm_wasm_bg.wasm", "webslm_wasm_bg.wasm.d.ts"]) {
      writeFileSync(new URL(`${flavour}/${file}`, dir), "// generated\n");
    }
  };

  it("needs the simd build", () => {
    expect(() => writePlaceholders(dir)).toThrow(/"simd" WebAssembly build is missing/);
  });

  it("stands in for the builds that are missing, and keeps the package from being packed", async () => {
    writeBuild("simd");
    writeBuild("relaxed");
    expect(writePlaceholders(dir)).toEqual({
      simd: "built",
      relaxed: "built",
      threads: "placeholder written",
    });
    expect(flavourState(dir, "threads")).toBe("placeholder");
    // Idempotent, and real builds are never replaced.
    expect(writePlaceholders(dir)).toEqual({ simd: "built", relaxed: "built", threads: "placeholder" });
    expect(readFileSync(new URL("relaxed/webslm_wasm.js", dir), "utf8")).toBe("// generated\n");

    const placeholder = (await import(/* @vite-ignore */ new URL("threads/webslm_wasm.js", dir).href)) as {
      missingFlavour: string;
      default: () => Promise<never>;
    };
    expect(placeholder.missingFlavour).toBe("threads");
    await expect(placeholder.default()).rejects.toThrow(/not installed/);

    expect(packProblems(dir)).toEqual(["wasm/threads/ is a placeholder"]);
    writeBuild("threads");
    expect(packProblems(dir)).toEqual([]);
    rmSync(new URL("simd/webslm_wasm_bg.wasm", dir));
    expect(packProblems(dir)).toEqual(["wasm/simd/webslm_wasm_bg.wasm is missing"]);
  });

  // This package's own wasm/ directory: a flavour left out of
  // `cargo xtask build-wasm --flavours` is a placeholder after `pnpm build`.
  const wasmDir = new URL("../wasm/", import.meta.url);
  for (const flavour of ["relaxed", "threads"] as const) {
    it.skipIf(flavourState(wasmDir, flavour) !== "placeholder")(
      `reports UNSUPPORTED_DEVICE for the ${flavour} placeholder`,
      async () => {
        await expect(importFlavour(flavour)).rejects.toMatchObject({ code: "UNSUPPORTED_DEVICE" });
      },
    );
  }
});
