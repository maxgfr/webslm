/**
 * The choice between the native engine and WebAssembly in Node, without the
 * addon: platform packages, `backend` and `WEBSLM_BACKEND`, the reasons
 * `auto` gives, and the description of a native model.
 */

import { afterEach, describe, expect, it } from "vitest";

import { chooseNative, nativeModelInfo } from "../src/engine.js";
import { resolveBackend } from "../src/models.js";
import {
  NATIVE_PLATFORMS,
  loadNativeAddon,
  nativeAutoAllowed,
  nativePackage,
  resetNativeAddon,
  type NativeModelInfo,
} from "../src/native.js";

const hub = { kind: "hub", repo: "HuggingFaceTB/SmolLM2-135M-Instruct" } as const;

describe("platform packages", () => {
  it("names one package per published platform", () => {
    expect(nativePackage({ platform: "darwin", arch: "arm64" })).toBe("@webslm/native-darwin-arm64");
    expect(nativePackage({ platform: "darwin", arch: "x64" })).toBe("@webslm/native-darwin-x64");
    expect(nativePackage({ platform: "linux", arch: "x64", musl: false })).toBe("@webslm/native-linux-x64-gnu");
    expect(nativePackage({ platform: "linux", arch: "arm64" })).toBe("@webslm/native-linux-arm64-gnu");
    expect(nativePackage({ platform: "linux", arch: "x64", musl: true })).toBe("@webslm/native-linux-x64-musl");
    expect(nativePackage({ platform: "linux", arch: "arm64", musl: true })).toBe(
      "@webslm/native-linux-arm64-musl",
    );
    expect(nativePackage({ platform: "win32", arch: "x64" })).toBe("@webslm/native-win32-x64-msvc");
    expect(NATIVE_PLATFORMS).toHaveLength(7);
  });

  it("has none for other platforms", () => {
    expect(nativePackage({ platform: "win32", arch: "arm64" })).toBeUndefined();
    expect(nativePackage({ platform: "linux", arch: "riscv64" })).toBeUndefined();
    expect(nativePackage({ platform: "freebsd", arch: "x64" })).toBeUndefined();
  });

  it("leaves Deno on WebAssembly unless asked", () => {
    expect(nativeAutoAllowed({ versions: { node: "24.0.0" } })).toBe(true);
    expect(nativeAutoAllowed({ versions: { node: "22.0.0", bun: "1.3.0" } })).toBe(true);
    expect(nativeAutoAllowed({ versions: { node: "22.0.0", deno: "2.5.0" } })).toBe(false);
  });
});

describe("backend option", () => {
  it("defaults to auto, or to WEBSLM_BACKEND", () => {
    expect(resolveBackend(undefined, {})).toBe("auto");
    expect(resolveBackend(undefined, { WEBSLM_BACKEND: "wasm" })).toBe("wasm");
    expect(resolveBackend(undefined, { WEBSLM_BACKEND: " native " })).toBe("native");
    expect(resolveBackend("auto", { WEBSLM_BACKEND: "wasm" })).toBe("auto");
    expect(resolveBackend("native", {})).toBe("native");
  });

  it("rejects unknown values", () => {
    expect(() => resolveBackend("gpu" as never, {})).toThrow(/backend must be one of/);
    expect(() => resolveBackend(undefined, { WEBSLM_BACKEND: "fast" })).toThrow(/WEBSLM_BACKEND/);
  });
});

describe("engine choice", () => {
  const saved = process.env["WEBSLM_NATIVE_PATH"];

  afterEach(() => {
    if (saved === undefined) delete process.env["WEBSLM_NATIVE_PATH"];
    else process.env["WEBSLM_NATIVE_PATH"] = saved;
    resetNativeAddon();
  });

  it("keeps WebAssembly when asked", async () => {
    expect(await chooseNative("wasm", hub)).toEqual({});
    // A WebAssembly build asked for by name.
    expect(await chooseNative("auto", hub, "relaxed")).toEqual({});
  });

  it("runs sources other than the hub on WebAssembly", async () => {
    const files = { kind: "files", files: {} } as const;
    expect((await chooseNative("auto", files)).note).toMatch(/hub models/);
    await expect(chooseNative("native", { kind: "fetch" })).rejects.toMatchObject({
      code: "UNSUPPORTED_DEVICE",
    });
  });

  it("falls back to WebAssembly when the addon does not load, or fails when it is required", async () => {
    process.env["WEBSLM_NATIVE_PATH"] = "/nonexistent/webslm.node";
    resetNativeAddon();
    const choice = await chooseNative("auto", hub);
    expect(choice.addon).toBeUndefined();
    expect(choice.note).toMatch(/^auto: WebAssembly \(\/nonexistent\/webslm\.node is not installed or does not load/);
    await expect(chooseNative("native", hub)).rejects.toMatchObject({ code: "UNSUPPORTED_DEVICE" });
    const loaded = await loadNativeAddon();
    expect(loaded.addon).toBeUndefined();
  });
});

describe("native model description", () => {
  const raw = (fields: Record<string, unknown>): NativeModelInfo =>
    ({
      modelType: "llama",
      architecture: "llama",
      backend: "cpu",
      kernels: "neon-i8mm",
      deterministic: false,
      activations: "quantized",
      threads: 10,
      weightFormat: "q8_0",
      hiddenSize: 576,
      numLayers: 30,
      vocabSize: 49152,
      contextLength: 4096,
      tiesEmbeddings: true,
      hasRecurrentState: false,
      hasChatTemplate: true,
      stopTokens: [2],
      tokenizer: { vocabSize: 49152, stopTokenStrings: ["<|im_end|>"] },
      generationConfig: {},
      files: [{ file: "model.safetensors", sha256: null, bytesRead: 10, reads: 1 }],
      weightCache: { status: "written", weights: 3, bytes: 99, misses: 0 },
      device: "cpu",
      ...fields,
    }) as unknown as NativeModelInfo;
  const opened = {
    repo: "org/model",
    revision: "abc",
    hashes: new Map([["model.safetensors", "ff"]]),
    sizes: new Map([["model.safetensors", 10]]),
    fromCache: false,
  };

  it("describes the CPU", () => {
    const info = nativeModelInfo(raw({}), opened, undefined, 12);
    expect(info).toMatchObject({
      runtime: "native",
      device: "cpu",
      backend: "CPU (native, neon-i8mm, 10 threads)",
      cpu: { flavour: "native", kernels: "neon-i8mm", threads: 10, deterministic: false },
      quant: "q8_0",
      repo: "org/model",
      revision: "abc",
      weightCache: { status: "written", bytes: 99 },
      loadTimeMs: 12,
      files: [{ file: "model.safetensors", sha256: "ff", bytesRead: 10, sizeBytes: 10 }],
    });
  });

  it("describes the GPU and the converted-weight cache", () => {
    const info = nativeModelInfo(
      raw({
        device: "gpu",
        kernels: "gpu",
        threads: 1,
        activations: "f32",
        adapter: "Apple M5 (Metal)",
        deviceNote: "auto: q8_0 on the gpu",
        weightCache: { status: "hit", weights: 3, bytes: 50, misses: 0 },
      }),
      opened,
      undefined,
      1,
    );
    expect(info.device).toBe("gpu");
    expect(info.backend).toBe("GPU (native, Apple M5 (Metal))");
    expect(info.cpu).toBeUndefined();
    expect(info.deviceNote).toBe("auto: q8_0 on the gpu");
    expect(info.weightCache).toEqual({ status: "hit", bytes: 50 });
    const failed = nativeModelInfo(raw({ weightCache: { status: "failed", bytes: 3 } }), opened, undefined, 1);
    expect(failed.weightCache).toEqual({ status: "failed", bytes: 0 });
    const unused = nativeModelInfo(raw({ weightCache: { status: "unused", bytes: 0 } }), opened, undefined, 1);
    expect(unused.weightCache).toEqual({ status: "off", bytes: 0 });
  });
});
