/**
 * The choice between the native engine and WebAssembly in Node, without the
 * real addon: platforms, the download of the release asset and its checks
 * against the manifest (a local server stands in for GitHub), `backend` and
 * `WEBSLM_BACKEND`, the reasons `auto` gives, and the description of a native
 * model.
 */

import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import { chooseNative, nativeModelInfo } from "../src/engine.js";
import { resolveBackend } from "../src/models.js";
import {
  NATIVE_PLATFORMS,
  NativeUnavailable,
  fetchNativeAddon,
  loadNativeAddon,
  nativeAutoAllowed,
  nativePlatform,
  resetNativeAddon,
  type NativeManifest,
  type NativeModelInfo,
} from "../src/native.js";

const hub = { kind: "hub", repo: "HuggingFaceTB/SmolLM2-135M-Instruct" } as const;
const sha256 = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

describe("platforms", () => {
  it("names one asset per released platform", () => {
    expect(nativePlatform({ platform: "darwin", arch: "arm64" })).toBe("darwin-arm64");
    expect(nativePlatform({ platform: "darwin", arch: "x64" })).toBe("darwin-x64");
    expect(nativePlatform({ platform: "linux", arch: "x64", musl: false })).toBe("linux-x64-gnu");
    expect(nativePlatform({ platform: "linux", arch: "arm64" })).toBe("linux-arm64-gnu");
    expect(nativePlatform({ platform: "linux", arch: "x64", musl: true })).toBe("linux-x64-musl");
    expect(nativePlatform({ platform: "linux", arch: "arm64", musl: true })).toBe("linux-arm64-musl");
    expect(nativePlatform({ platform: "win32", arch: "x64" })).toBe("win32-x64-msvc");
    expect(NATIVE_PLATFORMS).toHaveLength(7);
  });

  it("has none for other platforms", () => {
    expect(nativePlatform({ platform: "win32", arch: "arm64" })).toBeUndefined();
    expect(nativePlatform({ platform: "linux", arch: "riscv64" })).toBeUndefined();
    expect(nativePlatform({ platform: "freebsd", arch: "x64" })).toBeUndefined();
  });

  it("leaves Deno on WebAssembly unless asked", () => {
    expect(nativeAutoAllowed({ versions: { node: "24.0.0" } })).toBe(true);
    expect(nativeAutoAllowed({ versions: { node: "22.0.0", bun: "1.3.0" } })).toBe(true);
    expect(nativeAutoAllowed({ versions: { node: "22.0.0", deno: "2.5.0" } })).toBe(false);
  });
});

describe("the release asset", () => {
  const VERSION = "9.9.9";
  const ADDON = new TextEncoder().encode("a stand-in for the addon");
  const ASSET = gzipSync(ADDON);
  const FILE = `webslm-node-${VERSION}-linux-x64-gnu.node.gz`;
  const manifest: NativeManifest = {
    version: VERSION,
    assets: { "linux-x64-gnu": { file: FILE, size: ASSET.length, sha256: sha256(ASSET), nodeSha256: sha256(ADDON) } },
  };
  /** What the stand-in serves at `/v<version>/<file>`, and how often it was asked. */
  const served = new Map<string, Uint8Array>();
  let requests = 0;
  let server: Server;
  let baseUrl: string;
  let cacheDir: string;

  beforeAll(async () => {
    server = createServer((request, response) => {
      requests += 1;
      const body = served.get(request.url ?? "");
      if (request.url === "/slow") return; // never answers
      if (body === undefined) response.writeHead(404).end();
      else response.writeHead(200, { "content-length": body.length }).end(body);
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });

  afterAll(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  });

  afterEach(() => {
    served.clear();
    requests = 0;
    if (cacheDir !== undefined) rmSync(cacheDir, { recursive: true, force: true });
  });

  const options = () => {
    cacheDir = mkdtempSync(join(tmpdir(), "webslm-native-cache-"));
    return { platform: "linux-x64-gnu" as const, version: VERSION, manifest, cacheDir, baseUrl };
  };

  it("downloads it into the cache once, checked, and reads it from there afterwards", async () => {
    served.set(`/v${VERSION}/${FILE}`, ASSET);
    const opts = options();
    const path = await fetchNativeAddon(opts);
    expect(path).toBe(join(cacheDir, "native", VERSION, `webslm-node-${VERSION}-linux-x64-gnu.node`));
    expect(new Uint8Array(readFileSync(path))).toEqual(ADDON);
    expect(requests).toBe(1);
    // Cached: no request, even offline.
    expect(await fetchNativeAddon({ ...opts, offline: true })).toBe(path);
    expect(requests).toBe(1);
  });

  it("rejects an asset whose SHA-256 does not match, and keeps nothing", async () => {
    served.set(`/v${VERSION}/${FILE}`, gzipSync(new TextEncoder().encode("something else")));
    const opts = options();
    await expect(fetchNativeAddon(opts)).rejects.toThrow(/does not match its SHA-256/);
    expect(existsSync(join(cacheDir, "native", VERSION, `webslm-node-${VERSION}-linux-x64-gnu.node`))).toBe(false);
  });

  it("downloads again over a cached file that does not match", async () => {
    served.set(`/v${VERSION}/${FILE}`, ASSET);
    const opts = options();
    const path = await fetchNativeAddon(opts);
    writeFileSync(path, "tampered");
    expect(await fetchNativeAddon(opts)).toBe(path);
    expect(new Uint8Array(readFileSync(path))).toEqual(ADDON);
    expect(requests).toBe(2);
  });

  it("gives up without a manifest, a matching one, an entry, the network or the asset", async () => {
    const opts = options();
    await expect(fetchNativeAddon({ ...opts, manifest: undefined })).rejects.toThrow(/no native-manifest\.json/);
    await expect(fetchNativeAddon({ ...opts, manifest: { ...manifest, version: "1.0.0" } })).rejects.toThrow(
      /describes 1\.0\.0/,
    );
    await expect(fetchNativeAddon({ ...opts, platform: "darwin-arm64" })).rejects.toThrow(/no native build/);
    await expect(fetchNativeAddon({ ...opts, offline: true })).rejects.toThrow(/offline mode is on/);
    await expect(fetchNativeAddon(opts)).rejects.toThrow(/HTTP 404/);
    expect(requests).toBe(1);
    await expect(fetchNativeAddon(opts)).rejects.toBeInstanceOf(NativeUnavailable);
  });

  it("times out quickly", async () => {
    const opts = options();
    const started = Date.now();
    await expect(
      fetchNativeAddon({ ...opts, baseUrl: `${baseUrl}/slow#`, timeoutMs: 200 }),
    ).rejects.toThrow(/cannot download/);
    expect(Date.now() - started).toBeLessThan(5_000);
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

  it("falls back to WebAssembly in a package built from source, which has no manifest", async () => {
    delete process.env["WEBSLM_NATIVE_PATH"];
    resetNativeAddon();
    const choice = await chooseNative("auto", hub);
    expect(choice.addon).toBeUndefined();
    expect(choice.note).toMatch(/no native-manifest\.json .*WEBSLM_NATIVE_PATH|no native build for/);
  });

  it("falls back to WebAssembly when the addon does not load, or fails when it is required", async () => {
    process.env["WEBSLM_NATIVE_PATH"] = "/nonexistent/webslm.node";
    resetNativeAddon();
    const choice = await chooseNative("auto", hub);
    expect(choice.addon).toBeUndefined();
    expect(choice.note).toMatch(/^auto: WebAssembly \(\/nonexistent\/webslm\.node does not load/);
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
