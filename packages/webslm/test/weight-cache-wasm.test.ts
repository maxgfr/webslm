/**
 * The converted-weight cache through the WebAssembly engine in Node:
 * SmolLM2-135M from `fixtures/cache/`, served by a local stand-in for the
 * Hub into a temporary cache directory. The first load converts the BF16
 * checkpoint to Q8_0 and stores the result; the next ones read it back and
 * must answer exactly as a load that converts. Skipped when the wasm build
 * or the checkpoint is missing.
 */

import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, stat, truncate, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import type { EngineHandle, LoadModelOptions, Model } from "../src/index.js";
import { serveCheckpoint, type HubServer } from "./hub-server.js";

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const ready = existsSync(wasmFile) && existsSync(`${checkpoint}model.safetensors`);

const REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const SHA = "89abcdef0123456789abcdef0123456789abcdef";
const PROMPT = [{ role: "user", content: "What is the capital of France? Answer in one sentence." }];

describe.skipIf(!ready)("converted-weight cache in wasm (SmolLM2-135M)", () => {
  let hub: HubServer;
  let cacheDir: string;
  let engine: EngineHandle;
  let reference: readonly number[];
  const file = () => join(cacheDir, REPO, SHA, "quantized", "q8_0", "weights.webslmq");

  async function load(options: Partial<LoadModelOptions> = {}): Promise<Model> {
    const { loadModel } = await import("../src/index.js");
    return loadModel({ hub: REPO, hubUrl: hub.url }, { quant: "q8", device: "cpu", cacheDir, engine, ...options });
  }

  async function answer(model: Model): Promise<readonly number[]> {
    const result = await model.chat(PROMPT, { temperature: 0, maxTokens: 16 }).result;
    return result.tokens;
  }

  beforeAll(async () => {
    const { createEngine } = await import("../src/index.js");
    hub = await serveCheckpoint(checkpoint, REPO, SHA);
    cacheDir = await mkdtemp(join(tmpdir(), "webslm-weight-cache-"));
    engine = await createEngine({ worker: false });
  }, 60_000);

  afterAll(async () => {
    await engine?.terminate();
    await hub?.close();
    if (cacheDir !== undefined) await rm(cacheDir, { recursive: true, force: true });
  });

  it("writes the converted weights on the first load, then reads them back", async () => {
    const first = await load();
    const written = first.info();
    expect(written.weightCache.status).toBe("written");
    expect((await stat(file())).size).toBe(written.weightCache.bytes);
    reference = await answer(first);
    await first.unload();

    const second = await load();
    const hit = second.info();
    expect(hit.weightCache.status).toBe("hit");
    expect(hit.weightCache.bytes).toBeGreaterThan(0);
    expect(hit.quant).toBe(written.quant);
    // The safetensors are only read for their header.
    const weights = hit.files.find((f) => f.file === "model.safetensors");
    expect(weights?.bytesRead ?? 0).toBeLessThan(1 << 20);
    expect(await answer(second)).toEqual(reference);
    await second.unload();
    console.log(
      `SmolLM2-135M q8 in wasm: ${Math.round(written.loadTimeMs)} ms converting and storing, ` +
        `${Math.round(hit.loadTimeMs)} ms from the converted weights ` +
        `(${(hit.weightCache.bytes / 1e6).toFixed(0)} MB)`,
    );
  }, 180_000);

  it("can be turned off, and leaves float formats alone", async () => {
    const off = await load({ weightCache: false });
    expect(off.info().weightCache).toEqual({ status: "off", bytes: 0 });
    expect(await answer(off)).toEqual(reference);
    await off.unload();
    const f32 = await load({ quant: "f32" });
    expect(f32.info().weightCache.status).toBe("off");
    await f32.unload();
    expect(existsSync(join(cacheDir, REPO, SHA, "quantized", "f32"))).toBe(false);
  }, 180_000);

  it("rebuilds a damaged or truncated file", async () => {
    const size = (await stat(file())).size;
    await truncate(file(), size - 5);
    const rebuilt = await load();
    expect(rebuilt.info().weightCache.status).toBe("written");
    expect(await answer(rebuilt)).toEqual(reference);
    await rebuilt.unload();
    expect((await stat(file())).size).toBe(size);

    // A weight that fails its CRC is converted again, and the file dropped.
    const bytes = await readFile(file());
    bytes[64] = (bytes[64] ?? 0) ^ 0xff;
    await writeFile(file(), bytes);
    const damaged = await load();
    expect(damaged.info().weightCache.status).toBe("hit");
    expect(await answer(damaged)).toEqual(reference);
    await damaged.unload();
    expect(existsSync(file())).toBe(false);
  }, 240_000);
});
