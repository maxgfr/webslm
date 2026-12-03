/**
 * The persistent prefix KV cache through the WebAssembly engine in Node:
 * SmolLM2-135M from `fixtures/cache/`, served by a local stand-in for the
 * Hub into a temporary cache directory. A conversation with a long system
 * prompt runs without the cache, then with it on two loads of the model
 * (cold: it stores the prefix; warm: a new load reads it back). Every run
 * must generate the same tokens; a damaged entry is computed again.
 * Skipped when the wasm build or the checkpoint is missing.
 */

import { existsSync } from "node:fs";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import type { ChatMessage, EngineHandle, GenerationResult, LoadModelOptions } from "../src/index.js";
import { serveCheckpoint, type HubServer } from "./hub-server.js";

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const ready = existsSync(wasmFile) && existsSync(`${checkpoint}model.safetensors`);

const REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const SHA = "89abcdef0123456789abcdef0123456789abcdef";
const SYSTEM =
  "You are the support assistant of a small bakery in Lisbon. The bakery opens at seven in the " +
  "morning and closes at seven in the evening, every day except Monday. It sells sourdough bread, " +
  "rye bread, croissants, pastéis de nata, almond cakes and seasonal fruit tarts. Orders for " +
  "birthday cakes must be placed three days in advance, and the bakery delivers within five " +
  "kilometres for a fee of three euros. Answer politely, in one or two short sentences. ";
const MESSAGES: ChatMessage[] = [
  { role: "system", content: SYSTEM.repeat(3) },
  { role: "user", content: "Can I order a birthday cake for tomorrow?" },
];

describe.skipIf(!ready)("prefix KV cache in wasm (SmolLM2-135M)", () => {
  let hub: HubServer;
  let cacheDir: string;
  let engine: EngineHandle;
  let reference: GenerationResult;
  const entriesDir = () => join(cacheDir, "prefix-kv");

  async function answer(options: Partial<LoadModelOptions> = {}): Promise<GenerationResult> {
    const { loadModel } = await import("../src/index.js");
    const model = await loadModel(
      { hub: REPO, hubUrl: hub.url },
      { quant: "q8", device: "cpu", backend: "wasm", deterministic: true, cacheDir, engine, ...options },
    );
    try {
      return await model.chat(MESSAGES, { temperature: 0, maxTokens: 12, ignoreStopTokens: true }).result;
    } finally {
      await model.unload();
    }
  }

  beforeAll(async () => {
    const { createEngine } = await import("../src/index.js");
    hub = await serveCheckpoint(checkpoint, REPO, SHA);
    cacheDir = await mkdtemp(join(tmpdir(), "webslm-prefix-cache-"));
    engine = await createEngine({ worker: false });
  }, 60_000);

  afterAll(async () => {
    await engine?.terminate();
    await hub?.close();
    if (cacheDir !== undefined) await rm(cacheDir, { recursive: true, force: true });
  });

  it("stores the prompt's prefix, and a new load reads it back", async () => {
    const { prefixCacheUsage } = await import("../src/index.js");
    reference = await answer();
    expect(reference.restoredTokens ?? 0).toBe(0);
    expect(existsSync(entriesDir())).toBe(false);

    const cold = await answer({ prefixCache: true });
    expect(cold.tokens).toEqual(reference.tokens);
    expect(cold.restoredTokens).toBe(0);
    const usage = await prefixCacheUsage({ cacheDir });
    expect(usage.entries).toBeGreaterThan(0);

    const warm = await answer({ prefixCache: true });
    expect(warm.tokens).toEqual(reference.tokens);
    expect(warm.restoredTokens).toBe(Math.floor((reference.promptTokens - 1) / 64) * 64);
    expect(warm.reusedTokens).toBe(warm.restoredTokens);
    console.log(
      `SmolLM2-135M q8 in wasm, ${reference.promptTokens}-token prompt: first token in ` +
        `${Math.round(reference.timeToFirstTokenMs)} ms without the prefix cache, ` +
        `${Math.round(cold.timeToFirstTokenMs)} ms cold (storing), ` +
        `${Math.round(warm.timeToFirstTokenMs)} ms warm (${warm.restoredTokens} tokens loaded); ` +
        `${usage.entries} entries, ${(usage.bytes / 1e6).toFixed(1)} MB`,
    );
  }, 300_000);

  it("computes a damaged entry again, and can be cleared", async () => {
    const { clearPrefixCache, prefixCacheUsage } = await import("../src/index.js");
    for (const name of await readdir(entriesDir())) {
      const file = join(entriesDir(), name);
      const bytes = await readFile(file);
      const middle = bytes.length >> 1;
      bytes[middle] = (bytes[middle] ?? 0) ^ 0xff;
      await writeFile(file, bytes);
    }
    const damaged = await answer({ prefixCache: true });
    expect(damaged.tokens).toEqual(reference.tokens);
    expect(damaged.restoredTokens).toBe(0);

    await clearPrefixCache({ cacheDir });
    expect(await prefixCacheUsage({ cacheDir })).toEqual({ entries: 0, bytes: 0 });
  }, 300_000);
});
