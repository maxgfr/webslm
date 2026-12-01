/**
 * LoRA adapters through the TypeScript API: the requests and read routing
 * with a scripted engine, then end to end in wasm (Node) with the random
 * adapter the fixture script makes for SmolLM2-135M, against the `peft`
 * golden outputs.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { WebslmError } from "../src/errors.js";
import type { Model as ModelType } from "../src/index.js";
import { EngineHandle, loadModel as loadScripted, Model, normalizeAdapterSource } from "../src/models.js";
import type { LoraInfo } from "../src/types.js";
import { fakeEngine, INFO } from "./fake-engine.js";

const LORA: LoraInfo = { modules: ["model.layers.0.self_attn.q_proj"], scale: 0.5, rank: 8, mode: "unmerged" };

describe("applyAdapter and removeAdapter", () => {
  it("sends the adapter, routes reads to the adapter or the model, and updates info", async () => {
    const reads: string[] = [];
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "applyAdapter") {
        // One read of each kind, then the result.
        send({ type: "read", id: request.id, readId: 1, path: "adapter_config.json", target: "adapter" });
        send({ type: "read", id: request.id, readId: 2, path: "model.safetensors", start: 0, end: 8 });
        setTimeout(() => send({ type: "result", id: request.id, value: LORA }), 20);
      } else if (request.type === "removeAdapter") {
        send({ type: "result", id: request.id, value: LORA });
      }
    });
    const base = async (path: string) => {
      reads.push(`base:${path}`);
      return new Uint8Array(8);
    };
    const model = new Model(client, 1, INFO, { fetch: base, cacheDir: "/tmp/cache" });
    const adapter = async (path: string) => {
      reads.push(`adapter:${path}`);
      return new Uint8Array(2);
    };
    const lora = await model.applyAdapter({ fetch: adapter }, { scale: 0.5 });
    expect(lora).toEqual(LORA);
    expect(model.info().lora).toEqual(LORA);
    expect(reads.sort()).toEqual(["adapter:adapter_config.json", "base:model.safetensors"]);
    const request = sent.find((m) => m.type === "applyAdapter");
    expect(request).toMatchObject({
      type: "applyAdapter",
      model: 1,
      source: { kind: "fetch" },
      options: { scale: 0.5, cacheDir: "/tmp/cache" },
    });

    expect(await model.removeAdapter()).toEqual(LORA);
    expect(model.info().lora).toBeUndefined();
  });

  it("sends adapterMode with the load options", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "load") send({ type: "result", id: request.id, value: { model: 1, info: INFO } });
    });
    const files = { "adapter_config.json": new Uint8Array(1), "adapter_model.safetensors": new Uint8Array(1) };
    await loadScripted(
      { files: { "config.json": new Uint8Array(1) } },
      { engine: new EngineHandle(client), adapter: { files }, adapterMode: "merged" },
    );
    await loadScripted({ files: { "config.json": new Uint8Array(1) } }, { engine: new EngineHandle(client) });
    const loads = sent.flatMap((m) => (m.type === "load" ? [m] : []));
    expect(loads).toHaveLength(2);
    expect(loads[0]!.options.adapterMode).toBe("merged");
    // Unset: the engine's default ("unmerged").
    expect("adapterMode" in loads[1]!.options).toBe(false);
  });

  it("passes hub adapters with their revision and token", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "applyAdapter") send({ type: "result", id: request.id, value: LORA });
    });
    const model = new Model(client, 1, INFO);
    await model.applyAdapter("org/lora", { revision: "v2", token: "hf_x" });
    expect(sent[0]).toMatchObject({
      source: { kind: "hub", repo: "org/lora", revision: "v2", token: "hf_x" },
      options: {},
    });
  });

  it("checks adapter sources and scales", async () => {
    const files = { "adapter_config.json": new Uint8Array(1), "adapter_model.safetensors": new Blob([]) };
    expect(normalizeAdapterSource({ files })).toEqual({ kind: "files", files });
    expect(() => normalizeAdapterSource({ files: { "adapter_config.json": new Uint8Array(1) } })).toThrow(
      /adapter_model\.safetensors/,
    );
    expect(() =>
      normalizeAdapterSource({ files: { ...files, "adapter_config.json": "x" as unknown as Blob } }),
    ).toThrow(WebslmError);
    expect(normalizeAdapterSource("org/lora", "main")).toEqual({ kind: "hub", repo: "org/lora", revision: "main" });
    const { client } = fakeEngine(() => {});
    const model = new Model(client, 1, INFO);
    await expect(model.applyAdapter("org/lora", { scale: Number.NaN })).rejects.toThrow(/finite/);
  });
});

// ---------------------------------------------------------------------------
// End to end in wasm

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const adapterDir = fileURLToPath(new URL("fixtures/cache/adapters/smollm2-lora-upper/", root));
const golden = fileURLToPath(new URL("fixtures/golden/smollm2_lora.json", root));
const MODEL_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"];
const ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"];

const ready =
  existsSync(wasmFile) &&
  MODEL_FILES.every((f) => existsSync(checkpoint + f)) &&
  ADAPTER_FILES.every((f) => existsSync(adapterDir + f));
if (!ready) {
  console.warn(
    "SKIPPED wasm LoRA test: build the wasm (`pnpm build:wasm`) and run `cargo xtask fixtures --models smollm2_lora --download-only`",
  );
}

interface GoldenCase {
  name: string;
  messages: { role: string; content: string }[] | null;
  input_ids: number[];
  greedy_ids: number[];
}

describe.skipIf(!ready)("SmolLM2-135M with a LoRA adapter in wasm (Node)", () => {
  let model: ModelType;
  const bytes = (dir: string, names: string[]) =>
    Object.fromEntries(names.map((f) => [f, new Uint8Array(readFileSync(dir + f))]));

  beforeAll(async () => {
    const { loadModel } = await import("../src/index.js");
    // A custom store, so the base weights read again by applyAdapter and
    // removeAdapter go back through the page.
    const modelFiles = bytes(checkpoint, MODEL_FILES);
    model = await loadModel(
      {
        fetch: async (path, range) => {
          const data = modelFiles[path];
          if (data === undefined) return null;
          return range === undefined ? data : data.subarray(range[0], range[1]);
        },
      },
      { quant: "f32", worker: false, device: "cpu" },
    );
  }, 120_000);

  afterAll(async () => {
    await model?.unload();
  });

  it("matches peft, then removing the adapter restores the base logits bit for bit", async () => {
    const chat = (JSON.parse(readFileSync(golden, "utf8")) as { cases: GoldenCase[] }).cases.find(
      (c) => c.name === "chat",
    )!;
    const logits = async () => {
      const session = await model.session();
      const out = await session.score(chat.input_ids, { logits: "all" });
      await session.dispose();
      return out.logits!;
    };
    const base = await logits();

    const lora = await model.applyAdapter({ files: bytes(adapterDir, ADAPTER_FILES) });
    expect(lora.modules).toHaveLength(50);
    expect(lora.rank).toBe(8);
    expect(lora.mode).toBe("unmerged");
    expect(lora.baseModel).toBe("HuggingFaceTB/SmolLM2-135M-Instruct");
    expect(model.info().lora?.modules).toHaveLength(50);
    const stream = model.chat(chat.messages ?? [], { maxTokens: 32, temperature: 0, ignoreStopTokens: true });
    for await (const delta of stream) void delta;
    expect([...(await stream.result).tokens]).toEqual(chat.greedy_ids);

    expect((await model.removeAdapter())?.modules).toHaveLength(50);
    expect(model.info().lora).toBeUndefined();
    expect(await model.removeAdapter()).toBeUndefined();
    const restored = await logits();
    expect(Buffer.from(restored.buffer).equals(Buffer.from(base.buffer))).toBe(true);
  }, 240_000);

  it("rejects an adapter for another model and keeps the weights", async () => {
    const adapter = bytes(adapterDir, ADAPTER_FILES);
    const config = JSON.parse(new TextDecoder().decode(adapter["adapter_config.json"])) as Record<string, unknown>;
    // Targets k_proj too, which the weights do not cover.
    config.target_modules = ["q_proj", "k_proj"];
    const bad = { ...adapter, "adapter_config.json": new TextEncoder().encode(JSON.stringify(config)) };
    await expect(model.applyAdapter({ files: bad })).rejects.toMatchObject({ code: "INVALID_ADAPTER" });
    expect(model.info().lora).toBeUndefined();
  }, 120_000);

  it("merges an adapter at load (q8) and removes it like one applied later", async () => {
    const { loadModel } = await import("../src/index.js");
    const q8 = await loadModel(
      { files: bytes(checkpoint, MODEL_FILES) },
      {
        quant: "q8",
        worker: false,
        device: "cpu",
        adapter: { files: bytes(adapterDir, ADAPTER_FILES) },
        adapterScale: 2,
        adapterMode: "merged",
      },
    );
    try {
      expect(q8.info().lora).toMatchObject({ scale: 2, rank: 8, mode: "merged" });
      expect(q8.info().lora?.modules).toHaveLength(50);
      expect((await q8.removeAdapter())?.scale).toBe(2);
      expect(q8.info().lora).toBeUndefined();
    } finally {
      await q8.unload();
    }
  }, 120_000);
});
