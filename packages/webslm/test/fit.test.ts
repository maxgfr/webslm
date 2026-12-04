import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import {
  autoQuant,
  chooseFit,
  classifyFit,
  deviceLimits,
  fitModel,
  fitParams,
  getBrowserResources,
  maxContextLength,
  readCheckpointShapes,
  WASM_MEMORY_LIMIT,
  type BrowserResources,
} from "../src/fit.js";
import { checkModel } from "../src/hub.js";
import {
  estimateModelMemory,
  kvCacheBytes,
  matrixBytes,
  type EstimateFormat,
  type KvCacheType,
  type MemoryEstimate,
} from "../src/memory.js";
import { resolveAutoQuant } from "../src/models.js";
import { fakeHub, safetensorsFile, text } from "./helpers.js";

const GIB = 1024 ** 3;

interface FixtureCase {
  readonly quant: EstimateFormat;
  readonly contextLength?: number;
  readonly vision?: boolean;
  readonly kvCache?: KvCacheType;
  readonly kvBudget?: number;
  readonly mtp?: boolean;
  readonly expected: Record<string, number>;
}

interface FixtureModel {
  readonly name: string;
  readonly config: unknown;
  readonly tensors: [string, number[]][];
  readonly cases: FixtureCase[];
}

const fixture = JSON.parse(
  readFileSync(new URL("../../../fixtures/memory/estimates.json", import.meta.url), "utf8"),
) as { models: FixtureModel[] };

describe("estimateModelMemory", () => {
  it("gives the numbers of the Rust estimate (fixtures/memory/estimates.json)", () => {
    let checked = 0;
    for (const model of fixture.models) {
      for (const c of model.cases) {
        const e = estimateModelMemory(model.config, model.tensors, {
          quant: c.quant,
          ...(c.contextLength === undefined ? {} : { contextLength: c.contextLength }),
          ...(c.vision === undefined ? {} : { vision: c.vision }),
          ...(c.kvCache === undefined ? {} : { kvCache: c.kvCache }),
          ...(c.kvBudget === undefined ? {} : { kvBudget: c.kvBudget }),
          ...(c.mtp === undefined ? {} : { mtp: c.mtp }),
        });
        expect(
          {
            weights: e.weights,
            kvCache: e.kvCache,
            kvPerToken: e.kvPerToken,
            activations: e.activations,
            largestBuffer: e.largestBuffer,
            contextLength: e.contextLength,
            decodeBytes: e.decodeBytes,
          },
          `${model.name} ${c.quant} ${c.contextLength ?? "default"} ${c.kvCache ?? "f32"} ${c.kvBudget ?? "-"}`,
        ).toEqual(c.expected);
        expect(e.total).toBe(e.weights + e.kvCache + e.activations);
        checked += 1;
      }
    }
    expect(checked).toBeGreaterThanOrEqual(15);
  });

  it("sizes the KV cache by layer type", () => {
    const config = {
      model_type: "lfm3",
      hidden_size: 64,
      num_hidden_layers: 4,
      num_attention_heads: 4,
      num_key_value_heads: 1,
      head_dim: 32,
      layer_types: ["conv", "sliding_attention", "full_attention", "linear_attention"],
      sliding_window: 16,
      conv_L_cache: 7,
      linear_num_key_heads: 2,
      linear_key_head_dim: 8,
    };
    const e = estimateModelMemory(config, {}, { contextLength: 1000 });
    expect(e.kvPerToken).toBe(2 * 32 * 4);
    expect(e.kvLayers.fullAttention).toEqual({ layers: 1, bytes: 2 * 32 * 4 * 1000 });
    expect(e.kvLayers.slidingAttention).toEqual({ layers: 1, bytes: 2 * 32 * 4 * 31 });
    expect(e.kvLayers.conv).toEqual({ layers: 1, bytes: 64 * 3 * 4 * 7 });
    expect(e.kvLayers.linearAttention.layers).toBe(1);

    // Int8 (KIVI): 2 x 32 codes, 8 bytes of key scales and 8 of value
    // scales per position; 992 positions quantized, one f32 group.
    const int8 = estimateModelMemory(config, {}, { contextLength: 1000, kvCache: "int8", kvResidual: 0 });
    expect(int8.kvPerToken).toBe(80);
    expect(int8.kvLayers.fullAttention.bytes).toBe(80 * 992 + 32 * 2 * 32 * 4);
    expect(int8.kvLayers.slidingAttention).toEqual(e.kvLayers.slidingAttention);
    expect(kvCacheBytes(1, 32, 1000, "int8", 0)).toBe(int8.kvLayers.fullAttention.bytes);
    // Eviction caps full attention at the budget.
    const capped = estimateModelMemory(config, {}, { contextLength: 1000, kvBudget: 100 });
    expect(capped.kvPerToken).toBe(0);
    expect(capped.kvLayers.fullAttention.bytes).toBe(2 * 32 * 4 * 100);
    expect(() => estimateModelMemory(config, {}, { kvCache: "q4" as KvCacheType })).toThrow(/kvCache/);
  });

  it("counts the multi-token prediction head only when asked", () => {
    const config = {
      model_type: "qwen3_5_text",
      hidden_size: 64,
      num_hidden_layers: 1,
      num_attention_heads: 2,
      num_key_value_heads: 1,
      head_dim: 32,
      vocab_size: 40000,
      tie_word_embeddings: true,
      layer_types: ["full_attention"],
    };
    const tensors: [string, number[]][] = [
      ["model.embed_tokens.weight", [40000, 64]],
      ["mtp.fc.weight", [64, 128]],
      ["mtp.norm.weight", [64]],
    ];
    const off = estimateModelMemory(config, tensors, { contextLength: 100 });
    const on = estimateModelMemory(config, tensors, { contextLength: 100, mtp: true });
    // The head's matrix and norm, and the 32768 leading rows of the tied
    // output projection it drafts over.
    expect(on.weights - off.weights).toBe(matrixBytes(64, 128, "q8") + 64 * 4 + matrixBytes(32768, 64, "q8"));
    // A one-layer f32 cache.
    expect(on.kvPerToken - off.kvPerToken).toBe(2 * 32 * 4);
    expect(on.kvCache - off.kvCache).toBe(2 * 32 * 4 * 100);
  });

  it("stores matrices whose rows are not whole blocks in f32", () => {
    expect(matrixBytes(2, 64, "q8")).toBe(4 * 34);
    expect(matrixBytes(2, 64, "q4")).toBe(8 * 10);
    expect(matrixBytes(1, 40, "q8")).toBe(160);
    expect(matrixBytes(2, 64, "f16")).toBe(256);
  });

  it("rejects malformed configs", () => {
    expect(() => estimateModelMemory({ hidden_size: 8 }, {})).toThrow(/num_hidden_layers/);
    expect(() =>
      estimateModelMemory(
        { hidden_size: 8, num_hidden_layers: 2, num_attention_heads: 2, layer_types: ["conv"] },
        {},
      ),
    ).toThrow(/1 entries for 2 layers/);
    expect(() => estimateModelMemory(null, {})).toThrow();
  });
});

function sized(total: number, quant: "q8" | "q4" = "q8", kvPerToken = 0): MemoryEstimate {
  return {
    quant,
    weights: total,
    kvCache: kvPerToken * 64,
    kvPerToken,
    activations: 0,
    largestBuffer: 1,
    contextLength: 64,
    decodeBytes: total,
    total: total + kvPerToken * 64,
    kvLayers: {
      fullAttention: { layers: 0, bytes: 0 },
      slidingAttention: { layers: 0, bytes: 0 },
      conv: { layers: 0, bytes: 0 },
      linearAttention: { layers: 0, bytes: 0 },
    },
  };
}

describe("fit rules", () => {
  it("splits at 80% and 100% of the usable memory", () => {
    expect(classifyFit(79, 100)).toBe("fits");
    expect(classifyFit(80, 100)).toBe("tight");
    expect(classifyFit(100, 100)).toBe("tight");
    expect(classifyFit(101, 100)).toBe("too-big");
    expect(classifyFit(1, 0)).toBe("too-big");
    expect(classifyFit(1, undefined)).toBe("unknown");
  });

  it("derives device limits from the browser's resources", () => {
    const none = deviceLimits({});
    expect(none).toEqual([
      expect.objectContaining({ device: "cpu", usableBytes: WASM_MEMORY_LIMIT }),
    ]);
    const eight = deviceLimits({
      deviceMemoryBytes: 8 * GIB,
      webgpu: { description: "gpu", maxBufferBytes: GIB },
    });
    expect(eight[0]).toMatchObject({ device: "webgpu", usableBytes: 6 * GIB, maxBufferBytes: GIB });
    // wasm32 cannot address more than 4 GiB.
    expect(eight[1]).toMatchObject({ device: "cpu", usableBytes: WASM_MEMORY_LIMIT });
    const two = deviceLimits({ deviceMemoryBytes: 2 * GIB });
    expect(two[0]).toMatchObject({ device: "cpu", usableBytes: GIB });
    // Without deviceMemory, WebGPU memory is unknown.
    expect(deviceLimits({ webgpu: { description: "gpu", maxBufferBytes: GIB } })[0]?.usableBytes).toBeUndefined();
  });

  it("keeps q8 unless memory is short, trying every device first", () => {
    const gpu = { device: "webgpu" as const, usableBytes: 1000, source: "t" };
    const cpu = { device: "cpu" as const, usableBytes: 2000, source: "t" };
    const q8 = sized(1000);
    const q4 = sized(600, "q4");
    expect(chooseFit([q8, q4], [gpu, cpu])).toMatchObject({ quant: "q8", device: "cpu", level: "fits" });
    expect(chooseFit([q8, q4], [{ ...cpu, usableBytes: 800 }])).toMatchObject({ quant: "q4", level: "fits" });
    expect(chooseFit([q8, q4], [{ ...cpu, usableBytes: 700 }])).toMatchObject({ quant: "q4", level: "tight" });
    expect(chooseFit([q8, q4], [{ ...cpu, usableBytes: 500 }])).toBeUndefined();
    // A buffer above the device's limit rules the device out.
    expect(chooseFit([q8], [{ ...gpu, usableBytes: 10_000, maxBufferBytes: 0 }, cpu])).toMatchObject({
      device: "cpu",
    });
  });

  it("finds the longest context that fits", () => {
    const e = sized(100, "q8", 1);
    expect(maxContextLength(e, 1000, 4096)).toBe(700);
    expect(maxContextLength(e, 1000, 512)).toBe(512);
    expect(maxContextLength(e, 100, 4096)).toBeUndefined();
  });

  it("reads the browser's resources", async () => {
    const resources = await getBrowserResources({
      navigator: {
        deviceMemory: 4,
        storage: { estimate: async () => ({ quota: 10 * GIB, usage: GIB }) },
        gpu: {
          requestAdapter: async () => ({
            info: { description: "Test GPU" },
            limits: { maxBufferSize: 2 * GIB, maxStorageBufferBindingSize: GIB },
          }),
        },
      },
    });
    expect(resources).toEqual({
      deviceMemoryBytes: 4 * GIB,
      storageAvailableBytes: 9 * GIB,
      webgpu: { description: "Test GPU", maxBufferBytes: GIB },
    });
    expect(await getBrowserResources({})).toEqual({});
    const failing = await getBrowserResources({
      navigator: {
        storage: {
          estimate: async () => {
            throw new Error("insecure");
          },
        },
        gpu: { requestAdapter: async () => null },
      },
    });
    expect(failing).toEqual({});
  });

  it("gives a quick verdict from a parameter count", () => {
    const small: BrowserResources = { deviceMemoryBytes: 2 * GIB };
    expect(fitParams(135e6, small)).toMatchObject({ quant: "q8", level: "fits" });
    expect(fitParams(1.7e9, small)).toMatchObject({ level: "too-big" });
    const roomy: BrowserResources = { deviceMemoryBytes: 8 * GIB };
    expect(fitParams(1.7e9, roomy)).toMatchObject({ quant: "q8", level: "fits" });
  });
});

const SHA = "f".repeat(40);
const CONFIG = {
  model_type: "qwen3",
  hidden_size: 64,
  intermediate_size: 128,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  head_dim: 16,
  vocab_size: 100,
  max_position_embeddings: 2048,
  tie_word_embeddings: true,
};
const TENSORS: Record<string, { dtype: string; shape: number[] }> = {
  "model.embed_tokens.weight": { dtype: "BF16", shape: [100, 64] },
  "model.norm.weight": { dtype: "F32", shape: [64] },
};
for (let i = 0; i < 2; i++) {
  for (const [name, shape] of [
    ["self_attn.q_proj", [64, 64]],
    ["self_attn.k_proj", [32, 64]],
    ["self_attn.v_proj", [32, 64]],
    ["self_attn.o_proj", [64, 64]],
    ["mlp.gate_proj", [128, 64]],
    ["mlp.up_proj", [128, 64]],
    ["mlp.down_proj", [64, 128]],
  ] as const) {
    TENSORS[`model.layers.${i}.${name}.weight`] = { dtype: "BF16", shape: [...shape] };
  }
}

function tinyHub() {
  return fakeHub({
    repo: "org/tiny",
    sha: SHA,
    files: {
      "config.json": text(JSON.stringify(CONFIG)),
      "tokenizer.json": text("{}"),
      "tokenizer_config.json": text('{"chat_template":"x"}'),
      "model.safetensors": safetensorsFile(TENSORS),
    },
  });
}

describe("checkModel and fitModel", () => {
  it("adds the memory estimate per quant to checkModel", async () => {
    const check = await checkModel("org/tiny", { fetch: tinyHub().fetch, contextLength: 128 });
    expect(check.config).toEqual(CONFIG);
    expect(check.tensors).toHaveLength(Object.keys(TENSORS).length);
    expect(check.memory?.q8).toEqual(
      estimateModelMemory(CONFIG, TENSORS, { quant: "q8", contextLength: 128 }),
    );
    expect(check.memory?.q4.weights).toBeLessThan(check.memory?.q8.weights ?? 0);
    expect(check.memory?.f32.contextLength).toBe(128);
  });

  it("fits a model against the browser's resources without downloading it", async () => {
    const hub = tinyHub();
    const fit = await fitModel("org/tiny", {
      fetch: hub.fetch,
      resources: { deviceMemoryBytes: 4 * GIB, storageAvailableBytes: 10 * GIB },
    });
    expect(fit.level).toBe("fits");
    expect(fit.recommended).toMatchObject({ quant: "q8", device: "cpu", level: "fits", maxContextLength: 2048 });
    expect(fit.contextLength).toBe(2048);
    expect(fit.storage).toMatchObject({ fits: true, availableBytes: 10 * GIB });
    expect(fit.devices.map((d) => d.device)).toEqual(["cpu"]);
    expect(fit.devices[0]?.levels).toEqual({ q8: "fits", q4: "fits", f32: "fits" });
    // Only the headers were read.
    const weights = hub.requests.filter((r) => r.url.endsWith("model.safetensors"));
    expect(weights.every((r) => r.range !== undefined)).toBe(true);

    const cramped = await fitModel("org/tiny", {
      fetch: hub.fetch,
      resources: { storageAvailableBytes: 10 },
    });
    expect(cramped.storage.fits).toBe(false);
  });
});

describe('quant: "auto"', () => {
  const files = {
    "config.json": text(JSON.stringify(CONFIG)),
    "model.safetensors": safetensorsFile(TENSORS),
  };

  it("reads the shapes of a checkpoint held by the page", async () => {
    const shapes = await readCheckpointShapes(async (path, range) => {
      const bytes = files[path as keyof typeof files];
      return bytes === undefined ? undefined : range === undefined ? bytes : bytes.subarray(range[0], range[1]);
    });
    expect(shapes.config).toEqual(CONFIG);
    expect(shapes.tensors).toHaveLength(Object.keys(TENSORS).length);
    expect(shapes.params).toBe(100 * 64 + 64 + 2 * (64 * 64 * 2 + 32 * 64 * 2 + 128 * 64 * 3));
  });

  it("loads q8 when it fits, q4 when memory is short", () => {
    // Weights large enough to outweigh the activations.
    const tensors = [
      ...Object.entries(TENSORS).map(([n, t]) => [n, t.shape] as const),
      ["model.layers.0.mlp.wide.weight", [8192, 8192]] as const,
    ];
    const shapes = { config: CONFIG, tensors, params: 1e9 };
    expect(autoQuant(shapes, {})).toEqual({ quant: "q8" });
    const q8 = estimateModelMemory(CONFIG, tensors, { quant: "q8" });
    const q4 = estimateModelMemory(CONFIG, tensors, { quant: "q4" });
    expect(q4.total).toBeLessThan(q8.total);
    // A device that holds q4 comfortably but not q8: room for q4 / 0.75.
    const usable = Math.floor(q4.total / 0.75);
    expect(usable).toBeLessThan(q8.total / 0.8);
    const tight = autoQuant(shapes, {
      webgpu: { description: "gpu", maxBufferBytes: 2 ** 40 },
      deviceMemoryBytes: usable + GIB,
    });
    expect(tight.quant).toBe("q4");
    expect(tight.note).toMatch(/^auto: q4, because q8 needs about/);
  });

  it("resolves auto for files sources, and falls back to q8 when the model cannot be sized", async () => {
    await expect(resolveAutoQuant({ kind: "files", files }, {})).resolves.toEqual({ quant: "q8" });
    const broken = await resolveAutoQuant({ kind: "files", files: { "config.json": text("{}") } }, {});
    expect(broken.quant).toBe("q8");
    expect(broken.note).toMatch(/could not be sized/);
    const fetched = await resolveAutoQuant(
      {
        kind: "fetch",
        fetch: async (path, range) => {
          const bytes = files[path as keyof typeof files];
          return bytes === undefined ? null : range === undefined ? bytes : bytes.slice(range[0], range[1]);
        },
      },
      {},
    );
    expect(fetched).toEqual({ quant: "q8" });
  });
});
