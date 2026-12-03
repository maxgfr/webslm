/**
 * On-device training through the TypeScript API: the request the model
 * sends and the step events, with a scripted engine, then end to end in
 * wasm (Node) on SmolLM2-135M: a few steps, the adapter applied back at
 * half scale.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { WebslmError } from "../src/errors.js";
import type { Model as ModelType } from "../src/index.js";
import { Model } from "../src/models.js";
import type { Request } from "../src/protocol.js";
import type { TrainStep, WireTrainResult } from "../src/train.js";
import { fakeEngine, INFO } from "./fake-engine.js";

const STEP: TrainStep = { step: 0, lr: 1e-3, loss: 2.5, groupLosses: [2.5], tokens: 6, clamped: 0, timeMs: 12 };

describe("model.train", () => {
  it("sends the options and groups, tokenizes texts and reports each step", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "tokenize") {
        send({ type: "result", id: request.id, value: new Uint32Array([1, 2, 3]) });
      } else if (request.type === "train") {
        send({ type: "trainStep", id: request.id, step: STEP });
        send({ type: "trainStep", id: request.id, step: { ...STEP, step: 1, loss: 2 } });
        const value: WireTrainResult = {
          files: { "adapter_config.json": new Uint8Array([123, 125]) },
          steps: [STEP, { ...STEP, step: 1, loss: 2 }],
          info: { method: "lora", trainableParameters: 96, modules: ["model.layers.1.self_attn.q_proj"], device: "cpu" },
        };
        setTimeout(() => send({ type: "result", id: request.id, value }), 5);
      }
    });
    const model = new Model(client, 1, { ...INFO, repo: "org/base" });
    const steps: TrainStep[] = [];
    const result = await model.train({
      steps: 2,
      params: { method: "lora", rank: 4, targets: ["q_proj"], layers: [1] },
      optimizer: { lr: 1e-3, warmupSteps: 1, schedule: "linear", maxNormRatio: 0.1 },
      dataset: [{ ids: [4, 5, 6], weights: [1, 0] }, { text: "hello" }],
      batchSize: 2,
      loss: { ce: 0.5, kl: 1, reduction: "sequence" },
      groups: [
        {
          examples: [
            { ids: new Uint32Array([1, 2, 3]), teacher: { k: 1, ids: [7, 8], probs: [0.5, 0.25] } },
            { ids: [1, 2], teacher: "base" },
            { ids: [1, 2], teacher: { logits: new Float32Array(8) } },
          ],
          sampling: [1, 2, 3],
          weight: 0.5,
        },
      ],
      device: "gpu",
      onStep: (s) => steps.push(s),
    });
    expect(steps.map((s) => s.loss)).toEqual([2.5, 2]);
    expect(result.method).toBe("lora");
    expect(result.trainableParameters).toBe(96);
    expect(result.files["adapter_config.json"]).toEqual(new Uint8Array([123, 125]));

    const request = sent.find((m): m is Extract<Request, { type: "train" }> => m.type === "train")!;
    expect(request.steps).toBe(2);
    expect(request.baseModel).toBe("org/base");
    expect(JSON.parse(request.options)).toEqual({
      steps: 2,
      method: "lora",
      rank: 4,
      targets: ["q_proj"],
      layers: [1],
      lr: 1e-3,
      warmupSteps: 1,
      schedule: "linear",
      maxNormRatio: 0.1,
      device: "webgpu",
    });
    const [first, second] = request.groups;
    expect(JSON.parse(first!.options)).toEqual({ batchSize: 2, ce: 0.5, kl: 1, reduction: "sequence" });
    expect(first!.examples[0]).toEqual({
      ids: new Uint32Array([4, 5, 6]),
      weights: new Float32Array([1, 0]),
      teacher: "none",
      k: 0,
    });
    // The text went through the model's tokenizer.
    expect(first!.examples[1]!.ids).toEqual(new Uint32Array([1, 2, 3]));
    expect(JSON.parse(second!.options)).toEqual({ weight: 0.5, sampleWeights: [1, 2, 3] });
    expect(second!.examples.map((e) => e.teacher)).toEqual(["topk", "base", "logits"]);
    expect(second!.examples[0]!.teacherIds).toEqual(new Uint32Array([7, 8]));
    expect(second!.examples[0]!.teacherValues).toEqual(new Float32Array([0.5, 0.25]));
    expect(second!.examples[2]!.teacherValues).toEqual(new Float32Array(8));
  });

  it("rejects bad options before sending anything", async () => {
    const { client, sent } = fakeEngine(() => {});
    const model = new Model(client, 1, INFO);
    await expect(model.train({ steps: 0, dataset: [{ ids: [1, 2] }] })).rejects.toBeInstanceOf(WebslmError);
    await expect(model.train({ steps: 1 })).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    await expect(model.train({ steps: 1, dataset: [{}] })).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    const aborted = AbortSignal.abort();
    await expect(model.train({ steps: 1, dataset: [{ ids: [1, 2] }], signal: aborted })).rejects.toMatchObject({
      code: "ABORTED",
    });
    expect(sent.filter((m) => m.type === "train")).toHaveLength(0);
  });
});

// End to end in wasm

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const MODEL_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"];

const ready = existsSync(wasmFile) && MODEL_FILES.every((f) => existsSync(checkpoint + f));
if (!ready) {
  console.warn(
    "SKIPPED wasm training test: build the wasm (`pnpm build:wasm`) and run `cargo xtask fixtures --models smollm2 --download-only`",
  );
}

describe.skipIf(!ready)("training SmolLM2-135M in wasm (Node)", () => {
  let model: ModelType;

  beforeAll(async () => {
    const { loadModel } = await import("../src/index.js");
    const files = Object.fromEntries(MODEL_FILES.map((f) => [f, new Uint8Array(readFileSync(checkpoint + f))]));
    model = await loadModel({ files }, { quant: "f32", worker: false, device: "cpu" });
  }, 120_000);

  afterAll(async () => {
    await model?.unload();
  });

  it("trains LoRA factors and applies them back at half scale", async () => {
    const text = "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog.";
    const steps: TrainStep[] = [];
    const result = await model.train({
      steps: 4,
      params: { method: "lora", rank: 2, targets: ["q_proj", "v_proj"], layers: [29] },
      optimizer: { lr: 5e-2, schedule: "constant" },
      dataset: [{ text }],
      batchSize: 1,
      device: "cpu",
      onStep: (s) => steps.push(s),
    });
    expect(steps).toHaveLength(4);
    expect(result.steps.map((s) => s.step)).toEqual([0, 1, 2, 3]);
    expect(steps.every((s) => Number.isFinite(s.loss) && s.tokens > 10)).toBe(true);
    // The same sequence every step: the loss goes down.
    expect(steps[3]!.loss).toBeLessThan(steps[0]!.loss);
    expect(result.device).toBe("cpu");
    expect(result.modules).toEqual(["model.layers.29.self_attn.q_proj", "model.layers.29.self_attn.v_proj"]);
    // r · (in + out) per module: q is 576 x 576, v 192 x 576.
    expect(result.trainableParameters).toBe(2 * (576 + 576) + 2 * (576 + 192));
    const config = JSON.parse(new TextDecoder().decode(result.files["adapter_config.json"])) as Record<string, unknown>;
    expect(config).toMatchObject({ peft_type: "LORA", r: 2 });

    const ids = Array.from(await model.tokenize(text, { addSpecialTokens: true }));
    const logits = async () => {
      const session = await model.session();
      const out = await session.score(ids, { logits: "all" });
      await session.dispose();
      return out.logits!;
    };
    const base = await logits();
    const lora = await model.applyAdapter({ files: result.files }, { scale: 0.5 });
    expect(lora.modules).toHaveLength(2);
    const adapted = await logits();
    let moved = 0;
    for (let i = 0; i < base.length; i++) moved = Math.max(moved, Math.abs(base[i]! - adapted[i]!));
    expect(moved).toBeGreaterThan(1e-3);
    await model.removeAdapter();
  }, 300_000);
});
