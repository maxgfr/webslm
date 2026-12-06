import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { Model } from "../src/models.js";
import type { DecisionRequest } from "../src/types.js";
import { fakeEngine, INFO } from "./fake-engine.js";
import { selectCheckpointFiles } from "../src/hub.js";

const request: DecisionRequest = {
  state: "A parcel arrived damaged.",
  questions: [
    { type: "choice", question: "Which remedy?", options: ["refund", "replacement"] },
    { type: "noul", question: "Is it damaged?" },
  ],
};

describe("typed decisions", () => {
  it("sends all questions in one request, and preserves the option order", async () => {
    const results = [
      { type: "choice", probs: new Float32Array([0.25, 0.75]), choice: 1, confidence: 0.5, calibrated: true },
      { type: "noul", probs: new Float32Array([0.125, 0.875]), pTrue: 0.875, calibrated: true },
    ];
    const { client, sent } = fakeEngine((msg, send) => {
      if (msg.type === "decide") send({ type: "result", id: msg.id, value: results });
    });
    const model = new Model(client, 1, { ...INFO, decision: { kind: "head", types: ["choice", "score", "noul"], temperatures: {} } });
    expect(await model.decide(request)).toEqual(results);
    expect(sent).toHaveLength(1);
    expect(sent[0]).toMatchObject({ type: "decide", request, options: {} });
  });

  it("requires explicit opt-in for causal scoring and rejects an aborted call", async () => {
    const { client, sent } = fakeEngine((msg, send) => {
      if (msg.type === "decide") send({ type: "result", id: msg.id, value: [] });
    });
    const model = new Model(client, 1, INFO);
    await expect(model.decide(request)).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    await expect(model.decide(request, { mode: "lm-scoring", signal: AbortSignal.abort() }))
      .rejects.toMatchObject({ code: "ABORTED" });
    expect(sent).toHaveLength(0);
    await model.decide(request, { mode: "lm-scoring", reduction: "mean" });
    expect(sent[0]).toMatchObject({ options: { mode: "lm-scoring", reduction: "mean" } });
  });

  it("downloads nested decision metadata and the checkpoint, not a diffusion decoder", () => {
    const side = [
      "config.json", "encoder/config.json", "rl_agent_config.json", "tokenizer/tokenizer.json",
      "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json",
    ];
    expect(selectCheckpointFiles([...side, "model.safetensors", "README.md"])).toEqual({
      side, weights: ["model.safetensors"],
    });
  });
});

const root = new URL("../../../", import.meta.url);
const wasm = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const dir = new URL("fixtures/cache/mgoeckel__oscar-1-17m/", root);
const files = [
  "config.json", "encoder/config.json", "rl_agent_config.json",
  "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
  "tokenizer/special_tokens_map.json", "model.safetensors",
];
const ready = existsSync(wasm) && files.every((f) => existsSync(new URL(f, dir)));
describe.skipIf(!ready)("decision head on WebAssembly", () => {
  it("matches the independent PyTorch probabilities with the raw Hub layout", async () => {
    const { loadModel } = await import("../src/index.js");
    const model = await loadModel({
      files: Object.fromEntries(files.map((f) => [f, new Uint8Array(readFileSync(new URL(f, dir)))])),
    }, { backend: "wasm", device: "cpu", quant: "f32", worker: false });
    try {
      const golden = JSON.parse(readFileSync(new URL("fixtures/golden/decision_oscar.json", root), "utf8")) as
        DecisionRequest & { probabilities: number[][] };
      const result = await model.decide({ state: golden.state, questions: golden.questions });
      expect(model.info().decision?.kind).toBe("head");
      for (let i = 0; i < result.length; i++) {
        expect(result[i]?.probs).toBeInstanceOf(Float32Array);
        const reference = golden.probabilities[i]!;
        expect(result[i]!.probs.length).toBe(reference.length);
        for (let j = 0; j < reference.length; j++) {
          expect(Math.abs(result[i]!.probs[j]! - reference[j]!)).toBeLessThan(1e-4);
        }
      }
      await expect(model.decide(request, { mode: "lm-scoring" })).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    } finally {
      await model.unload();
    }
  }, 120_000);
});
