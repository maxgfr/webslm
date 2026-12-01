/** Recommended sampling of the curated models, applied as generation defaults. */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { CURATED_MODELS, curatedModel, RECOMMENDED_SAMPLING, recommendedSampling } from "../src/curated.js";
import { Model, withRecommendedSampling } from "../src/models.js";
import type { ModelInfo } from "../src/types.js";
import { fakeEngine, INFO, summary } from "./fake-engine.js";

function chatOptions(sent: unknown[], index: number): Record<string, unknown> {
  return (sent[index] as { options: Record<string, unknown> }).options;
}

function modelFor(repo: string | undefined, info: Partial<ModelInfo> = {}) {
  const { client, sent } = fakeEngine((request, send) => {
    if (request.type === "chat" || request.type === "generate") {
      send({ type: "result", id: request.id, value: summary("ok", "stop") });
    }
  });
  const model = new Model(client, 1, { ...INFO, ...(repo === undefined ? {} : { repo }), ...info });
  return { model, sent };
}

describe("recommendedSampling", () => {
  it("has settings for every curated model", () => {
    for (const model of CURATED_MODELS) {
      const answer = recommendedSampling(model.repo, false);
      expect(answer?.temperature, model.repo).toBeGreaterThan(0);
      expect(curatedModel(model.repo.toUpperCase())).toBe(model);
    }
  });

  it("follows the model cards, by thinking mode", () => {
    expect(recommendedSampling("HuggingFaceTB/SmolLM2-360M-Instruct")).toEqual({ temperature: 0.2, topP: 0.9 });
    expect(recommendedSampling("LiquidAI/LFM2.5-350M")).toEqual({
      temperature: 0.1,
      topK: 50,
      repetitionPenalty: 1.05,
    });
    // Qwen3 thinks by default.
    expect(recommendedSampling("Qwen/Qwen3-0.6B")).toEqual({ temperature: 0.6, topK: 20, topP: 0.95, minP: 0 });
    expect(recommendedSampling("Qwen/Qwen3-0.6B", false)).toEqual({ temperature: 0.7, topK: 20, topP: 0.8, minP: 0 });
    // Qwen3.5's small checkpoints do not.
    expect(recommendedSampling("Qwen/Qwen3.5-0.8B")?.temperature).toBe(0.7);
    expect(recommendedSampling("Qwen/Qwen3.5-0.8B", true)).toMatchObject({ temperature: 0.6, presencePenalty: 1.5 });
    // Models without a thinking set use their answer set either way.
    expect(recommendedSampling("LiquidAI/LFM3-1.7B", true)).toEqual(recommendedSampling("LiquidAI/LFM3-1.7B", false));
    expect(recommendedSampling("someone/else")).toBeUndefined();
    expect(recommendedSampling(undefined)).toBeUndefined();
  });
});

describe("the sampling table", () => {
  it("is the Rust engine's table", () => {
    const file = fileURLToPath(new URL("../../../crates/webslm-core/src/recommended_sampling.json", import.meta.url));
    expect(RECOMMENDED_SAMPLING).toEqual(JSON.parse(readFileSync(file, "utf8")));
  });

  it("gives every curated model its set", () => {
    for (const model of CURATED_MODELS) {
      const name = RECOMMENDED_SAMPLING.repos[model.repo];
      expect(name, model.repo).toBeDefined();
      expect(model.sampling).toBe(RECOMMENDED_SAMPLING.sets[name!]);
      expect(model.thinksByDefault === true, model.repo).toBe(model.sampling.thinksByDefault === true);
    }
  });

  it("covers other checkpoints of the same families without sampling settings", () => {
    expect(recommendedSampling({ repo: "someone/lfm2-tune", modelType: "lfm2" })?.temperature).toBe(0.1);
    expect(recommendedSampling({ modelType: "qwen3_5_text" }, true)?.temperature).toBe(0.6);
    // Their generation_config.json wins when it samples; a listed repository's card wins anyway.
    expect(recommendedSampling({ repo: "someone/lfm2-tune", modelType: "lfm2", doSample: true })).toBeUndefined();
    expect(recommendedSampling({ repo: "Qwen/Qwen3-0.6B@main", modelType: "qwen3", doSample: true }, false)?.topP).toBe(0.8);
    expect(recommendedSampling({ repo: "someone/llama", modelType: "llama" })).toBeUndefined();
  });
});

describe("withRecommendedSampling", () => {
  it("fills only what the call leaves unset", () => {
    expect(withRecommendedSampling({ maxTokens: 4 }, "LiquidAI/LFM2.5-350M")).toEqual({
      maxTokens: 4,
      temperature: 0.1,
      topK: 50,
      repetitionPenalty: 1.05,
    });
    expect(withRecommendedSampling({ temperature: 0.9 }, "LiquidAI/LFM2.5-350M")).toEqual({
      temperature: 0.9,
      topK: 50,
      repetitionPenalty: 1.05,
    });
  });

  it("keeps greedy decoding and other repositories untouched", () => {
    const greedy = { temperature: 0 };
    expect(withRecommendedSampling(greedy, "LiquidAI/LFM2.5-350M")).toBe(greedy);
    const options = { maxTokens: 3 };
    expect(withRecommendedSampling(options, "someone/else")).toBe(options);
    expect(withRecommendedSampling(options, undefined)).toBe(options);
  });

  it("reads the thinking mode from enable_thinking", () => {
    const off = withRecommendedSampling({ templateKwargs: { enable_thinking: false } }, "Qwen/Qwen3-0.6B");
    expect(off).toMatchObject({ temperature: 0.7, topP: 0.8 });
    const on = withRecommendedSampling({ templateKwargs: { enable_thinking: true } }, "Qwen/Qwen3-0.6B");
    expect(on).toMatchObject({ temperature: 0.6, topP: 0.95 });
  });
});

describe("generation defaults", () => {
  it("send a curated model's recommended sampling to the engine", async () => {
    const { model, sent } = modelFor("Qwen/Qwen3-0.6B");
    await model.chat([{ role: "user", content: "hi" }], { templateKwargs: { enable_thinking: false } }).result;
    expect(chatOptions(sent, 0)).toMatchObject({ temperature: 0.7, topK: 20, topP: 0.8, minP: 0 });
    await model.chat([{ role: "user", content: "hi" }], { temperature: 0.3 }).result;
    expect(chatOptions(sent, 1)).toMatchObject({ temperature: 0.3, topK: 20, topP: 0.95 });
    await model.chat([{ role: "user", content: "hi" }], { temperature: 0 }).result;
    expect(chatOptions(sent, 2)).toEqual({ temperature: 0 });
    // Sessions too.
    const session = await (async () => {
      const { client, sent: sessionSent } = fakeEngine((request, send) => {
        if (request.type === "createSession") send({ type: "result", id: request.id, value: 7 });
        if (request.type === "chat") send({ type: "result", id: request.id, value: summary("ok", "stop") });
      });
      const m = new Model(client, 1, { ...INFO, repo: "LiquidAI/LFM2.5-350M" });
      return { session: await m.session(), sent: sessionSent };
    })();
    await session.session.chat([{ role: "user", content: "hi" }]).result;
    expect(chatOptions(session.sent, 1)).toMatchObject({ temperature: 0.1, topK: 50 });
  });

  it("leave other models to their generation_config.json", async () => {
    const { model, sent } = modelFor("someone/else", { generationConfig: { doSample: true, temperature: 0.8 } });
    await model.chat([{ role: "user", content: "hi" }]).result;
    expect(chatOptions(sent, 0)).toEqual({});
  });
});
