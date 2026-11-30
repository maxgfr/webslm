/**
 * Generation controls through the WebAssembly engine in Node, with
 * SmolLM2-135M-Instruct from `fixtures/cache/` (skipped when the wasm build
 * or the checkpoint is missing, like `smoke.test.ts`).
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import type { EngineHandle, GeneratedToken, Model } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const golden = fileURLToPath(new URL("fixtures/golden/smollm2.json", root));

const FILES = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "model.safetensors",
];

const ready = existsSync(wasmFile) && FILES.every((f) => existsSync(checkpoint + f));

function files(): Record<string, Uint8Array> {
  return Object.fromEntries(FILES.map((f) => [f, new Uint8Array(readFileSync(checkpoint + f))]));
}

interface GoldenCase {
  name: string;
  messages: { role: string; content: string }[] | null;
  greedy_ids: number[];
}

describe.skipIf(!ready)("generation controls in wasm (SmolLM2-135M)", () => {
  let engine: EngineHandle;
  let model: Model;
  const chat = ready
    ? (JSON.parse(readFileSync(golden, "utf8")) as { cases: GoldenCase[] }).cases.find((c) => c.name === "chat")!
    : undefined;

  beforeAll(async () => {
    const { createEngine, loadModel } = await import("../src/index.js");
    engine = await createEngine({ worker: false });
    model = await loadModel({ files: files() }, { quant: "f32", engine });
  }, 120_000);

  afterAll(async () => {
    await model?.unload();
    await engine?.terminate();
  });

  it("streams log-probabilities without changing the greedy tokens", async () => {
    const tokens: GeneratedToken[] = [];
    const stream = model.chat(chat!.messages!, {
      maxTokens: 32,
      temperature: 0,
      ignoreStopTokens: true,
      logprobs: 3,
      onToken: (t) => {
        tokens.push(t);
      },
    });
    for await (const delta of stream) void delta;
    expect((await stream.result).tokens).toEqual(chat!.greedy_ids);
    expect(tokens.map((t) => t.id)).toEqual(chat!.greedy_ids);
    for (const t of tokens) {
      expect(t.topLogprobs).toHaveLength(3);
      expect(t.topLogprobs![0]!.id).toBe(t.id);
      expect(t.logprob).toBeCloseTo(t.topLogprobs![0]!.logprob, 5);
    }
  });

  it("stops on a stop string, a stop token and a callback", async () => {
    const messages = chat!.messages!;
    const full = await model.generate(messages, { maxTokens: 16, temperature: 0 });
    expect(full.startsWith("The capital of France is Paris")).toBe(true);
    expect(await model.generate(messages, { maxTokens: 16, temperature: 0, stop: ["of Fr"] })).toBe("The capital ");
    const [period] = await model.tokenize(".");
    expect(await model.generate(messages, { maxTokens: 16, temperature: 0, stopTokens: [period!] })).toBe(
      "The capital of France is Paris",
    );
    let count = 0;
    const stream = model.chat(messages, { maxTokens: 16, temperature: 0, onToken: () => ++count < 3 });
    let text = "";
    for await (const delta of stream) text += delta;
    const result = await stream.result;
    expect(result.finishReason).toBe("aborted");
    expect(result.tokens).toEqual(chat!.greedy_ids.slice(0, 3));
    expect(text).toBe("The capital of");
  });

  it("reproduces seeded sampling", async () => {
    const options = { maxTokens: 24, temperature: 1, seed: 11, presencePenalty: 0.4, topP: 0.95 };
    const a = await model.generate("Tell me a story.", options);
    const b = await model.generate("Tell me a story.", options);
    expect(a).toBe(b);
  });

  it("answers with JSON that follows a schema", async () => {
    const answer = await model.generate("Describe Paris as JSON with the keys city and capital.", {
      maxTokens: 80,
      temperature: 0,
      schema: {
        type: "object",
        properties: { city: { type: "string" }, capital: { type: "boolean" } },
        required: ["city", "capital"],
      },
    });
    const value = JSON.parse(answer) as { city: unknown; capital: unknown };
    expect(typeof value.city).toBe("string");
    expect(typeof value.capital).toBe("boolean");
    await expect(model.generate("Hi", { schema: { type: "string", pattern: "a+" } })).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
  });

  it("scores continuations of one prefix and forks sessions", async () => {
    const session = await model.session();
    const prefix = await model.tokenize(await model.renderChat(chat!.messages!));
    const greedy = chat!.greedy_ids.slice(0, 8);
    const [right, wrong] = await session.scoreContinuations(prefix, [
      greedy,
      await model.tokenize("The capital of France is Lyon."),
    ]);
    const sum = (a: Float32Array) => a.reduce((x, y) => x + y, 0);
    expect(right).toHaveLength(8);
    expect(sum(right!)).toBeGreaterThan(sum(wrong!));
    expect(session.length).toBe(prefix.length);
    const fork = await session.fork();
    const stream = fork.chat(chat!.messages!, { maxTokens: 8, temperature: 0, ignoreStopTokens: true });
    for await (const delta of stream) void delta;
    const result = await stream.result;
    expect(result.tokens).toEqual(greedy);
    // The fork reused the whole prompt but its last token.
    expect(result.reusedTokens).toBe(prefix.length - 1);
    await fork.dispose();
    await session.dispose();
  });

  it("aborts in the middle of a long prompt", async () => {
    const controller = new AbortController();
    const progress: number[] = [];
    const stream = model.chat([{ role: "user", content: "word ".repeat(600) }], {
      maxTokens: 8,
      signal: controller.signal,
      onPrefill: ({ done }) => {
        progress.push(done);
        controller.abort();
      },
    });
    for await (const delta of stream) void delta;
    const result = await stream.result;
    expect(result.finishReason).toBe("aborted");
    expect(result.generatedTokens).toBe(0);
    // Stopped after the first piece of the prompt.
    expect(progress).toHaveLength(1);
  });

  it("runs a second model in the same engine", async () => {
    const { loadModel } = await import("../src/index.js");
    const second = await loadModel({ files: files() }, { quant: "q8", engine });
    const [a, b] = await Promise.all([
      model.generate(chat!.messages!, { maxTokens: 8, temperature: 0 }),
      second.generate(chat!.messages!, { maxTokens: 8, temperature: 0 }),
    ]);
    expect(a.startsWith("The capital")).toBe(true);
    expect(b.startsWith("The capital")).toBe(true);
    await second.unload();
    // The first model still answers: unloading the second kept the engine.
    expect(await model.generate(chat!.messages!, { maxTokens: 4, temperature: 0 })).toBe("The capital of France");
  });
});
