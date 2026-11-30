/**
 * The AI SDK provider on the real WebAssembly engine, with
 * SmolLM2-135M-Instruct from `fixtures/cache/`: `generateText` and
 * `streamText` in this process, then the built package (`webslm/ai-sdk`
 * and `ai` imported by name, the engine in a worker) in a Node subprocess.
 *
 * Skipped when the wasm build or the checkpoint is missing (and the
 * subprocess part when the package is not built).
 */

import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { generateText, jsonSchema, Output, streamText } from "ai";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { createWebslm, type WebslmProvider } from "../src/ai-sdk/index.js";
import { loadModel, type Model } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
/** Any built flavour will do: the engine falls back from `threads` to `relaxed` to `simd`. */
const wasmBuilt = ["simd", "relaxed", "threads"].some((flavour) =>
  existsSync(fileURLToPath(new URL(`packages/webslm/wasm/${flavour}/webslm_wasm_bg.wasm`, root))),
);
const distEntry = fileURLToPath(new URL("packages/webslm/dist/ai-sdk/index.js", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const script = fileURLToPath(new URL("node/ai-sdk.mjs", import.meta.url));
const REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const PROMPT = "What is the capital of France? Answer in one sentence.";

const FILES = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "model.safetensors",
];

const ready = wasmBuilt && FILES.every((f) => existsSync(checkpoint + f));
if (!ready) {
  console.warn(
    "SKIPPED AI SDK wasm test: build the wasm (`pnpm build:wasm`) and download the checkpoint (`cargo xtask fixtures --models smollm2 --download-only`)",
  );
}

function files(): Record<string, Uint8Array> {
  return Object.fromEntries(FILES.map((f) => [f, new Uint8Array(readFileSync(checkpoint + f))]));
}

describe.skipIf(!ready)("AI SDK provider on SmolLM2-135M (wasm, Node)", () => {
  let provider: WebslmProvider;
  let loaded: Model | undefined;
  let loads = 0;

  beforeAll(() => {
    (globalThis as { AI_SDK_LOG_WARNINGS?: boolean }).AI_SDK_LOG_WARNINGS = false;
    provider = createWebslm({
      loadOptions: { worker: false },
      engine: {
        loadModel: async (_id, options) => {
          loads++;
          loaded = await loadModel({ files: files() }, options);
          return loaded;
        },
      },
    });
  });

  afterAll(async () => {
    await provider?.unloadAll();
  });

  it("generateText answers like the engine, with usage", async () => {
    const model = provider(REPO);
    const phases = new Set<string>();
    const info = await model.load({ onProgress: (p) => phases.add(p.phase) });
    expect(info.modelType).toBe("llama");
    expect(phases.has("load")).toBe(true);

    const result = await generateText({ model, prompt: PROMPT, temperature: 0, maxOutputTokens: 24 });
    expect(result.text).toMatch(/Paris/);
    expect(["stop", "length"]).toContain(result.finishReason);
    expect(result.usage.inputTokens).toBeGreaterThan(10);
    expect(result.usage.outputTokens).toBeGreaterThan(0);
    expect(result.usage.outputTokens).toBeLessThanOrEqual(24);

    // The same greedy decoding through the engine directly.
    const direct = await loaded!.generate(PROMPT, { temperature: 0, maxTokens: 24 });
    expect(result.text).toBe(direct);
  }, 120_000);

  it("streamText streams the same answer", async () => {
    const model = provider(REPO);
    const expected = await generateText({ model, prompt: PROMPT, temperature: 0, maxOutputTokens: 24 });
    const result = streamText({ model, prompt: PROMPT, temperature: 0, maxOutputTokens: 24 });
    const pieces: string[] = [];
    for await (const piece of result.textStream) pieces.push(piece);
    expect(pieces.length).toBeGreaterThan(1);
    expect(pieces.join("")).toBe(expected.text);
    expect(await result.finishReason).toBe(expected.finishReason);
    expect(loads).toBe(1);
  }, 120_000);

  it("reuses the cached prompt across turns and honours stop sequences", async () => {
    const model = provider(REPO);
    const first = await generateText({ model, prompt: PROMPT, temperature: 0, maxOutputTokens: 16 });
    const second = await generateText({
      model,
      messages: [
        { role: "user", content: PROMPT },
        { role: "assistant", content: first.text },
        { role: "user", content: "And of Italy?" },
      ],
      temperature: 0,
      maxOutputTokens: 16,
    });
    expect(second.usage.inputTokenDetails.cacheReadTokens).toBeGreaterThan(0);

    const stopped = await generateText({
      model,
      prompt: PROMPT,
      temperature: 0,
      maxOutputTokens: 24,
      stopSequences: ["Paris"],
    });
    expect(stopped.text).not.toContain("Paris");
    expect(stopped.finishReason).toBe("stop");
    expect(stopped.rawFinishReason).toBe("stop_string");
  }, 120_000);

  it("constrains JSON output to a schema", async () => {
    const { output, warnings } = await generateText({
      model: provider(REPO),
      prompt: "What is the capital of France? Answer in JSON.",
      temperature: 0,
      maxOutputTokens: 64,
      output: Output.object({
        schema: jsonSchema<{ capital: string }>({
          type: "object",
          properties: { capital: { type: "string" } },
          required: ["capital"],
          additionalProperties: false,
        }),
      }),
    });
    expect(warnings).toEqual([]);
    expect(Object.keys(output)).toEqual(["capital"]);
    expect(typeof output.capital).toBe("string");
  }, 120_000);

  it("aborts a generation", async () => {
    const controller = new AbortController();
    const result = streamText({
      model: provider(REPO),
      prompt: "Tell me a long story about the sea.",
      temperature: 0,
      maxOutputTokens: 200,
      abortSignal: controller.signal,
    });
    let pieces = 0;
    const types = new Set<string>();
    // The AI SDK ends the stream with an `abort` part.
    for await (const part of result.fullStream) {
      types.add(part.type);
      if (part.type === "text-delta" && ++pieces === 3) controller.abort();
    }
    expect(types.has("abort")).toBe(true);
    expect(types.has("finish")).toBe(false);
    expect(pieces).toBeLessThan(20);

    // The model is free for the next call.
    const next = await generateText({ model: provider(REPO), prompt: PROMPT, temperature: 0, maxOutputTokens: 8 });
    expect(next.text).not.toBe("");
  }, 120_000);

  it.skipIf(!existsSync(distEntry))(
    "works from the built package in a Node subprocess",
    async () => {
      const output = await new Promise<string>((resolve, reject) => {
        const child = spawn(process.execPath, [script, checkpoint], { stdio: ["ignore", "pipe", "pipe"] });
        let stdout = "";
        let stderr = "";
        child.stdout.on("data", (chunk: Buffer) => (stdout += chunk.toString()));
        child.stderr.on("data", (chunk: Buffer) => (stderr += chunk.toString()));
        const timer = setTimeout(() => {
          child.kill();
          reject(new Error(`the script did not exit within 150 s\nstderr: ${stderr}`));
        }, 150_000);
        child.on("error", reject);
        child.on("exit", (code) => {
          clearTimeout(timer);
          if (code === 0) resolve(stdout.trim().split("\n").at(-1) ?? "");
          else reject(new Error(`the script exited with code ${code}\nstderr: ${stderr}`));
        });
      });
      const result = JSON.parse(output) as {
        generated: string;
        streamed: string;
        finishReason: string;
        inputTokens: number;
        progress: number;
      };
      expect(result.generated).toMatch(/Paris/);
      expect(result.streamed).toBe(result.generated);
      expect(result.inputTokens).toBeGreaterThan(10);
      expect(result.progress).toBeGreaterThan(0);
    },
    160_000,
  );
});

const qwen = fileURLToPath(new URL("fixtures/cache/Qwen__Qwen3-0.6B/", root));
const QWEN_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"];
const qwenReady = wasmBuilt && QWEN_FILES.every((f) => existsSync(qwen + f));

describe.skipIf(!qwenReady)("AI SDK provider on Qwen3-0.6B (wasm, Node): reasoning", () => {
  let provider: WebslmProvider;

  beforeAll(() => {
    provider = createWebslm({
      loadOptions: { worker: false },
      engine: {
        loadModel: (_id, options) =>
          loadModel(
            { files: Object.fromEntries(QWEN_FILES.map((f) => [f, new Uint8Array(readFileSync(qwen + f))])) },
            options,
          ),
      },
    });
  });

  afterAll(async () => {
    await provider?.unloadAll();
  });

  it("streams the reasoning apart from the answer, and turns it off", async () => {
    const model = provider("Qwen/Qwen3-0.6B");
    const result = streamText({ model, prompt: "What is 2 + 2?", temperature: 0, maxOutputTokens: 96 });
    const types: string[] = [];
    for await (const part of result.fullStream) {
      if (types.at(-1) !== part.type) types.push(part.type);
    }
    expect(types).toContain("reasoning-delta");
    expect(types.indexOf("reasoning-delta")).toBeLessThan(types.indexOf("reasoning-end"));
    expect(await result.reasoningText).not.toBe("");
    expect(await result.reasoningText).not.toContain("<think>");

    const quick = await generateText({
      model,
      prompt: "What is 2 + 2? Answer with the number.",
      reasoning: "none",
      temperature: 0,
      maxOutputTokens: 16,
    });
    expect(quick.reasoningText).toBeUndefined();
    expect(quick.text).toContain("4");
    expect(quick.text).not.toContain("<think>");
  }, 300_000);
});
