/**
 * The AI SDK provider over a scripted engine: prompt conversion, call
 * settings, reasoning parts, usage, warnings, aborts and the shared lazy
 * loads, through the AI SDK's own `generateText` and `streamText`.
 */

import type { LanguageModelV4CallOptions, LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { embed, embedMany, generateText, jsonSchema, streamText, tool } from "ai";
import { beforeAll, describe, expect, it, vi } from "vitest";

import { createWebslm, type WebslmEngine, type WebslmModelSettings } from "../src/ai-sdk/index.js";
import { Model } from "../src/models.js";
import type { Request, WireGenerationResult } from "../src/protocol.js";
import type { LoadModelOptions, ModelInfo } from "../src/types.js";
import { fakeEngine, INFO, summary } from "./fake-engine.js";

type Generation = Extract<Request, { type: "chat" | "generate" }>;

interface FakeOptions {
  /** Pieces of the answer to each generation request. */
  readonly answer?: (request: Generation) => readonly string[];
  readonly finishReason?: WireGenerationResult["finishReason"];
  readonly info?: Partial<ModelInfo>;
  /** `"qwen"`: a Qwen3-like `enable_thinking` switch that thinks by default. */
  readonly template?: "plain" | "qwen";
  /** Milliseconds between pieces (0: all at once). */
  readonly delayMs?: number;
}

/** A Model over a scripted engine, with every request it received. */
function fakeModel(options: FakeOptions = {}) {
  const finished = new Set<number>();
  const { client, sent } = fakeEngine((request, send) => {
    switch (request.type) {
      case "renderChat": {
        const head = "<|im_start|>assistant\n";
        const off = request.templateKwargs.enable_thinking === false;
        send({
          type: "result",
          id: request.id,
          value: options.template === "qwen" && off ? `${head}<think>\n\n</think>\n\n` : head,
        });
        break;
      }
      case "chat":
      case "generate": {
        const pieces = options.answer?.(request) ?? ["Hello", " there"];
        const finish = (reason: WireGenerationResult["finishReason"]) => {
          if (finished.has(request.id)) return;
          finished.add(request.id);
          send({ type: "result", id: request.id, value: summary(pieces.join(""), reason) });
        };
        const delay = options.delayMs ?? 0;
        if (delay === 0) {
          pieces.forEach((text, i) => send({ type: "delta", id: request.id, text, token: i }));
          finish(options.finishReason ?? "stop");
          break;
        }
        pieces.forEach((text, i) => {
          setTimeout(() => {
            if (finished.has(request.id)) return;
            send({ type: "delta", id: request.id, text, token: i });
            if (i === pieces.length - 1) finish(options.finishReason ?? "stop");
          }, delay * (i + 1));
        });
        break;
      }
      case "abort":
        if (!finished.has(request.target)) {
          finished.add(request.target);
          send({ type: "result", id: request.target, value: summary("", "aborted") });
        }
        break;
      case "unload":
        send({ type: "result", id: request.id, value: true });
        break;
      default:
        send({ type: "error", id: request.id, error: { code: "ENGINE", message: request.type } });
    }
  });
  const model = new Model(client, 1, { ...INFO, ...options.info });
  const generations = () => sent.filter((r): r is Generation => r.type === "chat" || r.type === "generate");
  return { model, sent, generations };
}

/** A provider whose engine hands out `fake`'s model, recording each load. */
function provider(fake: ReturnType<typeof fakeModel>, loadDelayMs = 0) {
  const loads: { id: string; options: LoadModelOptions }[] = [];
  const engine: WebslmEngine = {
    loadModel: async (id, options) => {
      loads.push({ id, options });
      options.onProgress?.({
        phase: "download",
        file: "model.safetensors",
        loadedBytes: 5,
        totalBytes: 10,
        overallLoadedBytes: 5,
        overallTotalBytes: 10,
      });
      if (loadDelayMs > 0) {
        await new Promise<void>((resolve, reject) => {
          const timer = setTimeout(resolve, loadDelayMs);
          options.signal?.addEventListener("abort", () => {
            clearTimeout(timer);
            reject(new DOMException("aborted", "AbortError"));
          });
        });
      }
      return fake.model;
    },
  };
  return { webslm: createWebslm({ engine }), loads };
}

const THINKING = ["<think>", "\nThe user", " says hi.", "\n", "</", "think>", "\n\n", "Hello", "!"];

function call(prompt: string): LanguageModelV4CallOptions {
  return { prompt: [{ role: "user", content: [{ type: "text", text: prompt }] }] };
}

async function collect(stream: ReadableStream<LanguageModelV4StreamPart>): Promise<LanguageModelV4StreamPart[]> {
  const parts: LanguageModelV4StreamPart[] = [];
  for await (const part of stream) parts.push(part);
  return parts;
}

beforeAll(() => {
  (globalThis as { AI_SDK_LOG_WARNINGS?: boolean }).AI_SDK_LOG_WARNINGS = false;
});

describe("generateText", () => {
  it("answers with text, usage and finish reason", async () => {
    const fake = fakeModel();
    const { webslm, loads } = provider(fake);
    const result = await generateText({ model: webslm("org/model"), prompt: "Hi" });
    expect(result.text).toBe("Hello there");
    expect(result.finishReason).toBe("stop");
    expect(result.usage.inputTokens).toBe(3);
    expect(result.usage.outputTokens).toBe(2);
    expect(result.warnings).toEqual([]);
    expect(result.providerMetadata?.webslm?.backend).toBe("CPU (wasm)");
    expect(loads.map((l) => l.id)).toEqual(["org/model"]);
    const [request] = fake.generations();
    expect(request?.type).toBe("chat");
    if (request?.type !== "chat") return;
    expect(request.messages).toEqual([{ role: "user", content: "Hi" }]);
    // The simple API's default temperature when the checkpoint sets none.
    expect(request.options).toEqual({ temperature: 0.7 });
  });

  it("passes the call settings to the engine", async () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    await generateText({
      model: webslm("org/model", { minP: 0.05, repetitionPenalty: 1.1 }),
      system: "Be brief.",
      prompt: "Hi",
      maxOutputTokens: 12,
      temperature: 0,
      topP: 0.9,
      topK: 20,
      seed: 7,
      stopSequences: ["\n\n"],
    });
    const [request] = fake.generations();
    if (request?.type !== "chat") throw new Error("expected a chat request");
    expect(request.messages).toEqual([
      { role: "system", content: "Be brief." },
      { role: "user", content: "Hi" },
    ]);
    expect(request.options).toEqual({
      maxTokens: 12,
      temperature: 0,
      topP: 0.9,
      topK: 20,
      minP: 0.05,
      repetitionPenalty: 1.1,
      seed: 7,
      stop: ["\n\n"],
    });
  });

  it("takes providerOptions.webslm over the model settings", async () => {
    const fake = fakeModel({ info: { generationConfig: { temperature: 0.6 } } });
    const { webslm } = provider(fake);
    await generateText({
      model: webslm("org/model", { temperature: 0.2, topK: 5 }),
      prompt: "Hi",
      providerOptions: { webslm: { topK: 8, templateKwargs: { custom: true } } },
    });
    await generateText({ model: webslm("org/model"), prompt: "Hi" });
    const [first, second] = fake.generations();
    expect(first?.options).toEqual({ temperature: 0.2, topK: 8, templateKwargs: { custom: true } });
    // The checkpoint's temperature when nothing else sets one.
    expect(second?.options).toEqual({ temperature: 0.6 });
  });

  it("returns the reasoning of a thinking model apart from the answer", async () => {
    const fake = fakeModel({ template: "qwen", answer: () => THINKING });
    const { webslm } = provider(fake);
    const result = await generateText({ model: webslm("Qwen/Qwen3-0.6B"), prompt: "Hi" });
    expect(result.text).toBe("Hello!");
    expect(result.reasoningText).toBe("The user says hi.");
    expect(result.content.map((p) => p.type)).toEqual(["reasoning", "text"]);
  });

  it("maps the reasoning setting to enable_thinking", async () => {
    const fake = fakeModel({ template: "qwen", answer: () => ["Hello!"] });
    const { webslm } = provider(fake);
    await generateText({ model: webslm("Qwen/Qwen3-0.6B"), prompt: "Hi", reasoning: "none" });
    await generateText({ model: webslm("Qwen/Qwen3-0.6B"), prompt: "Hi", reasoning: "high" });
    await generateText({ model: webslm("Qwen/Qwen3-0.6B", { think: false }), prompt: "Hi" });
    const kwargs = fake.generations().map((r) => r.options.templateKwargs);
    expect(kwargs).toEqual([{ enable_thinking: false }, { enable_thinking: true }, { enable_thinking: false }]);
  });

  it("does not send enable_thinking to templates without the switch", async () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    await generateText({ model: webslm("org/model"), prompt: "Hi", reasoning: "none" });
    expect(fake.generations()[0]?.options.templateKwargs).toBeUndefined();
  });

  it("maps length and context limits to the length finish reason", async () => {
    const fake = fakeModel({ finishReason: "length" });
    const { webslm } = provider(fake);
    const result = await generateText({ model: webslm("org/model"), prompt: "Hi", maxOutputTokens: 2 });
    expect(result.finishReason).toBe("length");
    expect(result.rawFinishReason).toBe("length");
  });

  it("completes raw text when the checkpoint has no chat template", async () => {
    const fake = fakeModel({ info: { hasChatTemplate: false } });
    const { webslm } = provider(fake);
    const result = await generateText({ model: webslm("org/base"), prompt: "Once upon a time" });
    expect(result.text).toBe("Hello there");
    const [request] = fake.generations();
    expect(request?.type).toBe("generate");
    if (request?.type === "generate") expect(request.prompt).toBe("Once upon a time");
  });
});

describe("generation controls", () => {
  it("passes penalties and a thinking budget from the reasoning level", async () => {
    const fake = fakeModel({ template: "qwen", answer: () => ["Hi"] });
    const { webslm } = provider(fake);
    const result = await generateText({
      model: webslm("Qwen/Qwen3-0.6B"),
      prompt: "Hi",
      presencePenalty: 0.5,
      frequencyPenalty: 0.25,
      reasoning: "low",
    });
    expect(result.warnings).toEqual([]);
    await generateText({ model: webslm("Qwen/Qwen3-0.6B"), prompt: "Hi", reasoning: "high" });
    await generateText({ model: webslm("Qwen/Qwen3-0.6B", { thinkingBudget: 64 }), prompt: "Hi" });
    await generateText({ model: webslm("Qwen/Qwen3-0.6B", { thinkingBudget: 64 }), prompt: "Hi", reasoning: "none" });
    const [low, high, own, none] = fake.generations().map((r) => r.options);
    expect(low).toMatchObject({ presencePenalty: 0.5, frequencyPenalty: 0.25, thinkingBudget: 512 });
    expect(high?.thinkingBudget).toBeUndefined();
    expect(own?.thinkingBudget).toBe(64);
    expect(none?.thinkingBudget).toBeUndefined();
  });

  it("constrains JSON output to the schema", async () => {
    const fake = fakeModel({ answer: () => ['{"ok":', "true}"] });
    const { webslm } = provider(fake);
    const schema = {
      $schema: "http://json-schema.org/draft-07/schema#",
      type: "object",
      properties: { ok: { type: "boolean" } },
      required: ["ok"],
      additionalProperties: false,
    };
    const result = await webslm("org/model").doGenerate({
      prompt: [
        { role: "system", content: "You are a bot." },
        { role: "user", content: [{ type: "text", text: "Status?" }] },
      ],
      responseFormat: { type: "json", schema },
    });
    expect(result.warnings).toEqual([]);
    expect(result.content).toEqual([{ type: "text", text: '{"ok":true}' }]);
    const [request] = fake.generations();
    if (request?.type !== "chat") throw new Error("expected a chat request");
    expect(request.options.schema).toEqual(schema);
    expect(request.options.json).toBeUndefined();
    expect(request.messages[0]?.content).toMatch(/^You are a bot\.\n\nAnswer with a single JSON value/);
    expect(request.messages[0]?.content).toContain('"properties":{"ok":{"type":"boolean"}}');
  });

  it("falls back to any JSON object when the schema uses what the engine cannot enforce", async () => {
    const fake = fakeModel({ answer: () => ["{}"] });
    const { webslm } = provider(fake);
    const result = await webslm("org/model").doGenerate({
      ...call("Name?"),
      responseFormat: {
        type: "json",
        schema: { type: "object", properties: { name: { type: "string", minLength: 1 } } },
      },
    });
    expect(result.warnings).toEqual([
      expect.objectContaining({ type: "compatibility", feature: "responseFormat", details: expect.stringContaining("minLength") }),
    ]);
    await webslm("org/model").doGenerate({ ...call("Any"), responseFormat: { type: "json" } });
    const [fallback, plain] = fake.generations();
    expect(fallback?.options).toMatchObject({ json: true });
    expect(fallback?.options.schema).toBeUndefined();
    expect(plain?.options).toMatchObject({ json: true });
  });

  it("calls a single forced tool with JSON constrained to its schema", async () => {
    const fake = fakeModel({ answer: () => ['{"city":', '"Paris"}'] });
    const { webslm } = provider(fake);
    const inputSchema = { type: "object", properties: { city: { type: "string" } }, required: ["city"] };
    const tools = [{ type: "function" as const, name: "weather", description: "Current weather", inputSchema }];
    const result = await webslm("org/model").doGenerate({
      ...call("Weather in Paris?"),
      tools,
      toolChoice: { type: "required" },
    });
    expect(result.warnings).toEqual([]);
    expect(result.finishReason).toEqual({ unified: "tool-calls", raw: "stop" });
    expect(result.content).toEqual([
      { type: "tool-call", toolCallId: expect.stringMatching(/^call_/), toolName: "weather", input: '{"city":"Paris"}' },
    ]);
    const [request] = fake.generations();
    if (request?.type !== "chat") throw new Error("expected a chat request");
    expect(request.options.schema).toEqual(inputSchema);
    expect(request.messages[0]?.content).toMatch(/^Call the tool weather: Current weather\./);

    const { stream } = await webslm("org/model").doStream({
      ...call("Weather in Paris?"),
      tools,
      toolChoice: { type: "tool", toolName: "weather" },
    });
    const parts = await collect(stream);
    expect(parts.map((p) => p.type)).toEqual([
      "stream-start",
      "response-metadata",
      "tool-input-start",
      "tool-input-delta",
      "tool-input-end",
      "tool-call",
      "finish",
    ]);
    const finish = parts.at(-1);
    expect(finish?.type === "finish" && finish.finishReason.unified).toBe("tool-calls");
  });

  it("runs a forced tool through generateText", async () => {
    const fake = fakeModel({ answer: () => ['{"city":"Paris"}'] });
    const { webslm } = provider(fake);
    const seen: unknown[] = [];
    const result = await generateText({
      model: webslm("org/model"),
      prompt: "Weather in Paris?",
      tools: {
        weather: tool({
          description: "Current weather",
          inputSchema: jsonSchema<{ city: string }>({
            type: "object",
            properties: { city: { type: "string" } },
            required: ["city"],
          }),
          execute: async (input) => {
            seen.push(input);
            return { celsius: 21 };
          },
        }),
      },
      toolChoice: "required",
    });
    expect(seen).toEqual([{ city: "Paris" }]);
    expect(result.toolResults[0]?.output).toEqual({ celsius: 21 });
  });

  it("reports tools it cannot call as unsupported and answers with text", async () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    const auto = await webslm("org/model").doGenerate({
      ...call("Weather?"),
      tools: [{ type: "function", name: "weather", inputSchema: { type: "object" } }],
    });
    expect(auto.warnings).toEqual([expect.objectContaining({ type: "unsupported", feature: "tools" })]);
    expect(auto.content).toEqual([{ type: "text", text: "Hello there" }]);
    const unenforceable = await webslm("org/model").doGenerate({
      ...call("Weather?"),
      tools: [{ type: "function", name: "weather", inputSchema: { anyOf: [{ type: "string" }, { type: "number" }] } }],
      toolChoice: { type: "required" },
    });
    expect(unenforceable.warnings).toEqual([
      expect.objectContaining({ feature: "tools", details: expect.stringContaining("anyOf") }),
    ]);
    const none = await webslm("org/model").doGenerate({
      ...call("Weather?"),
      tools: [{ type: "function", name: "weather", inputSchema: { type: "object" } }],
      toolChoice: { type: "none" },
    });
    expect(none.warnings).toEqual([]);
    expect(fake.generations().every((r) => r.options.schema === undefined && r.options.json === undefined)).toBe(true);
  });

  it("leaves a cut tool input as text", async () => {
    const fake = fakeModel({ answer: () => ['{"city":"Pa'], finishReason: "length" });
    const { webslm } = provider(fake);
    const result = await webslm("org/model").doGenerate({
      ...call("Weather?"),
      tools: [{ type: "function", name: "weather", inputSchema: { type: "object" } }],
      toolChoice: { type: "required" },
    });
    expect(result.content).toEqual([{ type: "text", text: '{"city":"Pa' }]);
    expect(result.finishReason.unified).toBe("length");
  });
});

describe("prompt conversion", () => {
  it("merges turns of one role, drops old reasoning and writes tool turns as text", async () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    const result = await webslm("org/model").doGenerate({
      prompt: [
        { role: "system", content: "Sys" },
        { role: "user", content: [{ type: "text", text: "A" }] },
        { role: "user", content: [{ type: "file", mediaType: "text/plain", data: { type: "text", text: "B" } }] },
        {
          role: "assistant",
          content: [
            { type: "reasoning", text: "hidden" },
            { type: "text", text: "Let me check." },
            { type: "tool-call", toolCallId: "1", toolName: "weather", input: { city: "Paris" } },
          ],
        },
        {
          role: "tool",
          content: [
            { type: "tool-result", toolCallId: "1", toolName: "weather", output: { type: "json", value: { c: 21 } } },
          ],
        },
      ],
    });
    const [request] = fake.generations();
    if (request?.type !== "chat") throw new Error("expected a chat request");
    expect(request.messages).toEqual([
      { role: "system", content: "Sys" },
      { role: "user", content: "A\n\nB" },
      { role: "assistant", content: 'Let me check.\nCalling weather({"city":"Paris"})' },
      { role: "user", content: 'weather returned: {"c":21}' },
    ]);
    expect(result.warnings).toEqual([expect.objectContaining({ type: "compatibility", feature: "tool messages" })]);
  });

  it("refuses images for a text-only model", async () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    await expect(
      webslm("org/model").doGenerate({
        prompt: [
          {
            role: "user",
            content: [{ type: "file", mediaType: "image/png", data: { type: "data", data: new Uint8Array(4) } }],
          },
        ],
      }),
    ).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    expect(fake.generations()).toEqual([]);
  });

  it("sends image file parts to a vision-language model", async () => {
    const fake = fakeModel({ info: { vision: { images: true, videos: false } } });
    const { webslm } = provider(fake);
    const png = Uint8Array.from([137, 80, 78, 71]);
    await webslm("org/model").doGenerate({
      prompt: [
        {
          role: "user",
          content: [
            { type: "file", mediaType: "image/png", data: { type: "data", data: png } },
            { type: "text", text: "What is this?" },
          ],
        },
        {
          role: "user",
          content: [{ type: "file", mediaType: "image/png", data: { type: "data", data: btoa("\u0001\u0002") } }],
        },
      ],
    });
    const [request] = fake.generations();
    if (request?.type !== "chat") throw new Error("expected a chat request");
    expect(request.messages).toEqual([
      {
        role: "user",
        content: [{ type: "image" }, { type: "text", text: "What is this?" }, { type: "text", text: "\n\n" }, { type: "image" }],
      },
    ]);
    // Node has no image decoder: the files go to the engine as they are.
    expect(JSON.parse(request.media?.meta ?? "[]")).toEqual([
      { kind: "image", encoding: "file", byteLength: 4 },
      { kind: "image", encoding: "file", byteLength: 2 },
    ]);
    expect([...(request.media?.data ?? [])]).toEqual([137, 80, 78, 71, 1, 2]);
  });
});

describe("streamText", () => {
  it("streams text parts and finishes with usage", async () => {
    const fake = fakeModel({ answer: () => ["Hel", "lo", "!"] });
    const { webslm } = provider(fake);
    const result = streamText({ model: webslm("org/model"), prompt: "Hi" });
    const pieces: string[] = [];
    for await (const piece of result.textStream) pieces.push(piece);
    expect(pieces.join("")).toBe("Hello!");
    expect(await result.finishReason).toBe("stop");
    expect((await result.usage).outputTokens).toBe(2);
  });

  it("emits reasoning parts before the text", async () => {
    const fake = fakeModel({ template: "qwen", answer: () => THINKING });
    const { webslm } = provider(fake);
    const { stream } = await webslm("Qwen/Qwen3-0.6B").doStream(call("Hi"));
    const parts = await collect(stream);
    expect(parts.map((p) => p.type)).toEqual([
      "stream-start",
      "response-metadata",
      "reasoning-start",
      "reasoning-delta",
      "reasoning-delta",
      "reasoning-end",
      "text-start",
      "text-delta",
      "text-delta",
      "text-end",
      "finish",
    ]);
    const reasoning = parts.flatMap((p) => (p.type === "reasoning-delta" ? [p.delta] : [])).join("");
    const text = parts.flatMap((p) => (p.type === "text-delta" ? [p.delta] : [])).join("");
    expect(reasoning).toBe("The user says hi.");
    expect(text).toBe("Hello!");
    const finish = parts.at(-1);
    if (finish?.type !== "finish") throw new Error("expected a finish part");
    expect(finish.finishReason).toEqual({ unified: "stop", raw: "stop" });
    expect(finish.usage.inputTokens).toEqual({ total: 3, noCache: 3, cacheRead: 0, cacheWrite: undefined });
  });

  it("stops the generation when the reader cancels", async () => {
    const fake = fakeModel({ answer: () => ["a", "b", "c", "d", "e", "f"], delayMs: 20 });
    const { webslm } = provider(fake);
    const { stream } = await webslm("org/model").doStream(call("Hi"));
    const reader = stream.getReader();
    for (;;) {
      const { value } = await reader.read();
      if (value?.type === "text-delta") break;
    }
    await reader.cancel();
    await vi.waitFor(() => expect(fake.sent.some((r) => r.type === "abort")).toBe(true));
  });

  it("errors with the abort reason when the signal aborts", async () => {
    const fake = fakeModel({ answer: () => ["a", "b", "c", "d", "e", "f"], delayMs: 20 });
    const { webslm } = provider(fake);
    const controller = new AbortController();
    const { stream } = await webslm("org/model").doStream({ ...call("Hi"), abortSignal: controller.signal });
    const reader = stream.getReader();
    for (;;) {
      const { value } = await reader.read();
      if (value?.type === "text-delta") break;
    }
    controller.abort();
    await expect(
      (async () => {
        for (;;) if ((await reader.read()).done) return;
      })(),
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(fake.sent.some((r) => r.type === "abort")).toBe(true);
  });
});

describe("abort", () => {
  it("rejects generateText with an AbortError", async () => {
    const fake = fakeModel({ answer: () => ["a", "b", "c", "d"], delayMs: 20 });
    const { webslm } = provider(fake);
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 30);
    await expect(
      generateText({ model: webslm("org/model"), prompt: "Hi", abortSignal: controller.signal, maxRetries: 0 }),
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(fake.sent.some((r) => r.type === "abort")).toBe(true);
  });

  it("runs calls one after the other", async () => {
    const fake = fakeModel({ answer: () => ["x", "y"], delayMs: 5 });
    const { webslm } = provider(fake);
    const model = webslm("org/model");
    const [a, b] = await Promise.all([model.doGenerate(call("1")), model.doGenerate(call("2"))]);
    expect(a.content).toEqual([{ type: "text", text: "xy" }]);
    expect(b.content).toEqual([{ type: "text", text: "xy" }]);
    const ids = fake.generations().map((r) => r.id);
    expect(ids).toHaveLength(2);
  });
});

describe("loading", () => {
  it("loads once per id and load options, lazily, with progress", async () => {
    const fake = fakeModel();
    const { webslm, loads } = provider(fake);
    const progress: string[] = [];
    const a = webslm("org/model", { onProgress: (p) => progress.push(`a:${p.phase}`) });
    const b = webslm("org/model");
    const c = webslm("org/model", { quant: "q4" });
    expect(loads).toEqual([]);
    expect(a.info).toBeUndefined();
    const info = await b.load({ onProgress: (p) => progress.push(`b:${p.phase}`) });
    expect(info.modelType).toBe("llama");
    expect(a.info?.modelType).toBe("llama");
    await a.doGenerate(call("Hi"));
    expect(loads).toHaveLength(1);
    expect(progress).toEqual(["b:download"]);
    await c.load();
    expect(loads).toHaveLength(2);
    expect(loads[1]?.options.quant).toBe("q4");
  });

  it("passes the provider's load options, overridden by the model's", async () => {
    const fake = fakeModel();
    const loads: LoadModelOptions[] = [];
    const webslm = createWebslm({
      loadOptions: { device: "cpu", quant: "q4", worker: false },
      engine: {
        loadModel: async (_id, options) => {
          loads.push(options);
          return fake.model;
        },
      },
    });
    await webslm("org/model", { quant: "f32" }).load();
    expect(loads[0]).toMatchObject({ device: "cpu", quant: "f32", worker: false });
  });

  it("passes every other setting as a load option, objects keyed by identity", async () => {
    const fake = fakeModel();
    const { webslm, loads } = provider(fake);
    const files = { "adapter_config.json": new Uint8Array(1) };
    // A load option this test does not know about (a LoRA adapter, say).
    const settings = (adapter: unknown) => ({ adapter, think: false, temperature: 0 }) as WebslmModelSettings;
    const adapter = { files };
    await webslm("org/model", settings(adapter)).load();
    await webslm("org/model", settings(adapter)).load(); // the same object: shared
    await webslm("org/model", settings({ files })).load(); // another object: its own load
    await webslm("org/model", settings("user/lora")).load();
    await webslm("org/model", settings("user/lora")).load(); // the same value: shared
    expect(loads).toHaveLength(3);
    expect(loads[0]?.options.signal).toBeInstanceOf(AbortSignal);
    expect(loads[0]?.options).toMatchObject({ adapter });
    expect(loads[0]?.options).not.toHaveProperty("think");
    expect(loads[0]?.options).not.toHaveProperty("temperature");
    expect(loads[2]?.options).toMatchObject({ adapter: "user/lora" });
  });

  it("cancels a load every caller gave up on, and retries later", async () => {
    const fake = fakeModel();
    const { webslm, loads } = provider(fake, 50);
    const model = webslm("org/model");
    const first = new AbortController();
    const second = new AbortController();
    const a = model.load({ signal: first.signal });
    const b = model.load({ signal: second.signal });
    first.abort();
    await expect(a).rejects.toMatchObject({ name: "AbortError" });
    expect(loads[0]?.options.signal?.aborted).toBe(false);
    second.abort();
    await expect(b).rejects.toMatchObject({ name: "AbortError" });
    expect(loads[0]?.options.signal?.aborted).toBe(true);
    await model.load();
    expect(loads).toHaveLength(2);
  });

  it("forgets a failed load", async () => {
    const fake = fakeModel();
    let attempts = 0;
    const webslm = createWebslm({
      engine: {
        loadModel: async () => {
          attempts++;
          if (attempts === 1) throw new Error("offline");
          return fake.model;
        },
      },
    });
    const model = webslm("org/model");
    await expect(generateText({ model, prompt: "Hi", maxRetries: 0 })).rejects.toThrow("offline");
    const result = await generateText({ model, prompt: "Hi" });
    expect(result.text).toBe("Hello there");
  });

  it("unloads, then loads again on the next call", async () => {
    const fake = fakeModel();
    const { webslm, loads } = provider(fake);
    const model = webslm("org/model");
    await model.doGenerate(call("Hi"));
    await webslm.unloadAll();
    expect(fake.sent.some((r) => r.type === "unload")).toBe(true);
    expect(model.info).toBeUndefined();
    await model.load();
    expect(loads).toHaveLength(2);
  });

  it("is an AI SDK provider", () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    expect(webslm.specificationVersion).toBe("v4");
    const model = webslm.languageModel("org/model");
    expect(model.specificationVersion).toBe("v4");
    expect(model.provider).toBe("webslm");
    expect(model.modelId).toBe("org/model");
    expect(webslm.embeddingModel("x").specificationVersion).toBe("v4");
    expect(() => webslm.imageModel("x")).toThrow(/not image models/);
    expect(() => webslm(" ")).toThrow(/repository id/);
  });
});

/** An encoder over a scripted engine: `embed` answers each text with `[length, index]`. */
function fakeEncoder() {
  const { client, sent } = fakeEngine((request, send) => {
    switch (request.type) {
      case "embed": {
        const data = new Float32Array(request.texts.flatMap((t, i) => [t.length, i]));
        const tokens = new Uint32Array(request.texts.map((t) => t.length + 2));
        send({ type: "result", id: request.id, value: { data, dimensions: 2, tokens } });
        break;
      }
      case "unload":
        send({ type: "result", id: request.id, value: true });
        break;
      default:
        send({ type: "error", id: request.id, error: { code: "UNSUPPORTED_TASK", message: request.type } });
    }
  });
  const info: ModelInfo = {
    ...INFO,
    modelType: "bert",
    architecture: "bert",
    hasChatTemplate: false,
    embedding: { dimensions: 2, pooling: ["mean"], normalize: true, maxLength: 256 },
  };
  return { model: new Model(client, 1, info), sent };
}

describe("embedding models", () => {
  it("embed and embedMany, with usage, settings and provider options", async () => {
    const fake = fakeEncoder();
    const { webslm, loads } = provider(fake as unknown as ReturnType<typeof fakeModel>);
    const model = webslm.embeddingModel("org/encoder", { pooling: "cls", maxEmbeddingsPerCall: 2 });
    expect(model.provider).toBe("webslm");
    expect(model.maxEmbeddingsPerCall).toBe(2);

    const one = await embed({ model, value: "hello" });
    expect(one.embedding).toEqual([5, 0]);
    expect(one.usage.tokens).toBe(7);

    const many = await embedMany({
      model,
      values: ["a", "bb", "ccc"],
      providerOptions: { webslm: { normalize: false } },
    });
    // Split into calls of at most two texts.
    expect(many.embeddings).toEqual([[1, 0], [2, 1], [3, 0]]);
    expect(many.usage.tokens).toBe(3 + 4 + 5);
    const requests = fake.sent.filter((r): r is Extract<Request, { type: "embed" }> => r.type === "embed");
    expect(requests.map((r) => r.texts)).toEqual([["hello"], ["a", "bb"], ["ccc"]]);
    expect(requests[0]!.options).toEqual({ pooling: "cls" });
    expect(requests[1]!.options).toEqual({ pooling: "cls", normalize: false });
    // One load, shared; the call settings are not load options.
    expect(loads).toHaveLength(1);
    expect(loads[0]!.options).not.toHaveProperty("pooling");
    expect(loads[0]!.options).not.toHaveProperty("maxEmbeddingsPerCall");
  });

  it("warns about dimensions it cannot change", async () => {
    const fake = fakeEncoder();
    const { webslm } = provider(fake as unknown as ReturnType<typeof fakeModel>);
    const result = await webslm.embeddingModel("org/encoder").doEmbed({ values: ["x"], dimensions: 8 });
    expect(result.warnings).toEqual([expect.objectContaining({ type: "unsupported", feature: "dimensions" })]);
  });

  it("refuses a language model", async () => {
    const fake = fakeModel();
    const { webslm } = provider(fake);
    await expect(webslm.embeddingModel("org/chat").doEmbed({ values: ["x"] })).rejects.toMatchObject({
      code: "UNSUPPORTED_TASK",
    });
  });
});
