import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Request } from "../src/protocol.js";
import type { ModelInfo } from "../src/types.js";
import { fakeEngine, INFO, summary } from "./fake-engine.js";

const { loadModel } = vi.hoisted(() => ({ loadModel: vi.fn() }));
vi.mock("../src/models.js", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/models.js")>()),
  loadModel,
}));

import { Model } from "../src/models.js";
import { ask, DEFAULT_MODEL, load, splitReasoning, stream, unloadAll } from "../src/simple.js";

type Generation = Extract<Request, { type: "chat" | "generate" }>;

interface FakeOptions {
  /** Pieces of the answer to each generation request. */
  readonly answer?: (request: Generation) => readonly string[];
  readonly info?: Partial<ModelInfo>;
  /**
   * `"plain"`: ignores `enable_thinking`; `"qwen"`: Qwen3-like switch;
   * `"prefill"`: opens `<think>` in the prompt; `"opens"`: opens it when
   * `enable_thinking` is true.
   */
  readonly template?: "plain" | "qwen" | "prefill" | "opens";
  /** Milliseconds between pieces (0: all at once). */
  readonly delayMs?: number;
  /**
   * Send only this many pieces, then wait for an abort: a generation that
   * is stopped deterministically, without racing timers.
   */
  readonly holdAfter?: number;
}

/** A Model over a scripted engine, with every request it received. */
function fakeModel(options: FakeOptions = {}) {
  const aborted = new Set<number>();
  const finished = new Set<number>();
  let nextSession = 1;
  const { client, sent } = fakeEngine((request, send) => {
    switch (request.type) {
      case "renderChat": {
        const off = request.templateKwargs.enable_thinking === false;
        const head = "<|im_start|>assistant\n";
        const value =
          options.template === "qwen" && off
            ? `${head}<think>\n\n</think>\n\n`
            : options.template === "prefill" ||
                (options.template === "opens" && request.templateKwargs.enable_thinking === true)
              ? `${head}<think>\n`
              : head;
        send({ type: "result", id: request.id, value });
        break;
      }
      case "chat":
      case "generate": {
        const pieces = options.answer?.(request) ?? ["Hello", " there"];
        const finish = (reason: "stop" | "aborted") => {
          if (finished.has(request.id)) return;
          finished.add(request.id);
          send({ type: "result", id: request.id, value: summary(pieces.join(""), reason) });
        };
        if (options.holdAfter !== undefined) {
          pieces
            .slice(0, options.holdAfter)
            .forEach((text, i) => send({ type: "delta", id: request.id, text, token: i }));
          break;
        }
        const delay = options.delayMs ?? 0;
        if (delay === 0) {
          pieces.forEach((text, i) => send({ type: "delta", id: request.id, text, token: i }));
          finish("stop");
          break;
        }
        pieces.forEach((text, i) => {
          setTimeout(() => {
            if (aborted.has(request.id) || finished.has(request.id)) return;
            send({ type: "delta", id: request.id, text, token: i });
            if (i === pieces.length - 1) finish("stop");
          }, delay * (i + 1));
        });
        break;
      }
      case "abort":
        aborted.add(request.target);
        if (!finished.has(request.target)) {
          finished.add(request.target);
          send({ type: "result", id: request.target, value: summary("", "aborted") });
        }
        break;
      case "createSession":
        send({ type: "result", id: request.id, value: nextSession++ });
        break;
      case "disposeSession":
      case "unload":
      case "reset":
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

const THINKING = ["<think>", "\nThe user", " says hi.", "\n", "</", "think>", "\n\n", "Hello", "!"];

beforeEach(() => {
  loadModel.mockReset();
});

afterEach(async () => {
  await unloadAll();
});

describe("splitReasoning", () => {
  it("keeps text without a reasoning block as is", () => {
    expect(splitReasoning("Hello!")).toEqual({ text: "Hello!", reasoning: "", open: false });
    expect(splitReasoning("<b>bold</b>")).toEqual({ text: "<b>bold</b>", reasoning: "", open: false });
    expect(splitReasoning("")).toEqual({ text: "", reasoning: "", open: false });
  });

  it("separates a leading <think> block and trims around it", () => {
    expect(splitReasoning("<think>\nStep 1.\nStep 2.\n</think>\n\nThe answer.")).toEqual({
      text: "The answer.",
      reasoning: "Step 1.\nStep 2.",
      open: false,
    });
    expect(splitReasoning("  <think></think>\n\nHi")).toEqual({ text: "Hi", reasoning: "", open: false });
  });

  it("reports an unclosed block", () => {
    expect(splitReasoning("<think>\nStill thinking")).toEqual({
      text: "",
      reasoning: "Still thinking",
      open: true,
    });
  });

  it("handles outputs that start inside a block the prompt opened", () => {
    // Qwen3.5 and LFM3 prompts end with `<think>` when thinking is on.
    expect(splitReasoning("Step 1.\n</think>\n\nThe answer.")).toEqual({
      text: "The answer.",
      reasoning: "Step 1.",
      open: false,
    });
    expect(splitReasoning("Still thinking", true)).toEqual({ text: "", reasoning: "Still thinking", open: true });
    expect(splitReasoning("Plain answer", false)).toEqual({ text: "Plain answer", reasoning: "", open: false });
  });
});

describe("load", () => {
  it("defaults to DEFAULT_MODEL and passes the options through", async () => {
    const { model } = fakeModel();
    loadModel.mockResolvedValue(model);
    const llm = await load();
    expect(loadModel).toHaveBeenCalledWith(DEFAULT_MODEL, {});
    expect(llm.model).toBe(model);
    expect(llm.info.modelType).toBe("llama");
    const onProgress = () => {};
    await load("org/m", { quant: "q4", onProgress });
    expect(loadModel).toHaveBeenLastCalledWith("org/m", { quant: "q4", onProgress });
  });
});

describe("LLM.ask and LLM.stream", () => {
  it("uses the defaults: 512 tokens, temperature 0.7, the chat template", async () => {
    const { model, generations } = fakeModel();
    loadModel.mockResolvedValue(model);
    const llm = await load();
    expect(await llm.ask("Hi")).toBe("Hello there");
    const [request] = generations();
    expect(request).toMatchObject({
      type: "chat",
      messages: [{ role: "user", content: "Hi" }],
      options: { maxTokens: 512, temperature: 0.7 },
    });
    expect(request?.options).not.toHaveProperty("templateKwargs");
    expect(request).not.toHaveProperty("session");
  });

  it("takes the temperature from generation_config.json, unless the call sets one", async () => {
    const { model, generations } = fakeModel({ info: { generationConfig: { doSample: true, temperature: 0.6 } } });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    await llm.ask("a");
    await llm.ask("b", { temperature: 0, maxTokens: 8, seed: 3, stop: ["\n"] });
    expect(generations()[0]?.options).toMatchObject({ temperature: 0.6 });
    expect(generations()[1]?.options).toMatchObject({ temperature: 0, maxTokens: 8, seed: 3, stop: ["\n"] });
  });

  it("uses the model card's sampling for curated models", async () => {
    const { model, generations } = fakeModel({
      template: "qwen",
      info: { repo: "Qwen/Qwen3-0.6B", generationConfig: { doSample: true, temperature: 0.6 } },
    });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    await llm.ask("a", { think: false });
    await llm.ask("b");
    await llm.ask("c", { temperature: 0.2 });
    expect(generations()[0]?.options).toMatchObject({ temperature: 0.7, topK: 20, topP: 0.8 });
    expect(generations()[1]?.options).toMatchObject({ temperature: 0.6, topK: 20, topP: 0.95 });
    expect(generations()[2]?.options).toMatchObject({ temperature: 0.2, topK: 20 });
  });

  it("sends the system prompt, and raw text to a checkpoint without a chat template", async () => {
    const { model, generations } = fakeModel();
    loadModel.mockResolvedValue(model);
    await (await load()).ask("Hi", { system: "Be brief." });
    expect(generations()[0]).toMatchObject({
      messages: [
        { role: "system", content: "Be brief." },
        { role: "user", content: "Hi" },
      ],
    });

    const raw = fakeModel({ info: { hasChatTemplate: false } });
    loadModel.mockResolvedValue(raw.model);
    await (await load()).ask("Once upon a time");
    expect(raw.generations()[0]).toMatchObject({ type: "generate", prompt: "Once upon a time" });
  });

  it("maps `think` to enable_thinking only when the template reads it", async () => {
    const qwen = fakeModel({ template: "qwen" });
    loadModel.mockResolvedValue(qwen.model);
    const llm = await load();
    await llm.ask("a", { think: false });
    await llm.ask("b", { think: true });
    await llm.ask("c");
    expect(qwen.generations().map((r) => r.options.templateKwargs)).toEqual([
      { enable_thinking: false },
      { enable_thinking: true },
      undefined,
    ]);

    const plain = fakeModel({ template: "plain" });
    loadModel.mockResolvedValue(plain.model);
    await (await load()).ask("a", { think: false });
    expect(plain.generations()[0]?.options).not.toHaveProperty("templateKwargs");
  });

  it("separates the reasoning asked for with a template variable", async () => {
    const { model } = fakeModel({ template: "opens", answer: () => ["work", "</think>\n\n", "Paris"] });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    expect(await llm.ask("Hi", { think: true })).toBe("Paris");
    const options = { templateKwargs: { enable_thinking: true }, withReasoning: true } as const;
    expect(await llm.ask("Hi", options)).toEqual({ text: "Paris", reasoning: "work" });
    // `think` wins over the variable, as it does in the prompt.
    expect(await llm.ask("Hi", { ...options, think: false })).toEqual({
      text: "work</think>\n\nParis",
      reasoning: "",
    });
  });

  it("returns the answer without the reasoning, and the reasoning on request", async () => {
    const { model } = fakeModel({ template: "qwen", answer: () => THINKING });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    expect(await llm.ask("Hi")).toBe("Hello!");
    expect(await llm.ask("Hi", { withReasoning: true })).toEqual({
      text: "Hello!",
      reasoning: "The user says hi.",
    });

    const pieces: string[] = [];
    const thoughts: string[] = [];
    const answer = llm.stream("Hi", { onReasoning: (t) => thoughts.push(t) });
    for await (const text of answer) pieces.push(text);
    expect(pieces).toEqual(["Hello", "!"]);
    expect(thoughts.join("")).toBe("The user says hi.");
    expect(await answer.text).toBe("Hello!");
    expect(await answer.reasoning).toBe("The user says hi.");
  });

  it("detects a reasoning block opened by the template", async () => {
    const { model } = fakeModel({ template: "prefill", answer: () => ["Let me see.", "</think>", "\n\n", "42"] });
    loadModel.mockResolvedValue(model);
    expect(await (await load()).ask("?", { withReasoning: true })).toEqual({ text: "42", reasoning: "Let me see." });
  });

  it("streams pieces, calls onToken, and stop() keeps the text so far", async () => {
    const { model, sent } = fakeModel({ delayMs: 5, answer: () => ["a", "b", "c", "d", "e", "f"] });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    const tokens: string[] = [];
    const answer = llm.stream("Hi", { onToken: (t) => tokens.push(t) });
    const seen: string[] = [];
    for await (const text of answer) {
      seen.push(text);
      if (seen.length === 2) answer.stop();
    }
    expect(seen.slice(0, 2)).toEqual(["a", "b"]);
    expect(seen.length).toBeLessThan(6);
    expect(await answer.text).toBe(seen.join(""));
    expect(tokens).toEqual(seen);
    expect(sent.some((r) => r.type === "abort")).toBe(true);

    // Leaving the loop stops the generation too.
    const held = fakeModel({ holdAfter: 1, answer: () => ["a", "b", "c"] });
    loadModel.mockResolvedValue(held.model);
    const second = (await load()).stream("Hi");
    for await (const text of second) {
      expect(text).toBe("a");
      break;
    }
    expect(await second.text).toBe("a");
  });

  it("rejects with ABORTED when the caller's signal fires", async () => {
    const { model } = fakeModel({ delayMs: 5, answer: () => ["a", "b", "c", "d"] });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    const controller = new AbortController();
    const pending = llm.ask("Hi", { signal: controller.signal, onToken: () => controller.abort() });
    await expect(pending).rejects.toMatchObject({ code: "ABORTED" });

    const aborted = new AbortController();
    aborted.abort();
    await expect(llm.ask("Hi", { signal: aborted.signal })).rejects.toMatchObject({ code: "ABORTED" });
  });

  it("rejects with the error a callback throws", async () => {
    const { model } = fakeModel({ delayMs: 2, answer: () => ["a", "b", "c"] });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    const boom = new Error("boom");
    await expect(
      llm.ask("Hi", {
        onToken: () => {
          throw boom;
        },
      }),
    ).rejects.toBe(boom);
  });

  it("runs concurrent calls one after the other", async () => {
    const order: string[] = [];
    const { model } = fakeModel({
      delayMs: 3,
      answer: (request) => {
        const prompt = request.type === "chat" ? request.messages.at(-1)?.content : request.prompt;
        order.push(`start ${prompt}`);
        return [`${prompt}1`, `${prompt}2`];
      },
    });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    const [x, y] = await Promise.all([llm.ask("x"), llm.ask("y")]);
    expect([x, y]).toEqual(["x1x2", "y1y2"]);
    expect(order).toEqual(["start x", "start y"]);
  });

  it("rejects a non-string prompt", async () => {
    const { model } = fakeModel();
    loadModel.mockResolvedValue(model);
    const llm = await load();
    await expect(llm.ask(42 as unknown as string)).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
  });
});

describe("LLM.chat", () => {
  it("keeps images in the history's `media`, the text in `content`", async () => {
    const { model, generations } = fakeModel({ info: { vision: { images: true, videos: false } } });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    const chat = llm.chat();
    const image = { data: Uint8Array.from([1, 2, 3]), width: 1, height: 1, channels: 3 as const };
    await chat.send("What is this?", { images: [image] });
    await chat.send("And now?");
    expect(chat.history[0]).toEqual({ role: "user", content: "What is this?", media: [{ type: "image", image }] });
    expect(typeof chat.history[1]?.content).toBe("string");
    const second = generations()[1];
    expect(second).toMatchObject({
      type: "chat",
      messages: [
        { role: "user", content: [{ type: "image" }, { type: "text", text: "What is this?" }] },
        { role: "assistant" },
        { role: "user", content: "And now?" },
      ],
    });
  });

  it("remembers the turns, without their reasoning, in its own session", async () => {
    let turn = 0;
    const { model, sent, generations } = fakeModel({
      template: "qwen",
      answer: () => (turn++ === 0 ? THINKING : ["Ana", "."]),
    });
    loadModel.mockResolvedValue(model);
    const llm = await load();
    const chat = llm.chat({ system: "Be brief.", defaults: { maxTokens: 64 } });
    expect(await chat.send("My name is Ana.")).toBe("Hello!");
    const second = chat.stream("What is my name?");
    const pieces: string[] = [];
    for await (const text of second) pieces.push(text);
    expect(pieces.join("")).toBe("Ana.");

    expect(chat.history).toEqual([
      { role: "user", content: "My name is Ana." },
      { role: "assistant", content: "Hello!" },
      { role: "user", content: "What is my name?" },
      { role: "assistant", content: "Ana." },
    ]);
    const requests = generations();
    expect(requests[1]).toMatchObject({
      type: "chat",
      session: 1,
      options: { maxTokens: 64 },
      messages: [
        { role: "system", content: "Be brief." },
        { role: "user", content: "My name is Ana." },
        { role: "assistant", content: "Hello!" },
        { role: "user", content: "What is my name?" },
      ],
    });
    expect(sent.filter((r) => r.type === "createSession")).toHaveLength(1);

    chat.reset();
    expect(chat.history).toEqual([]);
    expect(chat.system).toBe("Be brief.");

    await chat.dispose();
    expect(sent.some((r) => r.type === "disposeSession")).toBe(true);
    await expect(chat.send("Hi")).rejects.toMatchObject({ code: "DISPOSED" });
  });

  it("queues turns so each one sees the previous answer", async () => {
    let turn = 0;
    const { model, generations } = fakeModel({ delayMs: 2, answer: () => [`answer ${++turn}`] });
    loadModel.mockResolvedValue(model);
    const chat = (await load()).chat({ messages: [{ role: "user", content: "earlier" }, { role: "assistant", content: "ok" }] });
    await Promise.all([chat.send("one"), chat.send("two")]);
    expect(generations()[1]?.type === "chat" && generations()[1]).toMatchObject({
      messages: [
        { role: "user", content: "earlier" },
        { role: "assistant", content: "ok" },
        { role: "user", content: "one" },
        { role: "assistant", content: "answer 1" },
        { role: "user", content: "two" },
      ],
    });
    expect(chat.history).toHaveLength(6);
  });

  it("records a stopped turn with the text so far", async () => {
    const { model } = fakeModel({ holdAfter: 1, answer: () => ["a", "b", "c", "d"] });
    loadModel.mockResolvedValue(model);
    const chat = (await load()).chat();
    for await (const text of chat.stream("Hi")) {
      expect(text).toBe("a");
      break;
    }
    // The turn is recorded once the stopped generation has ended.
    await vi.waitFor(() => expect(chat.history).toEqual([
      { role: "user", content: "Hi" },
      { role: "assistant", content: "a" },
    ]));
  });
});

describe("module-level ask and stream", () => {
  it("loads each model once, even for concurrent calls, and unloadAll frees them", async () => {
    const first = fakeModel();
    loadModel.mockResolvedValue(first.model);
    const answers = await Promise.all([ask("a"), ask("b"), ask("c", { model: DEFAULT_MODEL })]);
    expect(answers).toEqual(["Hello there", "Hello there", "Hello there"]);
    expect(loadModel).toHaveBeenCalledTimes(1);
    expect(loadModel).toHaveBeenCalledWith(DEFAULT_MODEL);

    const other = fakeModel({ answer: () => ["other"] });
    loadModel.mockResolvedValue(other.model);
    const pieces: string[] = [];
    for await (const text of stream("x", { model: "org/other" })) pieces.push(text);
    expect(pieces).toEqual(["other"]);
    expect(await ask("y", { model: "org/other" })).toBe("other");
    expect(loadModel).toHaveBeenCalledTimes(2);

    await unloadAll();
    expect(first.sent.some((r) => r.type === "unload")).toBe(true);
    expect(other.sent.some((r) => r.type === "unload")).toBe(true);

    const reloaded = fakeModel({ answer: () => ["again"] });
    loadModel.mockResolvedValue(reloaded.model);
    expect(await ask("z")).toBe("again");
    expect(loadModel).toHaveBeenCalledTimes(3);
  });

  it("retries a load that failed", async () => {
    loadModel.mockRejectedValueOnce(Object.assign(new Error("offline"), { code: "NETWORK" }));
    await expect(ask("a", { model: "org/flaky" })).rejects.toMatchObject({ code: "NETWORK" });
    const { model } = fakeModel();
    loadModel.mockResolvedValue(model);
    expect(await ask("a", { model: "org/flaky" })).toBe("Hello there");
    expect(loadModel).toHaveBeenCalledTimes(2);
  });

  it("keys `files` sources by identity", async () => {
    const { model } = fakeModel();
    loadModel.mockResolvedValue(model);
    const files = { files: { "config.json": new Uint8Array() } };
    await ask("a", { model: files });
    await ask("b", { model: files });
    expect(loadModel).toHaveBeenCalledTimes(1);
  });

  it("loads another file of the same repository as another model", async () => {
    const small = fakeModel({ answer: () => ["small"] });
    const large = fakeModel({ answer: () => ["large"] });
    loadModel.mockResolvedValueOnce(small.model).mockResolvedValueOnce(large.model);
    expect(await ask("a", { model: { hub: "org/gguf", file: "model-q4.gguf" } })).toBe("small");
    expect(await ask("a", { model: { hub: "org/gguf", file: "model-q8.gguf" } })).toBe("large");
    expect(await ask("a", { model: { hub: "org/gguf", file: "model-q4.gguf" } })).toBe("small");
    expect(loadModel).toHaveBeenCalledTimes(2);
  });

  it("a stopped stream ends quietly while its model loads", async () => {
    const { model, generations } = fakeModel();
    let release: (m: Model) => void = () => {};
    loadModel.mockReturnValue(new Promise<Model>((resolve) => (release = resolve)));
    const answer = stream("Hi", { model: "org/slow" });
    answer.stop();
    release(model);
    expect(await answer.text).toBe("");
    expect(generations()).toHaveLength(0);
  });
});
