import { resolveObjectURL } from "node:buffer";

import { afterEach, describe, expect, it, vi } from "vitest";

import { browserWorkerChannel, EngineClient, type ChannelHandlers } from "../src/client.js";
import { WebslmError } from "../src/errors.js";
import { Model, normalizeSource, resolveDevice } from "../src/models.js";
import { fakeEngine, INFO, summary } from "./fake-engine.js";

describe("EngineClient", () => {
  it("tells the channel when requests are pending, so an idle Node worker lets the process exit", async () => {
    const busy: boolean[] = [];
    let handlers: ChannelHandlers | undefined;
    const client = EngineClient.fromChannel((h) => {
      handlers = h;
      return {
        post: (message) => {
          if (message.type === "tokenize") {
            setTimeout(() => h.message({ type: "result", id: message.id, value: new Uint32Array() }), 0);
          }
        },
        terminate: async () => {},
        setBusy: (value) => busy.push(value),
      };
    });
    const model = new Model(client, 1, INFO);
    await Promise.all([model.tokenize("a"), model.tokenize("b")]);
    expect(busy).toEqual([true, false]);
    const pending = model.tokenize("c");
    expect(busy).toEqual([true, false, true]);
    await pending;
    expect(busy).toEqual([true, false, true, false]);
    void model.tokenize("d").catch(() => {});
    handlers?.fatal(new WebslmError("WORKER", "gone"));
    expect(busy).toEqual([true, false, true, false, true, false]);
  });

  it("is idle again when a request cannot be sent", async () => {
    const busy: boolean[] = [];
    const client = EngineClient.fromChannel(() => ({
      post: () => {
        throw new Error("could not be cloned");
      },
      terminate: async () => {},
      setBusy: (value) => busy.push(value),
    }));
    await expect(new Model(client, 1, INFO).tokenize("a")).rejects.toThrow("could not be cloned");
    expect(busy).toEqual([true, false]);
  });

  it("routes results, errors and progress by request id", async () => {
    const { client } = fakeEngine((request, send) => {
      if (request.type === "load") {
        send({
          type: "progress",
          id: request.id,
          progress: { phase: "load", loadedBytes: 1, totalBytes: 2, overallLoadedBytes: 1, overallTotalBytes: 2 },
        });
        send({ type: "result", id: request.id, value: { model: 7, info: INFO } });
      } else {
        send({ type: "error", id: request.id, error: { code: "NO_CHAT_TEMPLATE", message: "none" } });
      }
    });
    const progress: number[] = [];
    const loaded = await client.request<{ model: number }>(
      { type: "load", source: { kind: "fetch" }, options: { quant: "q8" } },
      { onProgress: (p) => progress.push(p.loadedBytes) },
    );
    expect(loaded.model).toBe(7);
    expect(progress).toEqual([1]);
    const error = await client
      .request({ type: "renderChat", model: 7, messages: [], templateKwargs: {} })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(WebslmError);
    expect(error).toMatchObject({ code: "NO_CHAT_TEMPLATE", message: "none" });
  });

  it("serves reads of a fetch source and transfers copies", async () => {
    const reads: [string, readonly [number, number] | undefined][] = [];
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "load") {
        send({ type: "read", id: request.id, readId: 1, path: "config.json" });
        send({ type: "read", id: request.id, readId: 2, path: "w.safetensors", start: 2, end: 4 });
        send({ type: "read", id: request.id, readId: 3, path: "missing.json" });
        setTimeout(() => send({ type: "result", id: request.id, value: { model: 1, info: INFO } }), 20);
      }
    });
    const data = new Uint8Array([1, 2, 3, 4, 5]);
    await client.request(
      { type: "load", source: { kind: "fetch" }, options: { quant: "q8" } },
      {
        onRead: async (path, range) => {
          reads.push([path, range]);
          if (path === "missing.json") return null;
          return range === undefined ? data : data.subarray(range[0], range[1]);
        },
      },
    );
    expect(reads).toEqual([
      ["config.json", undefined],
      ["w.safetensors", [2, 4]],
      ["missing.json", undefined],
    ]);
    const results = sent.filter((m) => m.type === "readResult");
    expect(results.map((m) => [m.readId, m.bytes === null ? null : Array.from(m.bytes ?? [])])).toEqual([
      [1, [1, 2, 3, 4, 5]],
      [2, [3, 4]],
      [3, null],
    ]);
    // The caller's buffer is intact (a copy was sent).
    expect(data.byteLength).toBe(5);
  });

  it("leaves the pages of a Node Buffer to the caller", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "load") {
        send({ type: "read", id: request.id, readId: 1, path: "config.json" });
        setTimeout(() => send({ type: "result", id: request.id, value: { model: 1, info: INFO } }), 20);
      }
    });
    const file = Buffer.alloc(64, 7);
    await client.request(
      { type: "load", source: { kind: "fetch" }, options: { quant: "q8" } },
      { onRead: async () => file.subarray(0, 8) },
    );
    const result = sent.find((m) => m.type === "readResult");
    expect(result?.bytes?.length).toBe(8);
    // What is transferred is a copy of these 8 bytes, not the caller's memory.
    expect(result?.bytes?.buffer).not.toBe(file.buffer);
    expect(result?.bytes?.buffer.byteLength).toBe(8);
  });

  it("sends abort when the signal fires and fails everything when the worker dies", async () => {
    const { client, sent, handlers } = fakeEngine(() => {});
    const controller = new AbortController();
    const pending = client.request({ type: "createSession", model: 1 }, { signal: controller.signal });
    controller.abort();
    expect(sent.at(-1)).toMatchObject({ type: "abort", target: 1 });
    handlers().fatal(new WebslmError("WORKER", "crashed"));
    await expect(pending).rejects.toMatchObject({ code: "WORKER" });
    await expect(client.request({ type: "createSession", model: 1 })).rejects.toMatchObject({
      code: "WORKER",
    });
  });
});

describe("Model streaming", () => {
  it("streams deltas and resolves the summary", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "chat") {
        for (const [i, text] of ["Hel", "", "lo"].entries()) {
          send({ type: "delta", id: request.id, text, token: i });
        }
        send({ type: "result", id: request.id, value: summary("Hello", "stop") });
      }
    });
    const model = new Model(client, 3, INFO);
    const stream = model.chat([{ role: "user", content: "hi" }], {
      maxTokens: 4,
      temperature: 0,
      templateKwargs: { enable_thinking: false },
    });
    const deltas: string[] = [];
    for await (const delta of stream) deltas.push(delta);
    expect(deltas).toEqual(["Hel", "lo"]);
    const result = await stream.result;
    expect(result).toMatchObject({ text: "Hello", finishReason: "stop", tokensPerSecond: 10 });
    expect(result).not.toHaveProperty("length");
    expect(sent[0]).toMatchObject({
      type: "chat",
      model: 3,
      messages: [{ role: "user", content: "hi" }],
      options: { maxTokens: 4, temperature: 0, templateKwargs: { enable_thinking: false } },
    });
    expect(sent[0]).not.toHaveProperty("session");
  });

  it("stops the engine when the consumer breaks out", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "chat") {
        send({ type: "delta", id: request.id, text: "a", token: 0 });
        send({ type: "delta", id: request.id, text: "b", token: 1 });
      }
      if (request.type === "abort") {
        send({ type: "result", id: request.target, value: summary("ab", "aborted") });
      }
    });
    const model = new Model(client, 1, INFO);
    const stream = model.chat([{ role: "user", content: "hi" }]);
    for await (const delta of stream) {
      expect(delta).toBe("a");
      break;
    }
    expect((await stream.result).finishReason).toBe("aborted");
    expect(sent.some((m) => m.type === "abort")).toBe(true);
  });

  it("ends normally when stopped before the request is sent", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "abort") {
        send({ type: "result", id: request.target, value: summary("", "aborted") });
      }
    });
    const model = new Model(client, 1, INFO);
    const stopped = model.chat([{ role: "user", content: "hi" }]);
    stopped.stop();
    expect((await stopped.result).finishReason).toBe("aborted");
    const signal = AbortSignal.abort();
    const aborted = model.chat([{ role: "user", content: "hi" }], { signal });
    for await (const delta of aborted) expect.unreachable(delta);
    expect((await aborted.result).finishReason).toBe("aborted");
    expect(sent.map((m) => m.type)).toEqual(["chat", "abort", "chat", "abort"]);
  });

  it("generate() wraps a string prompt as a user message, or completes raw text", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "chat" || request.type === "generate") {
        send({ type: "delta", id: request.id, text: "ok", token: 0 });
        send({ type: "result", id: request.id, value: summary("ok", "stop") });
      }
    });
    const model = new Model(client, 1, INFO);
    const onDelta: string[] = [];
    expect(await model.generate("hi", { onDelta: (d) => onDelta.push(d) })).toBe("ok");
    expect(onDelta).toEqual(["ok"]);
    expect(await model.generate("raw text", { raw: true })).toBe("ok");
    expect(sent.map((m) => m.type)).toEqual(["chat", "generate"]);
    expect(sent[1]).toMatchObject({ prompt: "raw text" });
  });

  it("surfaces engine errors through the iterator and the result", async () => {
    const { client } = fakeEngine((request, send) => {
      if (request.type === "chat") {
        send({ type: "error", id: request.id, error: { code: "BUSY", message: "busy" } });
      }
    });
    const stream = new Model(client, 1, INFO).chat([{ role: "user", content: "hi" }]);
    await expect(
      (async () => {
        for await (const delta of stream) void delta;
      })(),
    ).rejects.toMatchObject({ code: "BUSY" });
    await expect(stream.result).rejects.toMatchObject({ code: "BUSY" });
  });
});

describe("Session", () => {
  it("scores, steps and tracks the cache length", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      switch (request.type) {
        case "createSession":
          send({ type: "result", id: request.id, value: 5 });
          break;
        case "score":
        case "step": {
          const positions = request.type === "score" ? request.ids.length : 1;
          send({
            type: "result",
            id: request.id,
            value: {
              logits: new Float32Array(positions * 8),
              hidden: { 1: new Float32Array(positions * 4) },
              positions,
              vocabSize: 8,
              hiddenSize: 4,
              length: request.type === "score" ? 3 : 4,
            },
          });
          break;
        }
        case "truncate":
          send({ type: "result", id: request.id, value: request.length });
          break;
        case "reset":
        case "disposeSession":
          send({ type: "result", id: request.id, value: 0 });
          break;
        default:
          break;
      }
    });
    const model = new Model(client, 1, INFO);
    const session = await model.session();
    expect(session.length).toBe(0);
    const scored = await session.score([1, 2, 3], { logits: "all", hiddenStates: [1] });
    expect(scored.logits?.length).toBe(24);
    expect(scored.hidden[1]?.length).toBe(12);
    expect(session.length).toBe(3);
    await session.step(4, { logits: true });
    expect(session.length).toBe(4);
    await session.truncate(2);
    expect(session.length).toBe(2);
    await session.reset();
    expect(session.length).toBe(0);
    await session.dispose();
    const score = sent.find((m) => m.type === "score");
    expect(score).toMatchObject({ session: 5, options: { logits: "all", hiddenStates: [1] } });
    expect(score?.type === "score" && score.ids).toEqual(new Uint32Array([1, 2, 3]));
  });

  it("unload frees the model and stops the worker", async () => {
    const engine = fakeEngine((request, send) => {
      send({ type: "result", id: request.id, value: true });
    });
    const model = new Model(engine.client, 1, INFO);
    await model.unload();
    expect(engine.sent.map((m) => m.type)).toEqual(["unload"]);
    expect(engine.terminated()).toBe(true);
    await expect(model.reset()).rejects.toMatchObject({ code: "DISPOSED" });
  });
});

describe("sources and devices", () => {
  it("turns a string into a hub source", () => {
    expect(normalizeSource("org/m")).toEqual({ kind: "hub", repo: "org/m" });
    expect(normalizeSource("org/m", "v1")).toEqual({ kind: "hub", repo: "org/m", revision: "v1" });
    expect(normalizeSource({ hub: "org/m", hubUrl: "https://mirror" }, "v1")).toEqual({
      kind: "hub",
      repo: "org/m",
      revision: "v1",
      hubUrl: "https://mirror",
    });
  });

  it("checks files and fetch sources", () => {
    const files = { "config.json": new Uint8Array(1), "model.safetensors": new Blob([]) };
    expect(normalizeSource({ files })).toEqual({ kind: "files", files });
    const fetchFile = async () => null;
    expect(normalizeSource({ fetch: fetchFile })).toEqual({ kind: "fetch", fetch: fetchFile });
    expect(() => normalizeSource({ files: { "model.safetensors": new Uint8Array(1) } })).toThrow(/config\.json/);
    expect(() => normalizeSource({ files: { "config.json": "text" as unknown as Blob } })).toThrow(WebslmError);
    expect(() => normalizeSource({ hub: "a/b", files: {} } as never)).toThrow(/exactly one/);
    expect(() => normalizeSource("  ")).toThrow(/empty/);
  });

  it("checks GGUF sources", () => {
    expect(normalizeSource({ hub: "org/m-GGUF", file: "m-Q8_0.gguf" })).toEqual({
      kind: "hub",
      repo: "org/m-GGUF",
      file: "m-Q8_0.gguf",
    });
    // A GGUF file carries its configuration: no config.json needed.
    const files = { "m.gguf": new Uint8Array(4) };
    expect(normalizeSource({ files })).toEqual({ kind: "files", files });
    expect(normalizeSource({ files, file: "m.gguf" })).toEqual({ kind: "files", files, file: "m.gguf" });
    expect(() => normalizeSource({ files, file: "other.gguf" })).toThrow(/other\.gguf/);
    expect(() => normalizeSource({ hub: "org/m", file: "model.safetensors" })).toThrow(/\.gguf/);
    const fetchFile = async () => null;
    expect(normalizeSource({ fetch: fetchFile, file: "m.gguf" })).toEqual({
      kind: "fetch",
      fetch: fetchFile,
      file: "m.gguf",
    });
  });

  it("resolves devices", () => {
    expect(resolveDevice(undefined)).toBe("auto");
    expect(resolveDevice("auto")).toBe("auto");
    expect(resolveDevice("cpu")).toBe("cpu");
    expect(resolveDevice("webgpu")).toBe("webgpu");
    expect(() => resolveDevice("tpu" as "cpu")).toThrow(WebslmError);
  });
});

describe("browser worker", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  const handlers: ChannelHandlers = { message: () => {}, fatal: () => {} };

  /** A `Worker` whose constructor throws `refuse(url)`, as browsers do for cross-origin scripts. */
  function stubWorker(refuse: (url: URL | string) => Error | undefined) {
    const started: { url: URL | string; options: WorkerOptions }[] = [];
    class FakeWorker {
      constructor(url: URL | string, options: WorkerOptions) {
        const error = refuse(url);
        if (error !== undefined) throw error;
        started.push({ url, options });
      }
      addEventListener() {}
      postMessage() {}
      terminate() {}
    }
    vi.stubGlobal("Worker", FakeWorker);
    return started;
  }

  it("starts the worker script next to the module", async () => {
    const started = stubWorker(() => undefined);
    const channel = browserWorkerChannel()(handlers);
    expect(String(started[0]?.url)).toBe(new URL("../src/worker.js", import.meta.url).href);
    expect(started[0]?.options).toEqual({ type: "module", name: "webslm" });
    await channel.terminate();
  });

  it("imports a cross-origin worker script (a CDN) from a same-origin blob: worker", async () => {
    const started = stubWorker((url) => {
      if (typeof url === "string" && url.startsWith("blob:")) return undefined;
      return Object.assign(new Error("cannot be accessed from origin"), { name: "SecurityError" });
    });
    const channel = browserWorkerChannel()(handlers);
    const url = String(started[0]?.url);
    expect(url).toMatch(/^blob:/);
    expect(started[0]?.options).toEqual({ type: "module", name: "webslm" });
    const script = new URL("../src/worker.js", import.meta.url).href;
    expect(await resolveObjectURL(url)?.text()).toBe(`import ${JSON.stringify(script)};\n`);
    await channel.terminate();
    expect(resolveObjectURL(url)).toBeUndefined();
  });

  it("reports other failures as WORKER errors", () => {
    stubWorker(() => new TypeError("workers are disabled"));
    expect(() => browserWorkerChannel()(handlers)).toThrow(
      expect.objectContaining({ code: "WORKER", message: expect.stringContaining("workers are disabled") }),
    );
  });
});
