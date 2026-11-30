/** Generation controls of the TypeScript API, against a scripted engine. */

import { describe, expect, it } from "vitest";

import { EngineHandle, loadModel, Model, Session } from "../src/models.js";
import type { GeneratedToken } from "../src/types.js";
import { fakeEngine, INFO, summary } from "./fake-engine.js";

describe("generation controls", () => {
  it("sends every control to the engine", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "chat") send({ type: "result", id: request.id, value: summary("", "stop") });
    });
    const model = new Model(client, 1, INFO);
    const schema = { type: "object", properties: { a: { type: "string" } } };
    await model.chat([{ role: "user", content: "hi" }], {
      presencePenalty: 0.5,
      frequencyPenalty: 0.25,
      stopTokens: [7],
      logprobs: 3,
      schema,
      thinkingBudget: 64,
      loopDetection: true,
      contextShift: { keep: 4 },
      templateKwargs: { enable_thinking: true },
    }).result;
    await model.chat([{ role: "user", content: "hi" }], { logprobs: true, json: true }).result;
    await model.chat([{ role: "user", content: "hi" }], { logprobs: false }).result;
    expect(sent[0]).toMatchObject({
      options: {
        presencePenalty: 0.5,
        frequencyPenalty: 0.25,
        stopTokenIds: [7],
        logprobs: 3,
        schema,
        thinkingBudget: 64,
        loopDetection: true,
        contextShift: { keep: 4 },
        templateKwargs: { enable_thinking: true },
      },
    });
    expect(sent[1]).toMatchObject({ options: { logprobs: 0, json: true } });
    expect(sent[2]).toMatchObject({ options: {} });
    expect("logprobs" in (sent[2] as { options: object }).options).toBe(false);
  });

  it("passes token details and prefill progress to the callbacks", async () => {
    const { client } = fakeEngine((request, send) => {
      if (request.type !== "chat") return;
      send({ type: "prefill", id: request.id, done: 128, total: 300 });
      send({ type: "prefill", id: request.id, done: 299, total: 300 });
      send({ type: "delta", id: request.id, text: "a", token: 5, logprob: -0.5, topLogprobs: [[5, -0.5], [6, -1]] });
      send({ type: "delta", id: request.id, text: "b", token: 9, forced: true });
      send({ type: "result", id: request.id, value: summary("ab", "stop") });
    });
    const model = new Model(client, 1, INFO);
    const tokens: GeneratedToken[] = [];
    const prefill: number[] = [];
    const stream = model.chat([{ role: "user", content: "hi" }], {
      logprobs: 1,
      onToken: (t) => {
        tokens.push(t);
      },
      onPrefill: (p) => prefill.push(p.done),
    });
    for await (const delta of stream) void delta;
    expect(prefill).toEqual([128, 299]);
    expect(tokens).toEqual([
      { id: 5, text: "a", forced: false, logprob: -0.5, topLogprobs: [{ id: 5, logprob: -0.5 }, { id: 6, logprob: -1 }] },
      { id: 9, text: "b", forced: true },
    ]);
  });

  it("onToken returning false ends the output at that token", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      if (request.type === "chat") {
        // The engine runs ahead of the page: two more tokens arrive before
        // it hears of the abort.
        for (const [i, text] of ["a", "b", "c", "d"].entries()) {
          send({ type: "delta", id: request.id, text, token: i });
        }
      }
      if (request.type === "abort") {
        send({
          type: "result",
          id: request.target,
          value: { ...summary("abcd", "aborted"), tokens: [0, 1, 2, 3], generatedTokens: 4 },
        });
      }
    });
    const model = new Model(client, 1, INFO);
    const stream = model.chat([{ role: "user", content: "hi" }], {
      onToken: (t) => t.text !== "b",
    });
    let text = "";
    for await (const delta of stream) text += delta;
    expect(text).toBe("ab");
    const result = await stream.result;
    expect(result).toMatchObject({ text: "ab", tokens: [0, 1], generatedTokens: 2, finishReason: "aborted" });
    expect(sent.some((m) => m.type === "abort")).toBe(true);
  });

  it("forks sessions, scores continuations and shifts the context", async () => {
    const { client, sent } = fakeEngine((request, send) => {
      const reply = (value: unknown) => send({ type: "result", id: request.id, value });
      switch (request.type) {
        case "createSession":
          return reply(1);
        case "forkSession":
          return reply(2);
        case "scoreContinuations":
          return reply(request.continuations.map((c) => Float32Array.from(c, () => -1)));
        case "shiftContext":
          return reply(6);
        default:
      }
    });
    const model = new Model(client, 1, INFO);
    const session = await model.session();
    const scores = await session.scoreContinuations([1, 2, 3], [[4, 5], [6]]);
    expect(scores.map((s) => Array.from(s))).toEqual([[-1, -1], [-1]]);
    expect(session.length).toBe(3);
    const fork = await session.fork();
    expect(fork).toBeInstanceOf(Session);
    expect(fork.length).toBe(3);
    await fork.shiftContext(2, 4);
    expect(fork.length).toBe(6);
    expect(sent.find((m) => m.type === "scoreContinuations")).toMatchObject({
      session: 1,
      prefix: Uint32Array.from([1, 2, 3]),
      continuations: [[4, 5], [6]],
    });
    expect(sent.find((m) => m.type === "forkSession")).toMatchObject({ session: 1 });
    expect(sent.find((m) => m.type === "shiftContext")).toMatchObject({ session: 2, keep: 2, drop: 4 });
  });
});

describe("shared engines", () => {
  it("loads several models into one engine and keeps it until terminate()", async () => {
    let next = 1;
    const { client, sent, terminated } = fakeEngine((request, send) => {
      if (request.type === "load") send({ type: "result", id: request.id, value: { model: next++, info: INFO } });
      if (request.type === "unload") send({ type: "result", id: request.id, value: true });
    });
    const engine = new EngineHandle(client);
    const files = { "config.json": new Uint8Array() };
    const a = await loadModel({ files }, { engine });
    const b = await loadModel({ files }, { engine });
    expect(sent.filter((m) => m.type === "load")).toHaveLength(2);
    await a.unload();
    expect(terminated()).toBe(false);
    await b.unload();
    expect(terminated()).toBe(false);
    await engine.terminate();
    expect(terminated()).toBe(true);
    await expect(loadModel({ files }, { engine: {} as EngineHandle })).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
  });
});
