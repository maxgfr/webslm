import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Chat, ChatOptions, LLM, TextStream } from "webslm";

const { load } = vi.hoisted(() => ({ load: vi.fn() }));

vi.mock("webslm", async (importOriginal) => {
  const actual = await importOriginal<typeof import("webslm")>();
  return { ...actual, load };
});

import { DEFAULT_MODEL, WebslmError } from "webslm";
import { useLLM } from "../src/index.js";

function textStream(pieces: string[]): TextStream {
  return {
    text: Promise.resolve(pieces.join("")),
    reasoning: Promise.resolve(""),
    stop: vi.fn(),
    async *[Symbol.asyncIterator]() {
      yield* pieces;
    },
  };
}

/** An LLM whose answers echo the prompt. */
function fakeLLM() {
  const chats: ChatOptions[] = [];
  const llm = {
    ask: vi.fn(async (prompt: string) => `answer to ${prompt}`),
    stream: vi.fn((prompt: string) => textStream(["answer", ` to ${prompt}`])),
    chat: vi.fn((options: ChatOptions = {}) => {
      chats.push(options);
      const history: { role: string; content: string }[] = [...(options.messages ?? [])];
      const chat = {
        system: options.system,
        get history() {
          return history;
        },
        send: vi.fn(async (content: string) => {
          history.push({ role: "user", content }, { role: "assistant", content: `re: ${content}` });
          return `re: ${content}`;
        }),
        stream: vi.fn((content: string) => textStream([`re: ${content}`])),
        reset: vi.fn(() => history.splice(0)),
        dispose: vi.fn(async () => {}),
      };
      return chat as unknown as Chat;
    }),
    unload: vi.fn(async () => {}),
  };
  return { llm: llm as unknown as LLM & typeof llm, chats };
}

/** A load that finishes when `resolve` is called. */
function pendingLoad() {
  let resolve: (llm: LLM) => void = () => {};
  const promise = new Promise<LLM>((r) => (resolve = r));
  return { promise, resolve };
}

beforeEach(() => {
  load.mockReset();
});
afterEach(() => {
  cleanup();
});

describe("useLLM", () => {
  it("loads DEFAULT_MODEL by default and unloads on unmount", async () => {
    const { llm } = fakeLLM();
    load.mockResolvedValue(llm);
    const { result, unmount } = renderHook(() => useLLM(undefined, { quant: "q4" }));
    expect(result.current.status).toBe("loading");
    await waitFor(() => expect(result.current.status).toBe("ready"));
    expect(load).toHaveBeenCalledWith(DEFAULT_MODEL, expect.objectContaining({ quant: "q4" }));
    expect(result.current.llm).toBe(llm);
    unmount();
    expect(llm.unload).toHaveBeenCalledOnce();
  });

  it("ask and stream wait for the load", async () => {
    const { llm } = fakeLLM();
    const loading = pendingLoad();
    load.mockReturnValue(loading.promise);
    const { result } = renderHook(() => useLLM("org/m"));
    const answer = result.current.ask("hi", { maxTokens: 4 });
    const streamed = result.current.stream("yo");
    const pieces: string[] = [];
    const reading = (async () => {
      for await (const text of streamed) pieces.push(text);
    })();
    await act(async () => loading.resolve(llm));
    expect(await answer).toBe("answer to hi");
    expect(llm.ask).toHaveBeenCalledWith("hi", { maxTokens: 4 });
    await reading;
    expect(pieces).toEqual(["answer", " to yo"]);
    expect(await streamed.text).toBe("answer to yo");
  });

  it("chat works before the load ends and a new function comes with a new model", async () => {
    const first = fakeLLM();
    const second = fakeLLM();
    const loading = pendingLoad();
    load.mockReturnValueOnce(loading.promise).mockResolvedValueOnce(second.llm);
    const { result, rerender } = renderHook(({ model }) => useLLM(model), {
      initialProps: { model: "org/a" },
    });
    const chat = result.current.chat({ system: "Be brief." });
    expect(chat.system).toBe("Be brief.");
    expect(chat.history).toEqual([]);
    const sent = chat.send("Ana");
    await act(async () => loading.resolve(first.llm));
    expect(await sent).toBe("re: Ana");
    expect(first.chats).toEqual([{ system: "Be brief." }]);
    expect(chat.history).toHaveLength(2);
    chat.reset();
    expect(chat.history).toEqual([]);

    const before = result.current.chat;
    rerender({ model: "org/b" });
    await waitFor(() => expect(result.current.llm).toBe(second.llm));
    expect(result.current.chat).not.toBe(before);
    expect(first.llm.unload).toHaveBeenCalledOnce();
  });

  it("reports load errors to the status and to waiting calls", async () => {
    load.mockRejectedValue(new WebslmError("UNSUPPORTED_MODEL", "nope"));
    const { result } = renderHook(() => useLLM("org/bad"));
    const answer = result.current.ask("hi");
    await expect(answer).rejects.toMatchObject({ code: "UNSUPPORTED_MODEL" });
    await waitFor(() => expect(result.current.status).toBe("error"));
    expect(result.current.error?.code).toBe("UNSUPPORTED_MODEL");
  });

  it("loads nothing for null", async () => {
    const { result } = renderHook(() => useLLM(null));
    expect(result.current.status).toBe("idle");
    expect(load).not.toHaveBeenCalled();
    await expect(result.current.ask("hi")).rejects.toMatchObject({ code: "INVALID_STATE" });
  });
});
