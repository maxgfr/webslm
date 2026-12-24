import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatMessage, ChatStream, GenerationResult, Model } from "webslm";

const { loadModel, searchModels } = vi.hoisted(() => ({
  loadModel: vi.fn(),
  searchModels: vi.fn(),
}));

vi.mock("webslm", async (importOriginal) => {
  const actual = await importOriginal<typeof import("webslm")>();
  return { ...actual, loadModel, searchModels };
});

import { WebslmError } from "webslm";
import { useChat, useEmbeddings, useModel, useModelSearch, useTranscription } from "../src/index.js";

const RESULT: GenerationResult = {
  text: "",
  tokens: [],
  finishReason: "stop",
  promptTokens: 1,
  reusedTokens: 0,
  generatedTokens: 2,
  droppedTokens: 0,
  speculativePasses: 0,
  draftedTokens: 0,
  acceptedTokens: 0,
  timeToFirstTokenMs: 5,
  tokensPerSecond: 20,
};

/** A stream that yields `deltas` when `release()` is called, one per call. */
function controllableStream(deltas: string[]) {
  let resolveResult: (r: GenerationResult) => void = () => {};
  const result = new Promise<GenerationResult>((resolve) => {
    resolveResult = resolve;
  });
  const waiters: (() => void)[] = [];
  let index = 0;
  let stopped = false;
  const stream: ChatStream = {
    result,
    stop: () => {
      stopped = true;
      waiters.splice(0).forEach((w) => w());
      resolveResult({ ...RESULT, finishReason: "aborted" });
    },
    async *[Symbol.asyncIterator]() {
      while (index < deltas.length && !stopped) {
        await new Promise<void>((resolve) => waiters.push(resolve));
        if (stopped) return;
        yield deltas[index++]!;
      }
      resolveResult({ ...RESULT, text: deltas.join("") });
    },
  };
  return {
    stream,
    release: () => waiters.shift()?.(),
  };
}

function fakeModel(chat: (messages: readonly ChatMessage[]) => ChatStream) {
  return {
    chat: vi.fn(chat),
    unload: vi.fn(async () => {}),
  } as unknown as Model & { chat: ReturnType<typeof vi.fn>; unload: ReturnType<typeof vi.fn> };
}

beforeEach(() => {
  loadModel.mockReset();
  searchModels.mockReset();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("useModel", () => {
  it("loads, reports progress and unloads on unmount", async () => {
    const model = fakeModel(() => controllableStream([]).stream);
    loadModel.mockImplementation(async (_source, options: { onProgress: (p: unknown) => void }) => {
      options.onProgress({ phase: "download", loadedBytes: 5, totalBytes: 10, overallLoadedBytes: 5, overallTotalBytes: 10 });
      return model;
    });
    const onProgress = vi.fn();
    const { result, unmount } = renderHook(() =>
      useModel("org/m", { quant: "q4", onProgress }),
    );
    expect(result.current.status).toBe("loading");
    await waitFor(() => expect(result.current.status).toBe("ready"));
    expect(result.current.model).toBe(model);
    expect(result.current.progress?.loadedBytes).toBe(5);
    expect(onProgress).toHaveBeenCalledOnce();
    expect(loadModel).toHaveBeenCalledWith("org/m", expect.objectContaining({ quant: "q4" }));
    unmount();
    expect(model.unload).toHaveBeenCalledOnce();
  });

  it("stays idle without a source and reports errors", async () => {
    const { result, rerender } = renderHook(({ source }: { source: string | null }) => useModel(source), {
      initialProps: { source: null as string | null },
    });
    expect(result.current.status).toBe("idle");
    expect(loadModel).not.toHaveBeenCalled();
    loadModel.mockRejectedValue(new WebslmError("UNSUPPORTED_MODEL", "nope"));
    rerender({ source: "org/bad" });
    await waitFor(() => expect(result.current.status).toBe("error"));
    expect(result.current.error?.code).toBe("UNSUPPORTED_MODEL");
  });

  it("unloads the previous model when the source changes", async () => {
    const first = fakeModel(() => controllableStream([]).stream);
    const second = fakeModel(() => controllableStream([]).stream);
    loadModel.mockResolvedValueOnce(first).mockResolvedValueOnce(second);
    const { result, rerender } = renderHook(({ source }) => useModel(source), {
      initialProps: { source: "org/a" },
    });
    await waitFor(() => expect(result.current.model).toBe(first));
    rerender({ source: "org/b" });
    await waitFor(() => expect(result.current.model).toBe(second));
    expect(first.unload).toHaveBeenCalledOnce();
    expect(second.unload).not.toHaveBeenCalled();
  });

  it("loads again when another GGUF file of the repository is named", async () => {
    const first = fakeModel(() => controllableStream([]).stream);
    const second = fakeModel(() => controllableStream([]).stream);
    loadModel.mockResolvedValueOnce(first).mockResolvedValueOnce(second);
    const { result, rerender } = renderHook(({ file }) => useModel({ hub: "org/a", file }), {
      initialProps: { file: "a-Q4_K_M.gguf" },
    });
    await waitFor(() => expect(result.current.model).toBe(first));
    rerender({ file: "a-Q8_0.gguf" });
    await waitFor(() => expect(result.current.model).toBe(second));
    expect(first.unload).toHaveBeenCalledOnce();
  });
});

describe("useEmbeddings", () => {
  it("embeds once the encoder is loaded, waiting for the load", async () => {
    const vectors = [new Float32Array([1, 0]), new Float32Array([0, 1])];
    const embed = vi.fn(async () => ({ vectors, data: new Float32Array([1, 0, 0, 1]), dimensions: 2, tokens: [3, 4] }));
    let finish: (m: unknown) => void = () => {};
    const model = { embed, unload: vi.fn(async () => {}) };
    loadModel.mockImplementation(() => new Promise((resolve) => (finish = resolve)));
    const { result, unmount } = renderHook(() => useEmbeddings("org/encoder"));
    expect(result.current.status).toBe("loading");
    // Called during the load: answered once it ends.
    const early = result.current.embed(["a", "b"], { normalize: false });
    finish(model);
    await expect(early).resolves.toMatchObject({ dimensions: 2, tokens: [3, 4] });
    expect(embed).toHaveBeenCalledWith(["a", "b"], { normalize: false });
    await waitFor(() => expect(result.current.status).toBe("ready"));
    unmount();
    expect(model.unload).toHaveBeenCalledOnce();
  });

  it("rejects without a source", async () => {
    const { result } = renderHook(() => useEmbeddings(null));
    await expect(result.current.embed("x")).rejects.toMatchObject({ code: "INVALID_STATE" });
  });
});

describe("useTranscription", () => {
  it("transcribes once the model is loaded, waiting for the load", async () => {
    const transcription = { text: "Hello.", language: "en", duration: 1, segments: [], tokens: 3 };
    const transcribe = vi.fn(async () => transcription);
    let finish: (m: unknown) => void = () => {};
    const model = { transcribe, unload: vi.fn(async () => {}) };
    loadModel.mockImplementation(() => new Promise((resolve) => (finish = resolve)));
    const { result, unmount } = renderHook(() => useTranscription("openai/whisper-tiny"));
    expect(result.current.status).toBe("loading");
    const audio = new Float32Array(16);
    const early = result.current.transcribe(audio, { language: "en" });
    finish(model);
    await expect(early).resolves.toEqual(transcription);
    expect(transcribe).toHaveBeenCalledWith(audio, { language: "en" });
    await waitFor(() => expect(result.current.status).toBe("ready"));
    unmount();
    expect(model.unload).toHaveBeenCalledOnce();
  });

  it("rejects without a source", async () => {
    const { result } = renderHook(() => useTranscription(null));
    await expect(result.current.transcribe(new Float32Array(1))).rejects.toMatchObject({ code: "INVALID_STATE" });
  });
});

describe("useChat", () => {
  it("streams an answer and appends it to the conversation", async () => {
    const control = controllableStream(["Hel", "lo"]);
    const model = fakeModel(() => control.stream);
    const onFinish = vi.fn();
    const { result } = renderHook(() =>
      useChat(model, { system: "Be brief.", maxTokens: 8, onFinish }),
    );
    act(() => result.current.send("Hi"));
    expect(result.current.isGenerating).toBe(true);
    expect(result.current.messages).toEqual([{ role: "user", content: "Hi" }]);
    expect(model.chat).toHaveBeenCalledWith(
      [
        { role: "system", content: "Be brief." },
        { role: "user", content: "Hi" },
      ],
      { maxTokens: 8 },
    );
    await act(async () => control.release());
    await waitFor(() => expect(result.current.streamingText).toBe("Hel"));
    await act(async () => control.release());
    await waitFor(() => expect(result.current.isGenerating).toBe(false));
    expect(result.current.messages).toEqual([
      { role: "user", content: "Hi" },
      { role: "assistant", content: "Hello" },
    ]);
    expect(result.current.streamingText).toBe("");
    expect(result.current.lastResult?.tokensPerSecond).toBe(20);
    expect(onFinish).toHaveBeenCalledWith({ role: "assistant", content: "Hello" }, expect.anything());
  });

  it("keeps a message's images in `media` and its text in `content`", async () => {
    const control = controllableStream(["A cat"]);
    const model = fakeModel(() => control.stream);
    const { result } = renderHook(() => useChat(model));
    const media = [{ type: "image", image: "https://example.com/cat.png" }] as const;
    act(() => result.current.send("What is this?", media));
    const user = { role: "user", content: "What is this?", media };
    expect(result.current.messages).toEqual([user]);
    expect(model.chat).toHaveBeenCalledWith([user], {});
    await act(async () => control.release());
    await waitFor(() => expect(result.current.isGenerating).toBe(false));
    const contents: string[] = result.current.messages.map((m) => m.content);
    expect(contents).toEqual(["What is this?", "A cat"]);
  });

  it("stops and keeps the partial answer; clear starts over", async () => {
    const control = controllableStream(["a", "b", "c"]);
    const model = fakeModel(() => control.stream);
    const { result } = renderHook(() => useChat(model));
    act(() => result.current.send("go"));
    await act(async () => control.release());
    await waitFor(() => expect(result.current.streamingText).toBe("a"));
    act(() => result.current.stop());
    await waitFor(() => expect(result.current.isGenerating).toBe(false));
    expect(result.current.messages.at(-1)).toEqual({ role: "assistant", content: "a" });
    expect(result.current.lastResult?.finishReason).toBe("aborted");
    act(() => result.current.clear());
    expect(result.current.messages).toEqual([]);
  });

  it("does nothing without a model", () => {
    const { result } = renderHook(() => useChat(undefined));
    act(() => result.current.send("hi"));
    expect(result.current.messages).toEqual([]);
    expect(result.current.isGenerating).toBe(false);
  });
});

describe("useModelSearch", () => {
  it("debounces the query and returns results", async () => {
    vi.useFakeTimers();
    searchModels.mockResolvedValue([{ repo: "Qwen/Qwen3-0.6B", supported: true, gated: false }]);
    const { result, rerender } = renderHook(({ query }) => useModelSearch(query, { maxParams: 1e9 }), {
      initialProps: { query: "q" },
    });
    expect(result.current.status).toBe("idle");
    rerender({ query: "qw" });
    rerender({ query: "qwen" });
    expect(result.current.status).toBe("searching");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    expect(searchModels).toHaveBeenCalledOnce();
    expect(searchModels).toHaveBeenCalledWith("qwen", expect.objectContaining({ maxParams: 1e9 }));
    expect(result.current.status).toBe("done");
    expect(result.current.results.map((r) => r.repo)).toEqual(["Qwen/Qwen3-0.6B"]);
  });

  it("reports errors", async () => {
    searchModels.mockRejectedValue(new WebslmError("NETWORK", "offline"));
    const { result } = renderHook(() => useModelSearch("smollm", { debounceMs: 0 }));
    await waitFor(() => expect(result.current.status).toBe("error"));
    expect(result.current.error?.code).toBe("NETWORK");
  });
});
