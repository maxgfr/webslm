import { useCallback, useMemo } from "react";
import {
  DEFAULT_MODEL,
  load,
  WebslmError,
  type Answer,
  type AskOptions,
  type Chat,
  type ChatOptions,
  type ChatTurnOptions,
  type LLM,
  type LoadProgress,
  type ModelSource,
  type PromptOptions,
  type TextStream,
} from "webslm";

import { useLoad, type ModelStatus, type UseModelOptions } from "./use-load.js";

/** `ask` of {@link useLLM}: resolves once the model is loaded and has answered. */
export interface UseLLMAsk {
  (prompt: string, options: AskOptions & { readonly withReasoning: true }): Promise<Answer>;
  (prompt: string, options?: AskOptions & { readonly withReasoning?: false }): Promise<string>;
  (prompt: string, options?: AskOptions): Promise<string | Answer>;
}

export interface UseLLMResult {
  /** The loaded model, once `status` is `"ready"`. */
  readonly llm: LLM | undefined;
  readonly status: ModelStatus;
  /** Latest progress event of the current load. */
  readonly progress: LoadProgress | undefined;
  readonly error: WebslmError | undefined;
  /** Answers a single prompt. Callable during the load: it waits for the model. */
  readonly ask: UseLLMAsk;
  /** Streams the answer to a single prompt. Callable during the load: it waits for the model. */
  readonly stream: (prompt: string, options?: PromptOptions) => TextStream;
  /**
   * Starts a conversation that remembers its turns. Callable during the load:
   * turns wait for the model. A new function comes with each new model, so
   * `useMemo(() => chat(), [chat])` keeps one conversation per model.
   */
  readonly chat: (options?: ChatOptions) => Chat;
}

/** A stream whose generation starts once `open` resolves. */
function deferStream(open: Promise<TextStream>): TextStream {
  let inner: TextStream | undefined;
  let stopped = false;
  const ready = open.then((stream) => {
    inner = stream;
    if (stopped) stream.stop();
    return stream;
  });
  const text = ready.then((s) => s.text);
  const reasoning = ready.then((s) => s.reasoning);
  // Iterating is enough: unread promises must not report unhandled rejections.
  text.catch(() => {});
  reasoning.catch(() => {});
  return {
    text,
    reasoning,
    stop() {
      stopped = true;
      inner?.stop();
    },
    async *[Symbol.asyncIterator]() {
      yield* await ready;
    },
  };
}

/** A conversation whose turns start once the model is loaded (looked up on first use). */
function deferChat(getLLM: () => Promise<LLM>, options: ChatOptions): Chat {
  let inner: Chat | undefined;
  let ready: Promise<Chat> | undefined;
  let resetEarly = false;
  const open = (): Promise<Chat> => {
    ready ??= getLLM().then((llm) => {
      inner = llm.chat(options);
      if (resetEarly) inner.reset();
      return inner;
    });
    return ready;
  };
  const send = (content: string, turn?: ChatTurnOptions) => open().then((chat) => chat.send(content, turn));
  return {
    get system() {
      return options.system;
    },
    get history() {
      return inner?.history ?? (resetEarly ? [] : (options.messages ?? []));
    },
    send: send as Chat["send"],
    stream: (content, turn) => deferStream(open().then((chat) => chat.stream(content, turn))),
    reset() {
      if (inner === undefined) resetEarly = true;
      else inner.reset();
    },
    dispose: async () => {
      if (ready !== undefined) await ready.then((chat) => chat.dispose(), () => {});
    },
  };
}

/**
 * Loads a model with the simple API (`load` from webslm) and gives
 * `ask`, `stream` and `chat` functions that can be called right away: they
 * wait for the load. The model defaults to `DEFAULT_MODEL`; pass `null` to
 * load nothing. It is unloaded when the source or a load option changes and
 * on unmount.
 *
 * ```tsx
 * function Haiku() {
 *   const { ask, status, progress } = useLLM();
 *   const [text, setText] = useState("");
 *   return (
 *     <>
 *       <button onClick={async () => setText(await ask("Write a haiku about the sea"))}>Ask</button>
 *       {status === "loading" && <progress value={progress?.overallLoadedBytes} max={progress?.overallTotalBytes} />}
 *       <p>{text}</p>
 *     </>
 *   );
 * }
 * ```
 */
export function useLLM(
  model: string | ModelSource | null = DEFAULT_MODEL,
  options: UseModelOptions = {},
): UseLLMResult {
  const { loadId, value, status, progress, error, pending } = useLoad(model, options, load);

  // The model being loaded (or loaded) when a call is made.
  const current = useCallback(
    (): Promise<LLM> =>
      pending.current ?? Promise.reject(new WebslmError("INVALID_STATE", "no model is loaded or loading")),
    [pending],
  );

  const ask = useCallback(
    (prompt: string, askOptions?: AskOptions) => current().then((llm) => llm.ask(prompt, askOptions)),
    [current],
  ) as UseLLMAsk;
  const stream = useCallback(
    (prompt: string, streamOptions?: PromptOptions) =>
      deferStream(current().then((llm) => llm.stream(prompt, streamOptions))),
    [current],
  );
  // A new function per load, so memoized conversations follow the model.
  const chat = useMemo(() => {
    void loadId;
    return (chatOptions: ChatOptions = {}) => deferChat(current, chatOptions);
  }, [current, loadId]);

  return { llm: value, status, progress, error, ask, stream, chat };
}
