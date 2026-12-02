import { useCallback, useEffect, useRef, useState } from "react";
import {
  WebslmError,
  type ChatMessage,
  type ChatStream,
  type GenerateOptions,
  type GenerationResult,
  type MediaPart,
  type Model,
} from "webslm";

export interface UseChatOptions extends Omit<GenerateOptions, "signal"> {
  /** System prompt prepended to every request (not shown in `messages`). */
  readonly system?: string;
  /** Messages to start with. */
  readonly initialMessages?: readonly ChatMessage[];
  /** Called when an answer is complete (or stopped). */
  readonly onFinish?: (message: ChatMessage, result: GenerationResult) => void;
  readonly onError?: (error: WebslmError) => void;
}

export interface UseChatResult {
  /** The conversation so far, without the answer being streamed. */
  readonly messages: readonly ChatMessage[];
  /**
   * Sends a user message and streams the answer. Ignored while generating.
   * `media` sends images and videos with it to vision-language models (kept
   * in the message's `media`).
   */
  send(content: string, media?: readonly MediaPart[]): void;
  /** Stops the current answer; the text so far is kept as the assistant message. */
  stop(): void;
  /** Starts a new conversation. */
  clear(): void;
  /** Replaces the conversation (e.g. to edit or retry). */
  setMessages(messages: readonly ChatMessage[]): void;
  readonly isGenerating: boolean;
  /** The answer being generated. */
  readonly streamingText: string;
  /** Summary of the last answer: timing, token counts, finish reason. */
  readonly lastResult: GenerationResult | undefined;
  readonly error: WebslmError | undefined;
}

/**
 * A chat over a loaded model: keeps the messages, streams answers and
 * reuses the model's cache across turns.
 *
 * ```tsx
 * const { messages, send, stop, isGenerating, streamingText } = useChat(model, { maxTokens: 256 });
 * ```
 */
export function useChat(model: Model | undefined, options: UseChatOptions = {}): UseChatResult {
  const [messages, setMessagesState] = useState<readonly ChatMessage[]>(options.initialMessages ?? []);
  const [streamingText, setStreamingText] = useState("");
  const [isGenerating, setGenerating] = useState(false);
  const [lastResult, setLastResult] = useState<GenerationResult | undefined>();
  const [error, setError] = useState<WebslmError | undefined>();
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const streamRef = useRef<ChatStream | undefined>(undefined);
  const generationRef = useRef(0);

  const stop = useCallback(() => {
    streamRef.current?.stop();
  }, []);

  // A new model starts a new conversation; unmounting stops the answer.
  useEffect(() => {
    return () => {
      generationRef.current++;
      streamRef.current?.stop();
      streamRef.current = undefined;
      setGenerating(false);
      setStreamingText("");
    };
  }, [model]);

  const send = useCallback(
    (content: string, media?: readonly MediaPart[]) => {
      if (model === undefined || streamRef.current !== undefined) return;
      const { system, initialMessages, onFinish, onError, ...generate } = optionsRef.current;
      void initialMessages;
      const user: ChatMessage =
        media === undefined || media.length === 0 ? { role: "user", content } : { role: "user", content, media };
      const history = [...messagesRef.current, user];
      messagesRef.current = history;
      setMessagesState(history);
      setStreamingText("");
      setError(undefined);
      setGenerating(true);
      const generation = ++generationRef.current;
      const request = system === undefined ? history : [{ role: "system", content: system }, ...history];
      let stream: ChatStream;
      try {
        stream = model.chat(request, generate);
      } catch (e) {
        const typed = e instanceof WebslmError ? e : new WebslmError("ENGINE", String(e));
        setError(typed);
        setGenerating(false);
        onError?.(typed);
        return;
      }
      streamRef.current = stream;
      void (async () => {
        let text = "";
        try {
          for await (const delta of stream) {
            if (generation !== generationRef.current) return;
            text += delta;
            setStreamingText(text);
          }
          const result = await stream.result;
          if (generation !== generationRef.current) return;
          const answer: ChatMessage = { role: "assistant", content: text };
          const next = [...messagesRef.current, answer];
          messagesRef.current = next;
          setMessagesState(next);
          setLastResult(result);
          onFinish?.(answer, result);
        } catch (e) {
          if (generation !== generationRef.current) return;
          const typed = e instanceof WebslmError ? e : new WebslmError("ENGINE", String(e));
          setError(typed);
          optionsRef.current.onError?.(typed);
        } finally {
          if (generation === generationRef.current) {
            streamRef.current = undefined;
            setStreamingText("");
            setGenerating(false);
          }
        }
      })();
    },
    [model],
  );

  const clear = useCallback(() => {
    generationRef.current++;
    streamRef.current?.stop();
    streamRef.current = undefined;
    messagesRef.current = [];
    setMessagesState([]);
    setStreamingText("");
    setGenerating(false);
    setLastResult(undefined);
    setError(undefined);
  }, []);

  const setMessages = useCallback((next: readonly ChatMessage[]) => {
    messagesRef.current = next;
    setMessagesState(next);
  }, []);

  return { messages, send, stop, clear, setMessages, isGenerating, streamingText, lastResult, error };
}
