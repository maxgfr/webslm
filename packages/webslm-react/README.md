# webslm-react

React hooks for [webslm](https://www.npmjs.com/package/webslm): run a small language model in the browser, ask it, chat with it, embed texts with an encoder and search the Hugging Face Hub, from components.

```sh
npm install webslm webslm-react
```

```tsx
import { useLLM } from "webslm-react";

const { ask } = useLLM(); // loads webslm's DEFAULT_MODEL
<button onClick={async () => alert(await ask("Write a haiku about the sea"))}>Ask</button>;
```

Peer dependencies: `react` 18 or later and `webslm`. See the webslm README for the bundler settings (Vite: `optimizeDeps.exclude: ["webslm"]` and `worker.format: "es"`). The hooks load models in effects, so server rendering (Next.js and others) never starts one; in the Next.js App Router, use them from client components (`"use client"`). Guide: <https://github.com/maxgfr/webslm/blob/main/docs/nextjs.md>.

## useLLM

```tsx
import { useState } from "react";
import { useLLM } from "webslm-react";

export function Story() {
  const { stream, status, progress, error } = useLLM("HuggingFaceTB/SmolLM2-360M-Instruct");
  const [text, setText] = useState("");

  async function tell() {
    setText("");
    for await (const piece of stream("Tell me a short story")) setText((t) => t + piece);
  }

  if (status === "error") return <p>{error?.message}</p>;
  return (
    <div>
      {status === "loading" && <progress value={progress?.overallLoadedBytes} max={progress?.overallTotalBytes} />}
      <button onClick={tell}>Tell a story</button>
      <p>{text}</p>
    </div>
  );
}
```

`useLLM(model?, options?)` loads with webslm's `load` and returns `{ llm, ask, stream, chat, status, progress, error }`. `ask`, `stream` and `chat` are webslm's simple API (same options: `maxTokens`, `temperature`, `system`, `think`, `withReasoning`...); they can be called while the model loads and wait for it. `chat(options)` returns a conversation that remembers its turns; a new `chat` function comes with each new model, so `useMemo(() => chat({ system: "Be brief." }), [chat])` keeps one conversation per model. The model is unloaded when the source or a load option changes and on unmount; pass `null` to load nothing.

## useModel and useChat

For a chat UI with React state (messages, streaming text, timing), use `useModel` and `useChat`:

```tsx
import { useState } from "react";
import { useChat, useModel } from "webslm-react";

export function Chat() {
  const { model, status, progress, error } = useModel("HuggingFaceTB/SmolLM2-135M-Instruct", {
    quant: "q8",
  });
  const { messages, send, stop, isGenerating, streamingText, lastResult } = useChat(model, {
    maxTokens: 256,
  });
  const [draft, setDraft] = useState("");

  if (status === "loading") {
    return <progress value={progress?.overallLoadedBytes} max={progress?.overallTotalBytes} />;
  }
  if (status === "error") return <p>{error?.message}</p>;

  return (
    <div>
      {messages.map((m, i) => (
        <p key={i}>
          <b>{m.role}</b> {m.content}
        </p>
      ))}
      {isGenerating && <p>{streamingText}</p>}
      {lastResult && <small>{lastResult.tokensPerSecond.toFixed(1)} tokens/s</small>}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          send(draft);
          setDraft("");
        }}
      >
        <input value={draft} onChange={(e) => setDraft(e.target.value)} />
        {isGenerating ? <button type="button" onClick={stop}>Stop</button> : <button>Send</button>}
      </form>
    </div>
  );
}
```

## Hooks

- `useLLM(model, options)` returns `{ llm, ask, stream, chat, status, progress, error }` (see above).
- `useModel(source, options)` returns `{ model, status, progress, error }` with `status` one of `"idle" | "loading" | "ready" | "error"`. It loads when the source (a hub repo id or a `ModelSource`) or a load option changes, and unloads the previous model and on unmount. Pass `null` to load nothing.
- `useChat(model, options)` returns `{ messages, send, stop, clear, setMessages, isGenerating, streamingText, lastResult, error }`. `send(text, media?)` sends images and videos (`[{ type: "image", image: file }]`) to vision-language models; each message's `content` is its text and `media` its images and videos. Options are webslm's generation options plus `system`, `initialMessages`, `onFinish` and `onError`.
- `useEmbeddings(source, options)` loads an encoder (an embedding model: `sentence-transformers/all-MiniLM-L6-v2`, `minishlab/potion-base-2M`...) and returns `{ model, embed, status, progress, error }`; `embed(texts, { pooling, normalize })` is the model's `embed`, callable while it loads (it waits): `const { vectors } = await embed(["A cat sleeps.", "A kitten naps."])`.
- `useTranscription(source, options)` loads a speech recognition model (Whisper: `openai/whisper-tiny`...) and returns `{ model, transcribe, status, progress, error }`; `transcribe(audio, { language, task, onToken, signal })` is the model's `transcribe`, callable while it loads (it waits): `const { text } = await transcribe(recordedBlob)`.
- `useModelSearch(query, options)` returns `{ results, status, error }`, searching the Hub as the query changes (debounced, stale requests cancelled). Each result says whether webslm can run it, whether it is gated, and its size.
- `useCapabilities()` reports WebGPU, SIMD, threads and cross-origin isolation.

## License

MIT
