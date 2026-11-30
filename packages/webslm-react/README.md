# webslm-react

React hooks for [webslm](https://www.npmjs.com/package/webslm): load a small language model in the browser, chat with it and search the Hugging Face Hub, from components.

```sh
npm install webslm webslm-react
```

Peer dependencies: `react` 18 or later and `webslm`. See the webslm README for the bundler settings (Vite: `optimizeDeps.exclude: ["webslm"]` and `worker.format: "es"`).

## Example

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

- `useModel(source, options)` returns `{ model, status, progress, error }` with `status` one of `"idle" | "loading" | "ready" | "error"`. It loads when the source (a hub repo id or a `ModelSource`) or a load option changes, and unloads the previous model and on unmount. Pass `null` to load nothing.
- `useChat(model, options)` returns `{ messages, send, stop, clear, setMessages, isGenerating, streamingText, lastResult, error }`. Options are webslm's generation options plus `system`, `initialMessages`, `onFinish` and `onError`.
- `useModelSearch(query, options)` returns `{ results, status, error }`, searching the Hub as the query changes (debounced, stale requests cancelled). Each result says whether webslm can run it, whether it is gated, and its size.
- `useCapabilities()` reports WebGPU, SIMD, threads and cross-origin isolation.

## License

MIT
