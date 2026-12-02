# webslm with Next.js

webslm runs in a Next.js (App Router) app in two places: in the browser, from a client component (the model runs in the visitor's tab, nothing leaves it), and on the server, in a route handler (the model runs in the Node.js server). Both work with Turbopack (`next dev`, `next build`) and webpack (`next build --webpack`).

A complete app is in [`examples/nextjs`](../examples/nextjs): a chat page running in the browser, a route handler streaming an answer, and an AI SDK page with `useChat` and `streamText`. Its end-to-end test runs in CI against `next build` + `next start` (Turbopack and webpack) and `next dev`.

```sh
npm install webslm webslm-react
```

## Configuration

```ts
// next.config.ts
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Needed when server code (route handlers, server actions) imports webslm.
  serverExternalPackages: ["webslm"],

  // Optional: cross-origin isolation, for the multithreaded CPU build in the browser.
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
        ],
      },
    ];
  },
};

export default nextConfig;
```

- **`serverExternalPackages: ["webslm"]`**: in Node, webslm starts `worker_threads` workers and reads its WebAssembly files from its own directory in `node_modules`. Next.js bundles server code by default, which copies those files out of the package; the worker then fails with `the webslm worker failed: Cannot use import statement outside a module (webslm must run from its own files in node_modules...)`. Marking webslm external makes Node load it from `node_modules`. Client components need no configuration.
- **Cross-origin isolation** (optional): with these two headers the page is cross-origin isolated, `SharedArrayBuffer` is available, and the CPU backend runs its multithreaded build (`CPU (wasm, relaxed SIMD, 8 threads)`). Without them everything still works, single-threaded (`1 thread`). `require-corp` blocks cross-origin images, scripts and iframes that do not send CORS or `Cross-Origin-Resource-Policy` headers: if the site embeds such content, scope `source` to the pages that run a model. The Hugging Face downloads are not affected (they use CORS). WebGPU does not need isolation.

## In the browser: a client component

```tsx
// app/chat/chat.tsx
"use client";

import { useState } from "react";
import { useChat, useModel } from "webslm-react";

export function Chat() {
  const { model, status, progress, error } = useModel("HuggingFaceTB/SmolLM2-360M-Instruct", {
    device: "auto", // WebGPU when the browser has an adapter, else the CPU
  });
  const { messages, send, isGenerating, streamingText } = useChat(model, { maxTokens: 256 });
  const [draft, setDraft] = useState("");

  if (status === "loading") return <progress value={progress?.overallLoadedBytes} max={progress?.overallTotalBytes} />;
  if (status === "error") return <p>{error?.message}</p>;
  return (
    <form onSubmit={(e) => { e.preventDefault(); send(draft); }}>
      {messages.map((m, i) => <p key={i}><b>{m.role}</b> {m.content}</p>)}
      {isGenerating && <p>{streamingText}</p>}
      <input value={draft} onChange={(e) => setDraft(e.target.value)} />
    </form>
  );
}
```

Render it from any page (a server component). The hooks load the model in an effect, so server rendering and prerendering never start a model, and importing `webslm` or `webslm-react` on the server touches no browser global. The model is downloaded once into the Origin Private File System and loads from there, offline, on later visits. The worker and the `.wasm` files are emitted by Turbopack and webpack from webslm's `new Worker(new URL(..., import.meta.url))` and `new URL("*.wasm", import.meta.url)`: nothing to copy into `public/`.

## On the server: a route handler

Route handlers run in Node, so webslm runs there on its native engine (downloaded on first use, checked and cached) when it is available, else on WebAssembly; `serverExternalPackages: ["webslm"]` lets Node load webslm from `node_modules`. Client components always run WebAssembly or WebGPU in the browser: browser bundles never download or load the addon.

```ts
// app/api/stream/route.ts
import { stream } from "webslm";

export const runtime = "nodejs"; // not the Edge runtime
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const { prompt } = (await request.json()) as { prompt: string };
  const answer = stream(prompt, { model: "HuggingFaceTB/SmolLM2-360M-Instruct", signal: request.signal });
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        for await (const text of answer) controller.enqueue(encoder.encode(text));
        controller.close();
      } catch (error) {
        controller.error(error);
      }
    },
    cancel: () => answer.stop(),
  });
  return new Response(body, { headers: { "content-type": "text/plain; charset=utf-8" } });
}
```

The first request downloads the model into `WEBSLM_CACHE_DIR` (default: the command-line tool's cache, `~/.cache/webslm` on Linux, `~/Library/Caches/webslm` on macOS) and loads it; later requests reuse it and take turns. On a host whose file system is read-only except for a temporary directory, point `WEBSLM_CACHE_DIR` there. For an API serving many clients, `webslm serve` (native, all cores, a GPU when there is one) may suit better: see [Node servers](node-servers.md#or-the-native-server).

## AI SDK: `useChat` and `streamText`

```sh
npm install webslm ai @ai-sdk/react
```

```ts
// app/api/chat/route.ts
import { convertToModelMessages, streamText, type UIMessage } from "ai";
import { webslm } from "webslm/ai-sdk";

export const runtime = "nodejs";

export async function POST(request: Request) {
  const { messages } = (await request.json()) as { messages: UIMessage[] };
  const result = streamText({
    model: webslm("HuggingFaceTB/SmolLM2-360M-Instruct"),
    messages: await convertToModelMessages(messages),
    abortSignal: request.signal,
  });
  return result.toUIMessageStreamResponse();
}
```

```tsx
// app/ai-sdk/chat.tsx
"use client";

import { useChat } from "@ai-sdk/react";

export function Chat() {
  const { messages, sendMessage, status } = useChat(); // posts to /api/chat
  // render messages[i].parts, call sendMessage({ text })
}
```

The provider also runs in the browser: `streamText({ model: webslm(...) })` in a client component runs the model in the page, with no route handler.
