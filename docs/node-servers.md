# webslm in Node servers

`npm install webslm` runs a model inside a Node 20+ process, no separate process: on the native engine (a Node-API addon webslm downloads from the release on first use, checks against the SHA-256 it ships and caches: native SIMD kernels on every core, Metal, Vulkan or DX12 for the GPU), else on WebAssembly with relaxed SIMD on `worker_threads` (up to 8 threads). The examples stream answers as server-sent events; CI runs them on the native engine (linux-x64, CPU):

- [`examples/express`](../examples/express): Express 5;
- [`examples/hono`](../examples/hono): Hono on `@hono/node-server` (the same `app` runs on Bun and Deno);
- [`examples/openai-client`](../examples/openai-client): the official `openai` client against the native `webslm serve`.

Each has a test that starts the server, streams an answer and checks it.

## Express

```ts
import express from "express";
import { stream } from "webslm";

const app = express();

app.get("/api/stream", async (request, response) => {
  const prompt = String(request.query.prompt ?? "");
  response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
  const controller = new AbortController();
  response.on("close", () => controller.abort()); // the client went away: stop generating
  try {
    for await (const text of stream(prompt, { model: "HuggingFaceTB/SmolLM2-360M-Instruct", signal: controller.signal })) {
      response.write(`data: ${JSON.stringify({ text })}\n\n`);
    }
    response.write("event: done\ndata: {}\n\n");
  } catch (error) {
    if (!controller.signal.aborted) response.write(`event: error\ndata: ${JSON.stringify({ message: String(error) })}\n\n`);
  }
  response.end();
});

app.listen(3000);
```

## Hono

```ts
import { serve } from "@hono/node-server";
import { Hono } from "hono";
import { streamSSE } from "hono/streaming";
import { stream } from "webslm";

const app = new Hono();

app.get("/api/stream", (c) =>
  streamSSE(c, async (sse) => {
    const controller = new AbortController();
    sse.onAbort(() => controller.abort());
    const answer = stream(c.req.query("prompt") ?? "", { model: "HuggingFaceTB/SmolLM2-360M-Instruct", signal: controller.signal });
    for await (const text of answer) await sse.writeSSE({ data: JSON.stringify({ text }) });
    await sse.writeSSE({ event: "done", data: "{}" });
  }),
);

serve({ fetch: app.fetch, port: 3000 }); // Bun: `export default app`; Deno: `Deno.serve(app.fetch)`
```

## How it behaves

- **One model, loaded once.** The module-level `ask` and `stream` load their model on the first call and keep it; concurrent requests wait for the same load, then take turns (one generation at a time per model). `load()` gives a handle of your own instead (`llm.stream`, `llm.chat`, `llm.unload`).
- **Cache.** Downloads go to `WEBSLM_CACHE_DIR`, default the command-line tool's cache (`~/.cache/webslm` on Linux, `~/Library/Caches/webslm` on macOS), and later starts load from there; models pulled with `webslm pull` load without a download. `WEBSLM_OFFLINE=1` forbids network access (cached models still load). `HF_ENDPOINT` points at a Hugging Face mirror, as for `huggingface_hub` and the `webslm` command-line tool. Gated models take a `token` option.
- **Cancellation.** Pass the request's abort signal (`signal`), or stop the stream (`answer.stop()`, or leave the `for await` loop): the generation stops at the next token.
- **Process lifetime.** The engine's worker threads never keep the process alive on their own; `unloadAll()` frees the shared models on shutdown.
- **Native or WebAssembly.** `model.info().runtime` says which engine runs (`load()` gives the handle: `llm.model.info()`). `WEBSLM_BACKEND=wasm` keeps a deployment on WebAssembly, `WEBSLM_BACKEND=native` makes an unavailable native engine an error instead of a fallback. A container that starts offline needs the addon in its cache directory (`<cache>/native/<version>/`, filled by one online run) or `WEBSLM_NATIVE_PATH`. In a container the native CPU pool follows the CPU quota (`--cpus`); with a GPU, see the [Vulkan image](../README.md#install) for the drivers.
- **Bundlers.** If server code is bundled (Next.js route handlers, a bundled serverless function), keep webslm external so it runs from its own files in `node_modules` (Next.js: `serverExternalPackages: ["webslm"]`, see [Next.js](nextjs.md); esbuild: `--external:webslm`).

## Or the native server

`webslm serve` (Homebrew, release binaries, Docker) runs the same native engine as a separate process and speaks the OpenAI API with concurrent requests, for clients in any language. Any OpenAI client works:

```sh
webslm serve HuggingFaceTB/SmolLM2-360M-Instruct --port 8080
```

```ts
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "unused" });
const stream = await client.chat.completions.create({
  model: "HuggingFaceTB/SmolLM2-360M-Instruct",
  messages: [{ role: "user", content: "What is the capital of France?" }],
  stream: true,
});
for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
```

See [Node on a server, or the native server?](../README.md#node-on-a-server-or-the-native-server) for the trade-offs.
