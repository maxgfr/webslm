// A Hono server that answers prompts with a model running in the process,
// streamed as server-sent events. `app` is a standard fetch handler: the
// same code runs on Bun (`export default app`) and Deno (`Deno.serve(app.fetch)`);
// here it runs on Node with @hono/node-server.
//
//   node server.ts
//   curl -N "http://127.0.0.1:3000/api/stream?prompt=What%20is%20the%20capital%20of%20France%3F"

import { serve } from "@hono/node-server";
import { Hono } from "hono";
import { streamSSE } from "hono/streaming";
import { stream, unloadAll } from "webslm";

const MODEL = process.env.WEBSLM_MODEL ?? "HuggingFaceTB/SmolLM2-135M-Instruct";
const PORT = Number(process.env.PORT ?? 3000);

export const app = new Hono();

app.get("/health", (c) => c.json({ ok: true, model: MODEL }));

// One event per piece of the answer (`data: {"text": "..."}`), then a `done`
// event, or an `error` event. The model is downloaded and loaded by the first
// request, then kept; concurrent requests take turns.
app.get("/api/stream", (c) => {
  const prompt = (c.req.query("prompt") ?? "").trim();
  if (prompt === "") return c.json({ error: "the `prompt` query parameter is required" }, 400);

  return streamSSE(c, async (sse) => {
    // A client that goes away stops the generation.
    const controller = new AbortController();
    sse.onAbort(() => controller.abort());
    try {
      const answer = stream(prompt, {
        model: MODEL,
        maxTokens: 128,
        temperature: 0,
        signal: controller.signal,
      });
      for await (const text of answer) await sse.writeSSE({ data: JSON.stringify({ text }) });
      await sse.writeSSE({ event: "done", data: "{}" });
    } catch (error) {
      if (!controller.signal.aborted) {
        const message = error instanceof Error ? error.message : String(error);
        await sse.writeSSE({ event: "error", data: JSON.stringify({ message }) });
      }
    }
  });
});

const server = serve({ fetch: app.fetch, port: PORT, hostname: "127.0.0.1" }, (info) => {
  console.log(`listening on http://127.0.0.1:${info.port}`);
});

for (const signal of ["SIGINT", "SIGTERM"] as const) {
  process.once(signal, () => {
    server.close();
    void unloadAll();
  });
}
