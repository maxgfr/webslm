// An Express server that answers prompts with a model running in the
// process (webslm in Node: WebAssembly in a worker thread, no native
// dependency), streamed as server-sent events.
//
//   node server.ts
//   curl -N "http://127.0.0.1:3000/api/stream?prompt=What%20is%20the%20capital%20of%20France%3F"

import type { AddressInfo } from "node:net";

import express from "express";
import { stream, unloadAll } from "webslm";

const MODEL = process.env.WEBSLM_MODEL ?? "HuggingFaceTB/SmolLM2-135M-Instruct";
const PORT = Number(process.env.PORT ?? 3000);

const app = express();

app.get("/health", (_request, response) => {
  response.json({ ok: true, model: MODEL });
});

// One event per piece of the answer (`data: {"text": "..."}`), then a `done`
// event, or an `error` event. The model is downloaded and loaded by the first
// request, then kept; concurrent requests take turns.
app.get("/api/stream", async (request, response) => {
  const prompt = typeof request.query.prompt === "string" ? request.query.prompt.trim() : "";
  if (prompt === "") {
    response.status(400).json({ error: "the `prompt` query parameter is required" });
    return;
  }
  response.writeHead(200, {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache",
    connection: "keep-alive",
  });
  response.flushHeaders();

  // A client that goes away stops the generation.
  const controller = new AbortController();
  response.on("close", () => controller.abort());

  try {
    const answer = stream(prompt, {
      model: MODEL,
      maxTokens: 128,
      temperature: 0,
      signal: controller.signal,
    });
    for await (const text of answer) response.write(`data: ${JSON.stringify({ text })}\n\n`);
    response.write("event: done\ndata: {}\n\n");
  } catch (error) {
    if (!controller.signal.aborted) {
      const message = error instanceof Error ? error.message : String(error);
      response.write(`event: error\ndata: ${JSON.stringify({ message })}\n\n`);
    }
  }
  response.end();
});

const server = app.listen(PORT, "127.0.0.1", () => {
  const { port } = server.address() as AddressInfo;
  console.log(`listening on http://127.0.0.1:${port}`);
});

for (const signal of ["SIGINT", "SIGTERM"] as const) {
  process.once(signal, () => {
    server.close();
    void unloadAll();
  });
}
