// POST /api/stream { "prompt": "..." }: the answer of a model running in the
// Node server, streamed as plain text. The model is downloaded on the first
// request (into ~/.cache/webslm, or WEBSLM_CACHE_DIR), loaded once, and kept
// for later requests, which take turns.

import { stream } from "webslm";

import { MODEL } from "../../model";

// webslm runs in Node (worker threads, WebAssembly), not in the Edge runtime.
export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const { prompt } = (await request.json()) as { prompt?: unknown };
  if (typeof prompt !== "string" || prompt.trim() === "") {
    return Response.json({ error: "`prompt` is required" }, { status: 400 });
  }

  // A client that goes away stops the generation.
  const answer = stream(prompt, { model: MODEL, maxTokens: 128, temperature: 0, signal: request.signal });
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
    cancel() {
      answer.stop();
    },
  });
  return new Response(body, { headers: { "content-type": "text/plain; charset=utf-8" } });
}
