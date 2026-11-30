// POST /api/chat: the AI SDK's chat endpoint (`useChat` on /ai-sdk), answered
// by a model running in the Node server through webslm's AI SDK provider.

import { convertToModelMessages, streamText, type UIMessage } from "ai";
import { webslm } from "webslm/ai-sdk";

import { MODEL } from "../../model";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const { messages } = (await request.json()) as { messages: UIMessage[] };
  const result = streamText({
    // Loaded on the first request, then kept; calls take turns.
    model: webslm(MODEL),
    system: "You are a helpful assistant. Answer in one or two sentences.",
    messages: await convertToModelMessages(messages),
    maxOutputTokens: 128,
    temperature: 0,
    abortSignal: request.signal,
  });
  return result.toUIMessageStreamResponse();
}
