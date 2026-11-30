// The official `openai` client against `webslm serve`, the native
// OpenAI-compatible server (Homebrew, release binaries or Docker):
//
//   webslm serve HuggingFaceTB/SmolLM2-135M-Instruct --port 8080
//   node index.ts "What is the capital of France?"

import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.OPENAI_BASE_URL ?? "http://127.0.0.1:8080/v1",
  // Any value works unless the server runs with `--api-key`.
  apiKey: process.env.WEBSLM_API_KEY ?? "unused",
});

const { data: models } = await client.models.list();
const model = process.env.WEBSLM_MODEL ?? models[0]?.id;
if (model === undefined) throw new Error("the server serves no model");
const prompt = process.argv[2] ?? "What is the capital of France?";

// Streamed answer.
const stream = await client.chat.completions.create({
  model,
  messages: [{ role: "user", content: prompt }],
  max_tokens: 128,
  temperature: 0,
  stream: true,
  stream_options: { include_usage: true },
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
  if (chunk.usage) console.error(`\n[${chunk.usage.prompt_tokens} prompt tokens, ${chunk.usage.completion_tokens} generated]`);
}
process.stdout.write("\n");

// Whole answer.
const completion = await client.chat.completions.create({
  model,
  messages: [{ role: "user", content: "Name one planet of the solar system." }],
  max_tokens: 32,
  temperature: 0,
});
console.log(completion.choices[0]?.message.content);
