// webslm's simple API from a Bun script: no bundler, no setup.
//
//   bun index.ts "What is the capital of France?"
//
// The first run downloads the model into ~/.cache/webslm (or
// WEBSLM_CACHE_DIR); later runs load it from there, offline.

import { ask, stream } from "webslm";

const model = process.env.WEBSLM_MODEL ?? "HuggingFaceTB/SmolLM2-135M-Instruct";
const prompt = process.argv[2] ?? "What is the capital of France?";

// Streamed, piece by piece.
for await (const text of stream(prompt, { model, maxTokens: 128, temperature: 0 })) {
  process.stdout.write(text);
}
process.stdout.write("\n");

// Or the whole answer at once; the model loaded above is reused.
const answer = await ask("Name one planet of the solar system.", { model, maxTokens: 32, temperature: 0 });
console.log(answer);
