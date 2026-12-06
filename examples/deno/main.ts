// webslm's simple API from Deno, imported straight from npm: no package.json,
// no install step.
//
//   deno run --allow-env --allow-read --allow-write --allow-net --allow-sys main.ts "What is the capital of France?"
//
// The first run downloads the model into ~/.cache/webslm (or
// WEBSLM_CACHE_DIR); later runs load it from there, offline.

import { ask, stream } from "npm:webslm@^0.20.0";

const model = Deno.env.get("WEBSLM_MODEL") ?? "HuggingFaceTB/SmolLM2-135M-Instruct";
const prompt = Deno.args[0] ?? "What is the capital of France?";
const encoder = new TextEncoder();

// Streamed, piece by piece.
for await (const text of stream(prompt, { model, maxTokens: 128, temperature: 0 })) {
  await Deno.stdout.write(encoder.encode(text));
}
console.log();

// Or the whole answer at once; the model loaded above is reused.
const answer = await ask("Name one planet of the solar system.", { model, maxTokens: 32, temperature: 0 });
console.log(answer);
