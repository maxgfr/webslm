// A plain Node ESM script, run without a bundler by test/ai-sdk-wasm.test.ts:
// imports `webslm/ai-sdk` and `ai` by name and answers a prompt with
// `generateText`, then `streamText`, on a model loaded from local files in
// a worker. It never unloads the model: the process must still exit on its own.
//
// Usage: node test/node/ai-sdk.mjs <checkpoint dir>

import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";

import { generateText, streamText } from "ai";
import { loadModel } from "webslm";
import { createWebslm } from "webslm/ai-sdk";

const dir = process.argv[2];
const names = (await readdir(dir)).filter((name) => !name.startsWith("."));
const files = Object.fromEntries(
  await Promise.all(names.map(async (name) => [name, await readFile(join(dir, name))])),
);

let progress = 0;
const webslm = createWebslm({ engine: { loadModel: (_id, options) => loadModel({ files }, options) } });
const model = webslm("HuggingFaceTB/SmolLM2-135M-Instruct", { onProgress: () => progress++ });
const prompt = "What is the capital of France? Answer in one sentence.";

const generated = await generateText({ model, prompt, temperature: 0, maxOutputTokens: 24 });
const streamed = streamText({ model, prompt, temperature: 0, maxOutputTokens: 24 });
let text = "";
for await (const piece of streamed.textStream) text += piece;

console.log(
  JSON.stringify({
    generated: generated.text,
    streamed: text,
    finishReason: generated.finishReason,
    inputTokens: generated.usage.inputTokens,
    progress,
  }),
);
