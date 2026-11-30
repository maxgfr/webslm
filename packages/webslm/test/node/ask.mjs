// A plain Node ESM script, run without a bundler by test/node.test.ts:
// imports the built package by name and answers a prompt twice with the
// module-level `ask`. It never calls `unloadAll()`: the process must still
// exit on its own.
//
// Usage: node test/node/ask.mjs files <checkpoint dir>
//        node test/node/ask.mjs hub <repo> <hub url>   (cache in WEBSLM_CACHE_DIR)

import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";

import { ask } from "webslm";

const [mode, ...args] = process.argv.slice(2);

async function source() {
  if (mode === "files") {
    const dir = args[0];
    const names = (await readdir(dir)).filter((name) => !name.startsWith("."));
    const files = Object.fromEntries(
      await Promise.all(names.map(async (name) => [name, await readFile(join(dir, name))])),
    );
    return { files };
  }
  if (mode === "hub") return { hub: args[0], hubUrl: args[1] };
  throw new Error(`unknown mode ${mode}`);
}

const model = await source();
const prompt = "What is the capital of France? Answer in one sentence.";
const options = { model, temperature: 0, maxTokens: 24 };
const first = await ask(prompt, options);
const second = await ask(prompt, options);
console.log(JSON.stringify({ first, second }));
