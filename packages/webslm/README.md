# webslm

Run small language models in the browser and in Node, straight from their original Hugging Face checkpoints. A Rust engine compiled to WebAssembly reads `config.json`, `tokenizer.json`, the chat template and the `*.safetensors` weights as published, with no conversion step.

- Runs in a dedicated module Worker in browsers (`worker_threads` in Node), so the page stays responsive.
- Downloads a checkpoint once into the Origin Private File System (a directory in Node), resumes interrupted downloads, checks the Hub's SHA-256 and loads offline afterwards.
- Streams chat answers, and exposes a low-level session API (teacher-forced scoring, step-wise decoding, logits and hidden states as `Float32Array`s).
- Searches the Hub for models it can run.

Supported architectures: Llama-style (SmolLM2, Mistral), Qwen2, Qwen3 and LFM2 / LFM2.5. The backend is the CPU through WebAssembly (single thread, SIMD128); a WebGPU backend comes in a later release. Demo: <https://maxgfr.github.io/webslm/>.

## Install

```sh
npm install webslm
```

ESM only. Browsers with WebAssembly SIMD (every current browser) and Node 20 or later.

## Chat

```ts
import { loadModel } from "webslm";

const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", {
  quant: "q8", // "q8" (default), "q4" (experimental) or "f32"
  onProgress: (p) => console.log(p.phase, p.file, p.overallLoadedBytes, p.overallTotalBytes),
});

const stream = model.chat([{ role: "user", content: "Write a haiku about the sea." }], {
  maxTokens: 256,
  temperature: 0.7,
});
for await (const delta of stream) document.body.append(delta);
const { tokensPerSecond, timeToFirstTokenMs, finishReason } = await stream.result;

const text = await model.generate("What is the capital of France?"); // whole answer
await model.unload();
```

`chat` reuses the session's cache across turns, so a follow-up only processes the new message. Stop a stream with `stream.stop()`, by breaking out of the loop, or with `signal`. Sampling options left unset come from the checkpoint's `generation_config.json`; `temperature: 0` is greedy. Chat template variables go through `templateKwargs`, e.g. `{ enable_thinking: false }` for Qwen3.

## Sources

```ts
type ModelSource =
  | { hub: string; revision?: string; hubUrl?: string } // a plain string is a hub repo id
  | { files: Record<string, Blob | ArrayBuffer | Uint8Array> } // "config.json", "tokenizer.json", "model.safetensors"...
  | { fetch: (path: string, range?: [number, number]) => Promise<ArrayBuffer | Uint8Array | null> };
```

- **Hub**: the revision (default `main`) is resolved to a commit sha, every needed file is downloaded fully into the cache under `webslm/{repo}/{sha}/`, and the engine reads ranges from there. A later load of the same revision makes no request at all; delete the cached model (or pass a newer revision) to pick up new commits. Pass `token` in the options for gated or private repositories; it is only sent to `hubUrl`.
- **Files**: bytes the page already holds (an upload, IndexedDB, a training job's output).
- **Fetch**: a custom store. `range` is `[start, end)`. Return `null` for a missing file: optional files such as `generation_config.json` are probed.

`model.info()` lists every file read with its SHA-256, so an application can check what it runs.

## Low-level sessions

```ts
const session = await model.session(); // independent KV cache over the same weights
const ids = await model.tokenize(await model.renderChat([{ role: "user", content: "Hi" }]));
const out = await session.score(ids, { logits: "all", hiddenStates: [4] });
// out.logits: Float32Array [positions × vocabSize]; out.hidden[4]: [positions × hiddenSize]
const next = await session.step(42, { logits: true });
session.length; // positions in the cache
await session.truncate(ids.length);
await session.reset();
```

Hidden state `i` is the residual stream after layer `i` counted from 1 (`0` is the embedding output), before the final norm: the indexing of `transformers`' `output_hidden_states`. Buffers are transferred from the worker without copies.

## Hub helpers and cache

```ts
import { searchModels, checkModel, listCachedModels, deleteCachedModel, cacheUsage } from "webslm";

const results = await searchModels("qwen", { maxParams: 2e9, limit: 20 });
// [{ repo, supported, reason?, gated, params, sizeBytes, modelType, estimatedMemoryBytes }]
const check = await checkModel("Qwen/Qwen3-0.6B"); // config, tokenizer, template, safetensors headers by Range
await listCachedModels();
await deleteCachedModel("Qwen/Qwen3-0.6B");
await cacheUsage(); // { usedBytes, originUsageBytes, quotaBytes, persisted }
```

## Node

The same API works in Node 20+. The cache lives in `WEBSLM_CACHE_DIR` or `~/.cache/webslm` (`cacheDir` in the options overrides it). The engine runs in a `worker_threads` worker; pass `worker: false` to run it on the calling thread.

```ts
import { readFile } from "node:fs/promises";
import { loadModel } from "webslm";

const dir = "./SmolLM2-135M-Instruct";
const files = Object.fromEntries(
  await Promise.all(
    ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"].map(
      async (f) => [f, await readFile(`${dir}/${f}`)] as const,
    ),
  ),
);
const model = await loadModel({ files });
console.log(await model.generate("Hello!"));
```

## Bundlers

The worker and the `.wasm` module are referenced with `new URL(..., import.meta.url)`, which Vite, webpack 5, Rollup and esbuild-based tools understand. With Vite, keep webslm out of dependency pre-bundling and emit ES workers:

```ts
// vite.config.ts
export default defineConfig({
  optimizeDeps: { exclude: ["webslm"] },
  worker: { format: "es" },
});
```

## Errors

Every error is a `WebslmError` with a stable `code`: `ABORTED`, `NOT_FOUND`, `UNAUTHORIZED` (gated repository), `NETWORK`, `UNSUPPORTED_MODEL`, `UNSUPPORTED_DEVICE` (WebGPU is not available yet), `INVALID_CHECKPOINT`, `NO_CHAT_TEMPLATE`, `INVALID_STATE`, `INVALID_ARGUMENT`, `BUSY`, `DISPOSED`, `READ_FAILED`, `INTEGRITY`, `CACHE`, `WORKER`, `ENGINE`.

## License

MIT
