# webslm

Run small language and vision-language models (and small embedding, speech recognition and text-to-image models) in the browser and in Node, straight from their original Hugging Face checkpoints. A Rust engine compiled to WebAssembly reads `config.json`, `tokenizer.json`, the chat template and the `*.safetensors` weights as published, with no conversion step.

```sh
npm install webslm
```

```ts
import { ask } from "webslm";

console.log(await ask("Write a haiku about the sea"));
```

The first call downloads the default model ([LFM2.5 350M](https://huggingface.co/LiquidAI/LFM2.5-350M), about 710 MB) into a local cache; later runs load it offline. The same code runs in browsers, Node 20+ and Bun, with no bundler or setup in Node.

- Runs in a dedicated module Worker in browsers (`worker_threads` in Node), so the page stays responsive.
- Downloads a checkpoint once into the Origin Private File System (a directory in Node), resumes interrupted downloads, checks the Hub's SHA-256 and loads offline afterwards.
- Streams answers, keeps conversations, and exposes a low-level session API (teacher-forced scoring, step-wise decoding, logits and hidden states as `Float32Array`s).
- Searches the Hub for models it can run.
- Answers about [images and video](#images-and-video), [embeds](#embeddings) texts, [transcribes](#speech-recognition) speech, [generates images](#image-generation) and [trains](#training) LoRA adapters on the device.

Supported architectures: Llama-style (SmolLM2, Mistral), Qwen2, Qwen3, Qwen3.5 (Gated DeltaNet hybrid, with its vision encoder), LFM2 / LFM2.5 and LFM3; the vision-language models SmolVLM / SmolVLM2 and LFM2-VL / LFM2.5-VL; the encoders BERT / MiniLM, ModernBERT and model2vec; Whisper; and Stable Diffusion style UNets (SDXS) and Sana-Sprint for image generation. Models run on WebGPU or on the CPU through WebAssembly (SIMD, and Web Worker threads where the page allows): with `device: "auto"` (the default), WebGPU for models above ~100M parameters when the browser has an adapter, the CPU otherwise; `ModelInfo.backend` says which one runs. In Node and Bun, the [native engine](#native-engine-in-node) runs instead (downloaded once from the release, checked, and cached): native SIMD kernels on every core, and the GPU through Metal, Vulkan or DX12. ESM only; browsers with WebAssembly SIMD (every current browser). Demo: <https://webslm.maxgfr.fr/>.

## Ask

```ts
import { ask } from "webslm";

const text = await ask("What is the capital of France?"); // DEFAULT_MODEL
const fact = await ask("What is 2 + 2?", { model: "Qwen/Qwen3-0.6B", think: false });
```

`ask` and `stream` load their model on first use and share it between calls (concurrent calls wait for the same load). `unloadAll()` frees them. A Node script exits on its own when it is done; no cleanup is needed.

Options, all optional:

| Option | Default | |
| --- | --- | --- |
| `model` | `DEFAULT_MODEL` | Hub repository id or a [source](#sources) (module-level calls only) |
| `maxTokens` | `512` | Largest number of new tokens (reasoning included) |
| `temperature` | the model card's for the [curated models](#sampling-defaults), else the checkpoint's `generation_config.json`, else `0.7` | `0` is greedy, deterministic decoding |
| `system` | | System prompt |
| `think` | the template's default | `enable_thinking` for models that reason first (Qwen3, LFM3, and Qwen3.5 when asked); ignored by the others |
| `stop` | | Strings that end the answer (never emitted, not even in part) |
| `seed` | | Seed of the sampler: same seed, same answer |
| `topK`, `topP`, `minP` | the checkpoint's | Sampling filters |
| `repetitionPenalty`, `presencePenalty`, `frequencyPenalty` | | Penalties on repeated tokens |
| `json` | `false` | Answer with a JSON object (constrained decoding) |
| `schema` | | Answer with JSON following this JSON schema (see [Generation controls](#generation-controls)) |
| `thinkingBudget` | | Most reasoning tokens before the model must answer |
| `loopDetection` | `false` | Stop when the answer starts repeating itself |
| `contextShift` | `false` | When the context is full, drop the oldest turns (the system prompt stays) |
| `speculative` | `"off"` | `"auto"`, a number of tokens to guess per forward pass, or `"mtp"` / `"mtp:N"` (Qwen3.5's own draft head, loaded with `mtp: true`): same answer, faster when it repeats the prompt (see [Generation controls](#generation-controls)) |
| `templateKwargs` | | Extra chat template variables |
| `signal` | | `AbortSignal`; `ask` then rejects with code `"ABORTED"` |
| `onToken` | | Called with each piece of the answer |
| `onReasoning` | | Called with each piece of the reasoning |
| `withReasoning` | `false` | `ask` resolves to `{ text, reasoning }` |

### Reasoning

Models such as Qwen3 and LFM3 write their reasoning in a `<think>…</think>` block before the answer. `ask`, `stream` and chats return the answer without it; ask for it explicitly:

```ts
const { text, reasoning } = await ask("Is 97 prime?", { model: "Qwen/Qwen3-0.6B", withReasoning: true });
```

The split is generic: a `<think>` block at the start of the output (or one the chat template opens in the prompt) is reasoning, whatever the model. `splitReasoning(output, opened?)` applies it to text you already have (`opened`: the prompt opened the block, as Qwen3.5's and LFM3's do when thinking; inferred when left out). A reasoning model can spend its `maxTokens` thinking, leaving an empty answer: raise `maxTokens` or pass `think: false`.

## Stream

```ts
import { stream } from "webslm";

const answer = stream("Tell me a story");
for await (const text of answer) process.stdout.write(text);
await answer.text; // the whole answer
```

`answer.stop()`, or leaving the loop early, stops the generation; the stream then ends normally and `answer.text` holds what was generated. `answer.reasoning` resolves to the reasoning, if any.

## Load a model and chat

```ts
import { load } from "webslm";

const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct", {
  onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes),
});

await llm.ask("Hi!"); // single turn, nothing remembered
for await (const text of llm.stream("Hi!")) process.stdout.write(text);

const chat = llm.chat({ system: "You are concise." });
await chat.send("My name is Ana.");
for await (const text of chat.stream("What is my name?")) process.stdout.write(text);
chat.history; // [{ role: "user", content: "My name is Ana." }, { role: "assistant", ... }, ...]
chat.reset();

await llm.unload();
```

`load(model?, options?)` takes what `loadModel` takes: a repository id (default `DEFAULT_MODEL`) or a [source](#sources), and options that are all optional: `device` (`"auto"` (default), `"webgpu"` or `"cpu"`; `"webgpu"` falls back to the CPU when no GPU device can be created, and `"auto"` also when the model does not fit in GPU memory or the device fails while loading; `ModelInfo.deviceNote` says why), `quant` (default `"q8"`; `"q4"`, 4-bit blocks of 16 values, is smaller and less accurate, `"f32"` unquantized, `"auto"` picks `"q8"` unless the model does not fit this environment's memory, then `"q4"`, see [`fitModel`](#hub-helpers-and-cache); `ModelInfo.quantNote` says why), `revision`, `token` (gated or private repositories), `contextLength`, `kvCache` (`"f32"` (default), `"int8"`: keys and values in 8 bits with the most recent `kvResidual` positions (default 128) in f32, about 3 times less KV cache memory at 4096 positions, or `"int4"`: in 4 bits, keys per channel and values after a Hadamard rotation, about 5.5 times less at 4096 positions), `kvBudget` (opt-in KV eviction: at most this many positions per full-attention layer, keeping attention sinks, the recent quarter and the most distinct keys; see [KV cache memory](https://github.com/maxgfr/webslm#kv-cache-memory)), `onProgress`, `signal`, `worker` (default `true`), `cacheDir` (Node), `weightCache` (default `true`, see [the converted-weight cache](#converted-weight-cache)), `deterministic` (CPU only), `mtp` (Qwen3.5: load the checkpoint's multi-token prediction head for `speculative: "mtp"`, about 57 MB on Qwen3.5-0.8B, counted by `fitModel` when asked), and the advanced `wasmFlavour` and `threads` (see [CPU builds](#cpu-builds-and-deterministic-mode)).

Each chat keeps its own cache in the engine, so a turn only processes the new message; `chat.dispose()` frees it. Calls on one model, and turns of one chat, run one after the other. `llm.model` is the underlying `Model`, for the advanced API.

## Images and video

Vision-language models (SmolVLM and SmolVLM2, LFM2-VL and LFM2.5-VL, Qwen3.5) answer about images; SmolVLM2 and Qwen3.5 also about videos. `info().vision` is `{ images, videos }` for them, `undefined` for text-only models.

```ts
const llm = await load("HuggingFaceTB/SmolVLM2-256M-Video-Instruct");
await llm.ask("What is in this picture?", { images: [imageElement] });
await llm.ask("What happens here?", { video: videoElement, media: { fps: 1, maxFrames: 16 } });

const chat = llm.chat();
await chat.send("Describe this chart.", { images: [file] });
await chat.send("Which bar is the tallest?"); // the image stays in the history
chat.history[0]; // { role: "user", content: "Describe this chart.", media: [{ type: "image", image: file }] }

// Messages carry images and videos in `media`, before their text:
model.chat([{ role: "user", content: "What is this?", media: [{ type: "image", image: "https://example.com/cat.jpg" }] }]);
// or interleave them with text in `content` (a `MultimodalMessage`, taken by `chat`, `generate` and `renderChat`):
model.chat([{ role: "user", content: [{ type: "text", text: "Compare" }, { type: "image", image: a }, { type: "text", text: "and" }, { type: "image", image: b }] }]);
```

A `ChatMessage`'s `content` is always a string, so code that renders `message.content` (from `chat.history` or `useChat`) keeps working; its images and videos are in the optional `media` (`MediaPart[]`).

- **Images** (`ImageInput`): a URL (`data:`, `blob:`, `http(s):`), bytes (`Uint8Array`, `ArrayBuffer`) or a `Blob` of a PNG, JPEG, WebP or GIF file, an `ImageBitmap`, `ImageData`, an `<img>`, `<canvas>` or `<video>` element (its current frame), an `OffscreenCanvas`, or raw pixels `{ data, width, height, channels? }` (`channels` 1, 3 or 4, default 4). Files are decoded with `createImageBitmap` where it exists (browsers, workers); in Node the native engine decodes them, and on WebAssembly without `createImageBitmap` pass pixels. Transparent pixels are composited on white, as `transformers` does.
- **Videos** (`VideoInput`): a `<video>` element, a URL or a `Blob`, sampled by seeking a `<video>` element (browsers), or frames you sampled yourself, `{ frames, fps }` or `{ frames, timestamps, duration }`, anywhere.
- **`media`** (`MediaOptions`, in the generation options): `fps` (frames sampled per second of video, default 2; each model's processor then keeps what it keeps), `maxFrames` (default 32), `longestEdge` (SmolVLM's image size: smaller gives fewer tiles and tokens) and `processor` (keys of the checkpoint's `preprocessor_config.json`, e.g. `{ max_image_tokens: 64 }` for LFM2-VL).

Images and videos sent to a text-only model are an `INVALID_ARGUMENT` error. The load option `vision: false` loads a vision-language checkpoint as a text-only model, without the memory of its vision encoder (100M parameters for Qwen3.5-0.8B). Memory estimates (`fitModel`, `quant: "auto"`) count the encoder unless `vision: false`. The prefix cache tells images apart by their pixels, so a follow-up about the same image only runs the new tokens.

## Image generation

Small text-to-image models run from their original `diffusers` checkpoints (`model_index.json` and its component folders), on WebGPU when there is one (the native GPU in Node) and on the CPU otherwise.

```ts
import { generateImage, loadImageModel } from "webslm";

// DEFAULT_IMAGE_MODEL (IDKiro/sdxs-512-dreamshaper: one step, 1.8 GB), loaded once and kept.
const image = await generateImage("a lighthouse on a cliff at dusk, oil painting", { seed: 42 });
canvas.getContext("2d")!.putImageData(image.toImageData(), 0, 0);

const model = await loadImageModel("IDKiro/sdxs-512-dreamshaper", {
  device: "auto", // the GPU whenever there is one
  quant: "f16", // or "f32", "q8"
  onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes),
});
const fox = await model.generate("a red fox in the snow", {
  size: 512, // or "768x512", or width and height (multiples of info().sizeMultiple)
  steps: 1,
  seed: 7, // random when omitted; fox.seed reports it
  onProgress: (p) => console.log(p.phase, p.step, p.steps), // "encoding", "denoising", "decoding"
  signal, // stops before the next step
});
fox.data; // Uint8ClampedArray, RGBA
await fox.toImageBitmap();
await fox.toPng(); // Uint8Array, also toBlob()
await model.unload();
```

`loadImageModel(source, options)` takes a Hub id or a `files` / `fetch` [source](#sources), `device`, `backend`, `quant`, `textQuant` (the text encoder's format when it differs: `"q8"` or `"q4"` for Sana-Sprint's 2.6B-parameter Gemma 2 encoder), `decoder` (a standalone autoencoder replacing the pipeline's own, e.g. `"madebyollin/taesd"`), `revision`, `token`, `cacheDir`, `worker`, `engine`, `signal` and `onProgress`. `generate(prompt, options)` takes `width` / `height` / `size`, `steps`, `guidance`, `seed`, `onProgress` and `signal`; size, steps and guidance default to the model's (`info().defaultSize`, `defaultSteps`, `defaultGuidance`: 512, 1 and 0 for SDXS, 1024, 2 and 4.5 for Sana-Sprint). For Stable Diffusion UNets `guidance` is classifier-free guidance (above 1 the model also runs on `negativePrompt`); Sana-Sprint reads it as an input of its transformer. A model runs its generations one after the other. `info()` reports the pipeline and scheduler classes, the decoder (`"tiny"`, `"kl"` or `"dc"`), `sizeMultiple`, the defaults, the device and backend, and the weight formats (`quant`, `textQuant`).

```ts
// Sana-Sprint (Apache-2.0): 2 steps at 1024 x 1024 by default; Gemma 2 in 4 bits fits a browser tab.
const sana = await loadImageModel("Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers", { textQuant: "q4" });
const image = await sana.generate("a red fox in a snowy forest", { size: 512, seed: 42 });
``` `generateImage(prompt, { model, ...options })` loads `model` (a repository id, default `DEFAULT_IMAGE_MODEL`, or a loaded `ImageModel`) on first use and keeps it; `unloadAll()` (or `unloadImageModels()`) frees it. `encodePng(width, height, rgba)` encodes pixels as PNG.

The AI SDK provider has `webslm.imageModel(id)` for `generateImage` from `ai` (see [AI SDK](#ai-sdk)).

## React

```tsx
import { useLLM } from "webslm-react";

const { ask, stream, chat, status, progress, error } = useLLM(); // or useLLM("Qwen/Qwen3-0.6B")
```

See [webslm-react](https://www.npmjs.com/package/webslm-react).

## AI SDK

`webslm/ai-sdk` is a provider for the [AI SDK](https://ai-sdk.dev) (`ai` v7, language model specification v4): `generateText`, `streamText`, `useChat` and everything else built on it run on a model in the page, with no server.

```sh
npm install webslm ai
```

```ts
import { webslm } from "webslm/ai-sdk";
import { generateText, streamText } from "ai";

const { text, usage } = await generateText({
  model: webslm("HuggingFaceTB/SmolLM2-360M-Instruct"),
  prompt: "Write a haiku about the sea",
});

const result = streamText({ model: webslm("Qwen/Qwen3-0.6B"), prompt: "Is 97 prime?" });
for await (const part of result.fullStream) {
  if (part.type === "reasoning-delta") console.log("thinking:", part.text);
  if (part.type === "text-delta") document.body.append(part.text);
}
```

The model is downloaded (once, into the cache) and loaded on the first call, then kept: every `webslm(id)` with the same id and load options shares it, and calls run one after the other. Load it earlier to show progress:

```ts
const model = webslm("Qwen/Qwen3-0.6B", { quant: "q4", think: false });
await model.load({ onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes) });
model.info; // ModelInfo once loaded
await model.unload(); // or webslm.unloadAll()
```

`webslm(modelId, settings)` takes the [load options](#load-a-model-and-chat) of `loadModel` (`device`, `quant`, `revision`, `token`, `contextLength`, `worker`, `cacheDir`, `deterministic`, `onProgress`...) and call defaults: `think`, `maxTokens`, `temperature`, `topK`, `topP`, `minP`, `repetitionPenalty`, `thinkingBudget`, `templateKwargs`. `createWebslm({ loadOptions, engine })` makes a provider with its own defaults and model cache; `engine` is what loads the models (webslm's `loadModel` by default).

| AI SDK | webslm |
| ------ | ------ |
| `maxOutputTokens`, `temperature`, `topP`, `topK`, `presencePenalty`, `frequencyPenalty`, `seed`, `stopSequences`, `abortSignal` | passed to the engine; unset sampling options are the model card's for the [curated models](#sampling-defaults), else the checkpoint's (`temperature` else 0.7) |
| `reasoning` | `"none"` turns thinking off (`enable_thinking: false`), any other level on, with a `thinkingBudget` of 128 (`minimal`), 512 (`low`) or 2048 (`medium`) tokens; reasoning comes back as reasoning parts |
| `providerOptions.webslm` | `think`, `maxTokens`, `temperature`, `topK`, `topP`, `minP`, `repetitionPenalty`, `thinkingBudget`, `templateKwargs` for one call |
| `usage` | prompt tokens (`cacheRead`: tokens served from the KV cache of earlier turns) and generated tokens |
| `finishReason` | `stop` (end of turn or a stop sequence), `length` (`maxOutputTokens` or a full context), `other` (raw: `rawFinishReason`) |
| `providerMetadata.webslm` | `backend`, `timeToFirstTokenMs`, `tokensPerSecond` |
| `responseFormat: { type: "json", schema }` | constrained decoding (`schema`, or `json` without one), the schema also given in the system prompt; a schema with keywords the engine cannot enforce (`anyOf`, `minLength`, `format`...) falls back to any JSON object (a `compatibility` warning) |
| `tools` with `toolChoice` forcing one function tool (`{ type: "tool" }`, or `"required"` with a single tool) | the tool's input, constrained to its schema, comes back as a tool call (`finishReason: "tool-calls"`), so `generateText` runs the tool |
| other `tools` (`"auto"`, several tools, a schema the engine cannot enforce) | an `unsupported` warning, the model answers with text; `toolChoice: "none"` ignores them |

Prompts are user and assistant text parts, text documents (`file` parts whose data is text), and images and videos for [vision-language models](#images-and-video): `file` parts of type `image/*` or `video/*` whose data is bytes, base64 or a URL. Other files are refused. Tool calls and results of earlier turns are sent as plain text. Consecutive messages of one role are merged. A multi-turn conversation reuses the KV cache, so each call only processes the new messages.

Encoders are AI SDK embedding models (specification v4), behind `embed` and `embedMany`:

```ts
import { webslm } from "webslm/ai-sdk";
import { cosineSimilarity, embedMany } from "ai";

const { embeddings, usage } = await embedMany({
  model: webslm.embeddingModel("sentence-transformers/all-MiniLM-L6-v2"),
  values: ["sunny day at the beach", "rainy afternoon in the city"],
});
console.log(cosineSimilarity(embeddings[0], embeddings[1]), usage.tokens);
```

`webslm.embeddingModel(modelId, settings)` takes the load options too, and `pooling`, `normalize` (instead of the model's, also per call in `providerOptions.webslm`) and `maxEmbeddingsPerCall` (default 256: `embedMany` splits longer lists). `dimensions` other than the model's own come back as an `unsupported` warning; `usage.tokens` counts the tokens read. A language model id rejects with `UNSUPPORTED_TASK`.

Text-to-image models come from `webslm.imageModel(id, settings)` (see [image generation](#image-generation)), an image model of specification v4 for `generateImage` from `ai`:

```ts
import { generateImage } from "ai";
import { webslm } from "webslm/ai-sdk";

const { images, providerMetadata } = await generateImage({
  model: webslm.imageModel("IDKiro/sdxs-512-dreamshaper"),
  prompt: "a red fox in the snow",
  n: 2, // generated one after the other, seeds `seed` and `seed + 1`
  seed: 7,
  size: "512x512", // or aspectRatio: "16:9" (the longer side 512 pixels)
  providerOptions: { webslm: { steps: 1, guidance: 0, negativePrompt: "blur" } },
});
images[0].uint8Array; // PNG
providerMetadata.webslm.images; // [{ seed, width, height, timeMs }, ...]
```

`settings` are the load options of `loadImageModel` and the defaults `steps`, `guidance` and `negativePrompt`; image models of one id and the same load options share the loaded model. Image files and masks (editing) are not supported (an `unsupported` warning). `createWebslm({ imageEngine })` replaces what loads them.

Whisper checkpoints are transcription models, behind `transcribe`:

```ts
import { transcribe } from "ai";

const { text, language, segments, durationInSeconds } = await transcribe({
  model: webslm.transcriptionModel("openai/whisper-tiny"),
  audio: await fetch("/speech.mp3").then((r) => r.arrayBuffer()),
});
```

`webslm.transcriptionModel(modelId, settings)` takes the load options too, and `language`, `task` (`"transcribe"` or `"translate"`) and `maxNewTokens` (also per call in `providerOptions.webslm`). Segments are the 30 s windows; word timestamps come back as an `unsupported` warning. Other model ids reject with `UNSUPPORTED_TASK`.

`CURATED_MODELS` (also exported by `webslm`) lists checkpoints known to run well, with the sampling their model cards recommend, for a model picker; `searchModels` finds others on the Hub. `ai` and `@ai-sdk/provider` are optional peer dependencies: the main `webslm` entry does not need them. The demo's [AI SDK page](https://webslm.maxgfr.fr/ai-sdk.html) (`apps/demo/src/ai-sdk.ts`) is a complete example.

## Embeddings

Encoders (embedding models) load with `loadModel` like language models, and answer `embed` instead of `chat`: BERT and MiniLM (`sentence-transformers/all-MiniLM-L6-v2`), ModernBERT and its descendants (`jhu-clsp/ettin-encoder-17m`, `jhu-clsp/mmBERT-small`) and model2vec static embeddings (`minishlab/potion-base-2M`).

```ts
import { loadModel } from "webslm";

const model = await loadModel("sentence-transformers/all-MiniLM-L6-v2");
const { vectors, dimensions, tokens } = await model.embed(["A cat sleeps.", "A kitten naps."]);
const cosine = vectors[0].reduce((s, v, i) => s + v * vectors[1][i], 0); // normalized: the dot product
model.info().embedding; // { dimensions: 384, pooling: ["mean"], normalize: true, maxLength: 256 }
```

Vectors are pooled and normalized as the checkpoint's sentence-transformers files say (mean pooling and no normalization for a plain checkpoint); `embed(texts, { pooling, normalize })` overrides both for one call (`"cls"`, `"mean"`, `"max"`, `"mean_sqrt_len_tokens"`, `"weightedmean"`, `"lasttoken"`). `vectors` are views on one `Float32Array` (`data`), and `tokens` counts the tokens read from each text: texts longer than `maxLength` are cut. Without `quant`, an encoder loads in f32 (`quant: "q8"` moves the vectors by about 1e-3), on the CPU under `device: "auto"`. The embeddings match sentence-transformers and model2vec within 1.3e-6 of the largest value, in the WebAssembly engine, natively and on the GPU (see the [repository README](../../README.md#embeddings)). `chat`, `generate`, sessions and adapters reject on an encoder with `UNSUPPORTED_TASK`, and `embed` on a language model; `searchModels` and `checkModel` mark embedding models with `embedding: true` (supported when their `model_type` is one of `ENCODER_MODEL_TYPES`).

## Typed decisions

```ts
const model = await loadModel("mgoeckel/oscar-1-17m");
const [result] = await model.decide({
  state: "A parcel arrived damaged.",
  questions: [{ type: "choice", question: "Requested remedy?", options: ["refund", "replacement"] }],
});
console.log(result.probs, result.choice, result.confidence, result.calibrated);
```

`choice` returns a zero-based winning option and confidence, `score`
returns the expected zero-based level of its ordered options, and `noul`
takes no options and returns `pTrue` (false then true). Every result has
a `Float32Array` of probabilities and a `calibrated` flag. Inspect
`model.info().decision` to discover the capability and temperatures. The
head runs on CPU or GPU, in native Node and WebAssembly; each call is one
worker request, irrespective of the number of questions.

A causal LM can explicitly use `model.decide(request, { mode: "lm-scoring" })`
instead. `reduction: "mean"` is optional (default `"sum"`). This mode
uses log-probabilities of scored continuations, not generated text or a
trained decision head, and is uncalibrated unless the checkpoint declares
temperatures fitted specifically for LM scoring. Calls leave existing sessions
untouched. A headless model without opt-in rejects with `INVALID_ARGUMENT`.

See the [repository README](../../README.md#typed-decisions-system-one) for
checkpoint formats, licenses, measurements and reference tests.

## Speech recognition

Whisper checkpoints (`openai/whisper-tiny`, `whisper-tiny.en`, `whisper-base`...) load with `loadModel` and answer `transcribe`: the text, its language, and one segment per 30 s window.

```ts
import { loadModel } from "webslm";

const model = await loadModel("openai/whisper-tiny");
const recording = await fetch("/speech.webm").then((r) => r.blob()); // or a File, an ArrayBuffer, a Uint8Array
const { text, language, duration, segments } = await model.transcribe(recording, {
  onToken: (piece) => output.append(piece), // the text as it is generated
});
await model.transcribe(samples, { sampleRate: 48000, language: "fr", task: "translate" }); // PCM, into English
model.info().speech; // { sampleRate: 16000, melBins: 80, windowSeconds: 30, multilingual: true, languages: ["en", "zh", ...] }
```

`audio` is mono PCM (`Float32Array`, at `sampleRate`, 16 kHz by default; other rates are resampled) or an audio file (`ArrayBuffer`, `Uint8Array` or `Blob`). WAV files are decoded by the engine everywhere; in a page, other formats (MP3, Ogg, WebM, M4A, whatever the browser plays) are decoded with Web Audio (`OfflineAudioContext`, at 16 kHz, mixed down to mono; `decodeAudio(file)` does it alone). In Node, pass PCM or WAV, and convert other formats with ffmpeg (`ffmpeg -i in.mp3 -ac 1 -ar 16000 out.wav`). `language` is a code (`"en"`), an English name (`"french"`) or a token (`"<|fr|>"`), detected from the first window when absent (English-only checkpoints take English only); `task: "translate"` translates into English; `maxNewTokens` caps each window; `signal` stops the transcription (`ABORTED`). Without `quant`, a speech model loads in f32. The greedy tokens are those of `transformers` exactly, in the WebAssembly engine, natively and on the GPU (see the [repository README](../../README.md#speech-recognition)). Other calls reject on a speech model with `UNSUPPORTED_TASK`, and `transcribe` on other models; `searchModels` and `checkModel` mark Whisper repositories with `speech: true` (`SPEECH_MODEL_TYPES`).

## Advanced API

The simple API above is built on `loadModel`, `Model` and `Session`, which expose every option.

```ts
import { loadModel } from "webslm";

const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", {
  quant: "q8", // "q8" (default), "q4" (experimental) or "f32"
  onProgress: (p) => console.log(p.phase, p.file, p.overallLoadedBytes, p.overallTotalBytes),
});

const stream = model.chat([{ role: "user", content: "Write a haiku about the sea." }], {
  maxTokens: 256,
  temperature: 0.7,
  topP: 0.9,
});
for await (const delta of stream) document.body.append(delta);
const { tokensPerSecond, timeToFirstTokenMs, finishReason } = await stream.result;

const text = await model.generate("What is the capital of France?"); // whole answer
await model.unload();
```

On WebGPU the result also holds `decodeDispatches`, the kernel dispatches recorded for the tokens after the first (`decodeDispatches / (generatedTokens - 1)` per decoded token; see [dispatches per decoded token](../../README.md#dispatches-per-decoded-token)).

`chat` reuses the session's cache across turns, so a follow-up only processes the new message. Stop a stream with `stream.stop()`, by breaking out of the loop, or with `signal`. Sampling options left unset come from the model card for the [curated models](#sampling-defaults), else from the checkpoint's `generation_config.json` (`model.info().generationConfig`) when it enables sampling, else decoding is greedy; `temperature: 0` is greedy. Chat template variables go through `templateKwargs`, e.g. `{ enable_thinking: false }` for Qwen3. Output is returned as generated, `<think>` blocks included.

### Sampling defaults

The checkpoints of SmolLM2, LFM2.5 and Qwen3.5 ship no sampling settings, and Qwen3's are those of its thinking mode, so the curated models (`CURATED_MODELS`) start every generation from what their model cards recommend instead; options a call sets override the matching fields, and `temperature: 0` turns them off (greedy decoding):

| Model | Answering directly | Thinking |
| --- | --- | --- |
| SmolLM2 135M, 360M | temperature 0.2, top-p 0.9 | |
| LFM2.5 350M | temperature 0.1, top-k 50, repetition penalty 1.05 | |
| Qwen3 0.6B | temperature 0.7, top-p 0.8, top-k 20 | temperature 0.6, top-p 0.95, top-k 20 |
| Qwen3.5 0.8B | temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 | temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5 |
| LFM3 1.7B | temperature 0.1, top-k 50, repetition penalty 1.1 | |

The thinking column applies when `templateKwargs.enable_thinking` (the simple API's `think`) is `true`, or unset for the models that think by default (Qwen3, LFM3). Other checkpoints of these families (`model_type` `qwen3`, `qwen3_5`, `lfm2`, `lfm3`) get their family's settings when their `generation_config.json` does not ask for sampling; any other checkpoint uses its `generation_config.json`. `recommendedSampling(repoOrCheckpoint, think?)` returns the settings (`undefined` when there are none) and `RECOMMENDED_SAMPLING` is the table: the Rust engine's (`crates/webslm-core/src/recommended_sampling.json`), so `webslm run`, `webslm chat` and `webslm serve` pick the same settings.

Bigger models use the conversation better: on a three-turn chat ("My name is Ana and I live in Lisbon.", "What is my name?", "Which city do I live in?") decoded greedily, the SmolLM2 checkpoints repeat their first answer, LFM2.5 350M answers "Ana" and "Lisbon", Qwen3.5 0.8B recalls the name; `transformers` gives the same answers, token for token (`test/chat-wasm.test.ts`).

## Generation controls

Every generation (`chat`, `generate`, and the simple API's options) takes these controls:

```ts
const city = await model.generate("Describe Paris.", {
  schema: {
    type: "object",
    properties: { name: { type: "string" }, population: { type: "integer" } },
    required: ["name"],
  },
});
JSON.parse(city); // always valid, follows the schema

const stream = model.chat(messages, {
  stop: ["\nUser:"], // matched across token boundaries, never emitted in part
  stopTokens: [42], // token ids that end the generation
  temperature: 0.8,
  seed: 7, // same seed and options: same tokens
  presencePenalty: 0.5,
  frequencyPenalty: 0.2,
  logprobs: 5, // log-probability of each token and of the 5 most likely ones
  thinkingBudget: 256, // Qwen3: close <think> after 256 tokens, then answer
  loopDetection: true, // stop with finishReason "loop" on repetition
  contextShift: true, // drop the oldest tokens instead of stopping when the context is full
  onToken: (t) => {
    console.log(t.id, t.text, t.logprob, t.topLogprobs, t.forced);
    return t.text !== "."; // false stops right after this token
  },
  onPrefill: ({ done, total }) => console.log(`prompt ${done}/${total}`),
  signal, // aborts, also in the middle of a long prompt
});
```

- **JSON**: `json: true` constrains the output to a JSON object; `schema` to a JSON Schema subset: `type` (or a list, whose entries must be unique as JSON Schema requires), `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum`, `const`. Properties come in any order; an object with `properties` only accepts those unless `additionalProperties` says otherwise. `enum` and `const` values that the other keywords of the same schema refuse are left out; a schema that refuses all of them is rejected. Keywords that cannot be enforced (`pattern`, `format`, `minimum`, `minLength`, `anyOf`, `$ref`...) are rejected with `INVALID_ARGUMENT`. Whitespace runs are capped at 24 characters. Generation ends when the document closes; `maxTokens` can still cut it. A reasoning block before the JSON stays free.
- **Log-probabilities** are the model's own (before temperature, penalties and constraints). Without them, and without other controls that need every logit (penalties, JSON), greedy and top-k sampling read back only the best candidates (the fast path on WebGPU).
- **Speculative decoding**: `speculative: "auto"` (or a number of tokens from 1 to 15; `true` is `"auto"`) guesses the next tokens from the text so far (an n-gram model over the prompt, earlier turns and the answer; no draft model) and checks them all in one forward pass. Each token is sampled as plain decoding samples it, so greedy answers, and seeded answers on the same backend, are the same tokens as with `"off"`. It pays off when the answer copies its context (code edits, extraction, summaries that reuse the wording) and mostly on WebGPU, where a pass over a few positions costs little more than one. `"auto"` measures the device and the acceptance, and stops guessing when it does not pay. `speculative: "mtp"` (or `"mtp:N"`, a fixed number of drafts) drafts with Qwen3.5's multi-token prediction head instead. The head is a small extra layer of the checkpoint, loaded only with the load option `mtp: true`. It also guesses free-form text, and when it is loaded `"auto"` uses it where the n-gram drafts do not pay. The result reports `speculativePasses`, `draftedTokens` and `acceptedTokens`. It is not combined with `logprobs`, `json` / `schema` or logits processors. See [speculative decoding](../../README.md#speculative-decoding) for measurements.
- **`onToken`** returning `false` stops the generation at that token: the result ends there, even if the worker had computed more.

Sessions can reuse one computed prefix for several continuations:

```ts
const session = await model.session();
const prefix = await model.tokenize(await model.renderChat([{ role: "user", content: "Capital of France?" }]));
const [paris, lyon] = await session.scoreContinuations(prefix, [
  await model.tokenize("Paris."),
  await model.tokenize("Lyon."),
]); // Float32Array of per-token log-probabilities; the prefix runs once
const fork = await session.fork(); // a copy of the cache: continue in two directions
await session.shiftContext(32, 512); // drop 512 positions after the first 32, recompute the rest
```

Several models can share one worker (one WebAssembly instance and thread pool):

```ts
import { createEngine, loadModel } from "webslm";

const engine = await createEngine();
const small = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", { engine });
const large = await loadModel("Qwen/Qwen3-0.6B", { engine });
await small.unload(); // frees the model, keeps the engine
await engine.terminate();
```

## Sources

```ts
type ModelSource =
  | { hub: string; revision?: string; hubUrl?: string; file?: string } // a plain string is a hub repo id
  | { files: Record<string, Blob | ArrayBuffer | Uint8Array>; file?: string } // "config.json", "tokenizer.json", "model.safetensors", "model.gguf"...
  | { fetch: (path: string, range?: [number, number]) => Promise<ArrayBuffer | Uint8Array | null>; file?: string };
```

- **Hub**: the revision (default `main`) is resolved to a commit sha, every needed file is downloaded fully into the cache under `webslm/{repo}/{sha}/`, and the engine reads ranges from there. A later load of the same revision makes no request at all; delete the cached model (or pass a newer revision) to pick up new commits. Pass `token` in the options for gated or private repositories; it is only sent to `hubUrl`.
- **Files**: bytes the page already holds (an upload, IndexedDB, a training job's output).
- **Fetch**: a custom store. `range` is `[start, end)`. Return `null` for a missing file: optional files such as `generation_config.json` are probed.

`file` names a GGUF file of the source to load instead of safetensors weights, e.g. `{ hub: "bartowski/SmolLM2-135M-Instruct-GGUF", file: "SmolLM2-135M-Instruct-Q8_0.gguf" }`: only that file (and the repository's tokenizer files, if any) is downloaded, its metadata gives the configuration, the tokenizer (unless a `tokenizer.json` sits next to it) and the chat template. A hub repository or `files` holding GGUF files and no safetensors loads its preferred GGUF file (Q8_0, else Q4_K_M, Q4_0...) without `file`; a `fetch` source needs it. The files already in the cache do not change that choice: when only another one is there, the Hub is asked and the preferred one downloaded; without network access the cached one runs, and `info().fileNote` says which and why. A GGUF source loads in the format of its matrices unless `quant` says otherwise: a Q8_0 file runs as Q8_0 with its blocks unchanged. Checkpoints written by `webslm export --quant q8` (Q8_0 matrices stored as an `I8` and an `F16` tensor each) load the same way, at Q8_0 size. See [GGUF and pre-quantized checkpoints](../../README.md#gguf-and-pre-quantized-checkpoints) for the tensor types and architectures. `searchModels` lists GGUF repositories of supported architectures (`gguf: true`).

`model.info()` lists every file read with its SHA-256, so an application can check what it runs.

## LoRA adapters

PEFT LoRA adapters, as published on the Hub (`adapter_config.json` and `adapter_model.safetensors`), from the same kinds of sources as models (a repo id, `{ hub }`, `{ files }` or `{ fetch }`):

```ts
// Applied as the model loads (also with the simple API: `load(model, { adapter })`).
const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", {
  adapter: "user/my-lora",
  adapterScale: 1, // default
  adapterMode: "unmerged", // default; or "merged"
});
model.info().lora; // { modules: ["model.layers.20.self_attn.q_proj", ...], scale, rank, mode, baseModel, repo, revision }

// Later: swap to another adapter, then back to the base model.
await model.applyAdapter({ files: { "adapter_config.json": config, "adapter_model.safetensors": weights } }, { scale: 0.5 });
await model.removeAdapter();
```

With `s = (lora_alpha / r) · scale` (`lora_alpha / sqrt(r)` with `use_rslora`), `adapterMode` (set at load, for every adapter of the model) chooses how an adapter runs:

- `"unmerged"` (the default): every adapted layer adds the delta in f32 beside the weights, `y = W·x + s·B(A·x)`, as `peft` computes it. The weights and the adapter each keep their precision: `quant: "q8"` with `activations: "f32"` on a checkpoint whose matrices hold exact Q8_0 values gives the logits of `quant: "f32"` with the same adapter, bit for bit on the CPU. `applyAdapter` and `removeAdapter` only upload or drop the adapter's small f32 factors. Decoding pays two small matmuls per adapted layer (on SmolLM2-135M with one thread, 3 to 5% of the decode speed of Q8_0 and Q4 weights, under 1.5% with f32 weights or f32 activations).
- `"merged"`: `W' = W + s·B·A` is merged into the matrices it targets in f32 before quantization, so decoding runs at the base model's speed, but quantization rounds the adapter's delta with the weights. `applyAdapter` reads the affected base matrices again from the model's source (the cache for Hub models; a `fetch` source is called again).

`target_modules` (names, a regular expression or `"all-linear"`), `exclude_modules`, `layers_to_transform`, `layers_pattern`, `rank_pattern` and `alpha_pattern` are honoured. `applyAdapter` replaces the previous adapter; `removeAdapter` restores the base model exactly (bit-identical logits). An adapter that does not fit the model rejects with `INVALID_ADAPTER` and leaves the model unchanged; DoRA, LoRA biases and `modules_to_save` are refused. Every session starts over at its next call after a change.

## Training

`model.train` trains LoRA factors (or dense deltas) of chosen layers of a llama-like model (Llama, SmolLM2) on token sequences, everything else frozen, and resolves to the trained delta as PEFT adapter files, which `applyAdapter` loads at any scale:

```ts
const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct");
const controller = new AbortController();
const result = await model.train({
  steps: 100,
  params: { method: "lora", rank: 8, alpha: 16, targets: ["q_proj", "v_proj"], layers: [26, 27, 28, 29] },
  optimizer: { lr: 1e-3, warmupSteps: 10, schedule: "cosine", weightDecay: 0, maxNormRatio: 0.05 },
  dataset: notes.map((text) => ({ text })), // or { ids, weights?, teacher? }
  batchSize: 8,
  loss: { ce: 1 },
  device: "auto", // WebGPU when there is one
  onStep: ({ step, loss, lr, timeMs }) => console.log(step, loss, lr, timeMs),
  signal: controller.signal,
});
result.files; // { "adapter_config.json": Uint8Array, "adapter_model.safetensors": Uint8Array }
result.trainableParameters; // 61440
await model.applyAdapter({ files: result.files }, { scale: 0.5 }); // base + 0.5 · delta
```

- `params`: `method` `"lora"` (default; `rank` 8, `alpha` twice the rank) or `"full"` (a dense delta of each whole matrix, exported as exact full-rank factors), `targets` (`"q_proj"`, `"k_proj"`, `"v_proj"`, `"o_proj"`, `"gate_proj"`, `"up_proj"`, `"down_proj"`, `"attention"`, `"mlp"`, `"all"`: the default) and `layers` (default: all).
- Data: `dataset` (one group, with `batchSize`, 8 by default, and `loss`) or `groups` (several, each with `examples`, `batchSize`, `weight`, `loss` and `sampling`: `"random"`, `"sequential"` or one weight per example). An example has `ids` (or `text`, tokenized with special tokens), optional per-prediction `weights` (`ids.length - 1` values) and an optional `teacher` for the KL term: `"base"` (the model without the delta), `{ k, ids, probs }` (the teacher's top `k` tokens of each prediction; the remaining mass forms a tail bucket) or `{ logits }`.
- `loss`: `ce · cross-entropy + kl · KL(teacher ‖ model)` (defaults `ce: 1`, `kl: 0`), averaged over tokens, or with `reduction: "sequence"` summed per sequence and averaged over sequences.
- `optimizer`: AdamW (`lr` 5e-4, `beta1` 0.9, `beta2` 0.999, `eps` 1e-8, `weightDecay` 0, as `torch.optim.AdamW` computes it), `warmupSteps` then `schedule` (`"cosine"`, `"linear"`, `"constant"`), and `maxNormRatio`, which scales back after each step every matrix whose delta exceeds that fraction of the base matrix's norm.
- `microBatch` (tokens per micro-batch; a step sums their gradients), `checkpointing` (default `true`), `seed`, `format` (`"peft"`, the default, or `"dense"`: `delta.safetensors`) and `baseModel` (the adapter's `base_model_name_or_path`, default the model's repository).

Training loads its own f32 copy of the weights from the model's source (the Hub cache, `files` or `fetch`), so it needs a safetensors checkpoint and memory for the weights in f32, the trained parameters four times, and the activations of one micro-batch (see the [repository README](../../README.md#on-device-training) for the memory strategy, the accuracy against PyTorch and step times). The model itself is unchanged until the files are applied. `signal` stops training before the next step (`ABORTED`); other architectures reject with `UNSUPPORTED_MODEL`. In Node, training runs on the native engine (Metal, Vulkan, DX12 or the native CPU kernels).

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

Attention caches rewind for free. Models with recurrent layers (LFM2 and LFM3 short convolutions, Qwen3.5 Gated DeltaNet, LFM3's sliding-window ring buffers) cannot rewind their state, so `truncate(n)` recomputes it from the latest checkpoint before `n`, or from the start. `chat` checkpoints those layers where the history ends and at the end of the prompt, so the next turn of a conversation resumes there even when the template renders the last answer differently (Qwen3.5 drops reasoning blocks): it only computes the new turn.

## Hub helpers and cache

```ts
import { searchModels, checkModel, fitModel, listCachedModels, deleteCachedModel, cacheUsage } from "webslm";

const results = await searchModels("qwen", { maxParams: 2e9, limit: 20 });
// [{ repo, supported, reason?, gated, params, sizeBytes, modelType, estimatedMemoryBytes }]
const check = await checkModel("Qwen/Qwen3-0.6B"); // config, tokenizer, template, safetensors headers by Range
check.memory?.q8; // { weights, kvCache, activations, total, largestBuffer, kvLayers, ... } at the context length

const fit = await fitModel("LiquidAI/LFM3-1.7B", { contextLength: 8192 });
fit.level; // "fits" | "tight" | "too-big" | "unknown"
fit.recommended; // { quant: "q8", device: "webgpu", level: "fits", maxContextLength: 65536 }
fit.devices; // per device: usable memory, fit and longest context per quant
fit.storage; // { neededBytes, availableBytes, fits }
await listCachedModels();
await deleteCachedModel("Qwen/Qwen3-0.6B");
await cacheUsage(); // { usedBytes, originUsageBytes, quotaBytes, persisted }
```

`fitModel` estimates the memory of each weight format from `config.json` and the safetensors headers (no weights are downloaded): the weights in their load format, the KV cache layer by layer at `contextLength` (full attention grows with the context, sliding-window layers keep a ring of `2 × window - 1` positions, convolution and Gated DeltaNet layers a fixed state) and the activations of a prefill, the same numbers as the Rust engine's estimate (`estimateModelMemory` gives them for any config and tensor shapes). It compares them with what the environment reports: `navigator.deviceMemory` less a reserve for the browser and the OS, the 4 GiB a WebAssembly memory can address (the CPU engine), the largest buffer of the WebGPU adapter, and `navigator.storage.estimate()` for the download (`getBrowserResources()` reads them, `fitParams(params, resources)` gives a quick verdict from a parameter count, as search results carry no config). A model fits below 80% of the usable memory and is tight up to 100%. Browsers round `deviceMemory` down and cap it (8 GiB in Chromium), and do not report GPU memory, so the verdict is conservative.

### Converted-weight cache

Loading a hub model in `"q8"` or a 4-bit format converts its BF16 checkpoint as it loads. The converted weights are stored next to the download (`<repo>/<sha>/quantized/<format>/weights.webslmq`, in OPFS or the Node cache directory, in the command-line tool's file format), and later loads read them instead of converting again. In Node (WebAssembly, one thread, Apple M5), from the cache:

| Model, Q8_0 | Converting | From the converted weights |
| --- | --- | --- |
| SmolLM2 135M | 0.6 to 0.8 s | 0.11 s |
| LFM2.5 350M | 1.4 to 1.6 s | 0.26 s |
| Qwen3 0.6B | 2.4 to 2.7 s | 0.51 to 0.54 s |
| Qwen3.5 0.8B | 3.2 to 3.5 s | 0.62 to 0.77 s |

The first load writes the file as it converts (0.1 to 1.8 s more, once). Each weight carries a CRC-32 and the file a versioned header and the repository, commit and format it was converted from: a file that does not match, or that fails a check, is converted again and rewritten. Weights a file does not hold (the multi-token prediction head of a load with `mtp: true` after a plain load) are converted on each such load and leave the file in use. `info().weightCache` says what a load did (`{ status: "hit" | "written" | "failed" | "off", bytes }`); `weightCache: false` in the load options, or `WEBSLM_QUANT_CACHE=0` in Node, turns it off. Float formats (`"f32"`), sources other than the hub and the Cache API (which keeps a file in memory until it is complete) are not cached. `deleteCachedModel` removes the converted weights with the model, and `listCachedModels` counts them in its sizes.

### Prefix KV cache

```ts
import { loadModel, clearPrefixCache, prefixCacheUsage } from "webslm";

const model = await loadModel("HuggingFaceTB/SmolLM2-360M-Instruct", { prefixCache: true });
const manual = { role: "system", content: longManual };
const answer = await model.chat([manual, { role: "user", content: "How do I reset it?" }]).result;
// After a reload, in another session or another tab, the same system prompt is not computed again:
answer.restoredTokens; // prompt tokens loaded from the prefix cache (0 on the first run)

await prefixCacheUsage(); // { entries, bytes }
await clearPrefixCache();
```

`prefixCache: true` (or `{ maxBytes }`) stores the state of the model at block boundaries of prompts (multiples of 64 tokens, from 128 on: the end of the system prompt, of the history before the last message, and of the prompt) and loads the longest stored prefix of a later prompt instead of computing it again: KV caches, sliding-window rings, and the convolution and Gated DeltaNet states of LFM2 and Qwen3.5. Entries live in `prefix-kv/` of the cache: OPFS in browsers, `<cacheDir>/prefix-kv` in Node, the directory the native engine and `webslm run --prefix-cache` use. They are keyed by a SHA-256 of the tokens and of what changes the values (the repository and commit, the weight format, the KV cache settings, the engine, its WebAssembly build and kernels, deterministic mode); each carries a versioned header and a CRC-32, and one that does not match is computed again. Weights read through a custom `fetch` have no commit or hash to tell them apart: their entries serve the load that stored them only. With an f32 KV cache a hit generates the same tokens as a run without the cache, bit for bit. Off by default; the WebAssembly engine keeps at most `maxBytes` (default 1 GB) and removes the entries least recently used past it; the native engine defaults to 4 GB on disk with a 256 MB copy in the process's memory (`memoryBytes`). Tabs, workers and processes can share the entries: an entry is written to a temporary file and moved into place (in Node, and in OPFS where the browser has `FileSystemHandle.move`; elsewhere a `<key>.pending` marker hides it until it is whole), so a reader never sees part of one, and files of writers that died are removed an hour later. Eviction follows the last use by any of them: in Node, the modification time of the files, which reads touch (as the native engine does); in browsers, a shared index of last uses (`prefix-kv/index.json`, rebuilt from the files when it disagrees with them) and a `BroadcastChannel` that tells the other tabs of reads, writes and removals at once. SmolLM2-135M in Node (WebAssembly, Q8_0, 315-token prompt): the first token of a new load comes 4 times sooner from the 256 tokens it stored. Prompts with images, video or audio, models with an adapter or with `kvBudget` are not stored; `result.reusedTokens` counts the prompt tokens reused from the session and from the prefix cache.

## Node, Bun and Deno

The same API works in Node 20+ and Bun, as a plain ESM script with no bundler, on the [native engine](#native-engine-in-node) when it is available, else on WebAssembly. The cache is the [command-line tool's](https://github.com/maxgfr/webslm#cache-and-hugging-face-tokens): `WEBSLM_CACHE_DIR`, else `~/Library/Caches/webslm` on macOS, `%LOCALAPPDATA%\webslm\cache` on Windows, `$XDG_CACHE_HOME/webslm` or `~/.cache/webslm` on Linux (`cacheDir` in the options overrides it). It has the same layout, so a model pulled with `webslm pull` loads in Node without a download, and a model downloaded in Node runs with `webslm run`. `WEBSLM_OFFLINE=1` (or `HF_HUB_OFFLINE=1`) forbids network access: models already in the cache load, anything else rejects with `NETWORK`. `HF_ENDPOINT` replaces `https://huggingface.co` (a mirror, or a local stand-in in tests) unless a source gives its own `hubUrl`. The engine runs in a `worker_threads` worker, which does not keep the process alive between calls; pass `worker: false` to run it on the calling thread. Deno 2 runs Hub models as is; for a `files` source of a few hundred megabytes, pass `worker: false` (Deno's `worker_threads` cannot copy buffers that large).

Earlier versions kept the Node cache in `~/.cache/webslm` on macOS and in `%USERPROFILE%\.cache\webslm` on Windows (or `$XDG_CACHE_HOME/webslm` when set), apart from the command-line tool's. webslm does not touch that directory: models in it download again into the new one. To keep them, move the directory when the new one does not exist yet (`mv ~/.cache/webslm ~/Library/Caches/webslm` on macOS), or merge it into the new one and delete it (`rsync -a --ignore-existing ~/.cache/webslm/ ~/Library/Caches/webslm/ && rm -rf ~/.cache/webslm`); or just delete it (`rm -rf ~/.cache/webslm`). Its `native/` directory, the native engine, is downloaded again when needed. With `WEBSLM_CACHE_DIR` set nothing changes.

```ts
import { readFile } from "node:fs/promises";
import { load } from "webslm";

const dir = "./SmolLM2-135M-Instruct";
const files = Object.fromEntries(
  await Promise.all(
    ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"].map(
      async (f) => [f, await readFile(`${dir}/${f}`)] as const,
    ),
  ),
);
const llm = await load({ files });
console.log(await llm.ask("Hello!"));
```

## Native engine in Node

Each release attaches to its [GitHub Release](https://github.com/maxgfr/webslm/releases) a Node-API addon built from the same Rust engine, for `darwin-arm64`, `darwin-x64`, `linux-x64-gnu`, `linux-arm64-gnu` (glibc 2.28 and later), `linux-x64-musl`, `linux-arm64-musl` (Alpine) and `win32-x64-msvc`: `webslm-node-<version>-<platform>.node.gz`, about 5 MB. The npm package carries the SHA-256 of each (`native-manifest.json`). The first time a model loads in Node or Bun, webslm downloads the addon of its platform and version into the cache directory (`<cache>/native/<version>/`), checks both the download and the uncompressed addon against the manifest, and loads it; later runs load it from the cache, offline. Nothing runs at install time. The addon runs hub models instead of the WebAssembly build:

- the native CPU kernels (NEON with dotprod and i8mm, AVX2, AVX-512 VNNI) on every core, capped by the container's CPU quota, instead of WebAssembly SIMD on at most 8 threads;
- the GPU through Metal (macOS), Vulkan or DX12 (Linux, Windows), with the device rules of the command-line tool: `device: "auto"` runs models above ~100M parameters on a hardware GPU that holds them (software rasterizers such as llvmpipe are skipped; the model is sized against the GPU's memory before anything is uploaded), the CPU otherwise; `device: "gpu"` fails with `UNSUPPORTED_DEVICE` when there is no GPU;
- `quant: "auto"` decided against the machine's memory and the GPU's (measured with [sift](https://github.com/maxgfr/sift)), not the 4 GiB of WebAssembly;
- the converted-weight cache in the same file as the command-line tool (`<repo>/<sha>/quantized/<format>/weights.webslmq`), in the same cache directory, so `webslm pull --quant q8` and the package share it.

The API is the same (`load`, `ask`, `stream`, `loadModel`, sessions with `score`, `step`, `fork`, LoRA adapters, the AI SDK provider), and so are the results on the CPU: the quantized kernels are bit-identical across builds, so `q8` gives the WebAssembly engine's greedy tokens, and `f32` the `transformers` goldens (both checked in CI).

```ts
const model = await loadModel("HuggingFaceTB/SmolLM2-360M-Instruct");
model.info().runtime; // "native" (or "wasm")
model.info().backend; // "GPU (native, Apple M5 (Metal))", "CPU (native, neon-i8mm, 10 threads)"...
```

`backend` in the load options picks the engine: `"auto"` (the default) the native one when it is available and the source is a hub model, else WebAssembly, with the reason in `info().runtimeNote`; `"native"` fails with `UNSUPPORTED_DEVICE` when it cannot run; `"wasm"` keeps WebAssembly and downloads nothing. `WEBSLM_BACKEND=native|wasm|auto` sets the default for a whole process (to pin a deployment, or to make an unavailable native engine an error in CI). `files` and `fetch` sources always run on WebAssembly (the native engine reads the cache directory); `files` and `fetch` LoRA adapters work on both. The models run on threads of their own: the JavaScript thread never waits for a token, and several calls on one model interleave token by token. `threads` sizes the CPU pool (default: the available cores, capped by the cgroup CPU quota in a container); the first native load of the process decides it.

WebAssembly runs instead, and `info().runtimeNote` says why, when the native engine is not available: no build for the platform, offline mode (`WEBSLM_OFFLINE=1`) without the addon in the cache, a download that fails or takes more than 30 seconds, a checksum that does not match (the file is then discarded), or a package built from source (it has no manifest). The download goes to `https://github.com/maxgfr/webslm/releases/download/v<version>/`; `WEBSLM_NATIVE_URL` replaces that base (a mirror holding the same files), and behind a proxy, Node's `fetch` uses `HTTPS_PROXY` when `NODE_USE_ENV_PROXY=1` (Node 24; Bun reads it by itself). For an air-gapped or locked-down deployment, put the addon in the cache directory beforehand (`<cache>/native/<version>/webslm-node-<version>-<platform>.node`, the uncompressed release asset) or point `WEBSLM_NATIVE_PATH` at a `.node` file (`cargo xtask build-native --release` builds one into `target/native/<platform>/webslm.node`). Bun loads the addon through its Node-API support. Deno runs on WebAssembly under `"auto"`; `backend: "native"` loads the addon there with `--allow-ffi`. Browser bundles never download or load it.

## CPU builds and deterministic mode

The package ships three WebAssembly builds of the engine and each worker picks the fastest one the environment supports (`selectWasmFlavour()`), unless `wasmFlavour` says otherwise:

- `"threads"`: relaxed SIMD and a pool of Web Workers sharing the module's memory, one per logical core up to 8 (`threads` overrides it). Needs `SharedArrayBuffer`: a cross-origin isolated page (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, or [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker)), or Node.
- `"relaxed"`: SIMD128 and relaxed SIMD, one thread.
- `"simd"`: SIMD128, one thread; runs wherever WebAssembly SIMD does.

`model.info().cpu` reports `{ flavour, kernels, threads, deterministic }` (`flavour: "native"` on the native engine), and `model.info().backend` a readable summary such as `"CPU (wasm, relaxed SIMD, 8 threads)"`. Each worker instantiates one build: the first model loaded in it decides.

`deterministic: true` selects kernels whose results are bit-identical in every build and natively (the `webslm` command-line tool and the Rust crates on x86_64 and aarch64): same weights, prompt and options, same logits, whatever the browser, CPU or thread count. It gives up fused multiply-adds, which costs speed with `f32` weights only; quantized weights run the same kernels either way.

## Bundlers

The workers (the engine's, and the thread pool's) and the `.wasm` modules are referenced with `new Worker(new URL(..., import.meta.url))` and `new URL(..., import.meta.url)`, which Vite, webpack 5, Turbopack, Rollup and esbuild-based tools understand. With Vite, keep webslm out of dependency pre-bundling and emit ES workers:

```ts
// vite.config.ts
export default defineConfig({
  optimizeDeps: { exclude: ["webslm"] },
  worker: { format: "es" },
});
```

Server code that imports webslm must not be bundled: webslm runs from its own files in `node_modules` (Next.js: `serverExternalPackages: ["webslm"]`). Without a bundler, a page can import it from jsDelivr (`https://cdn.jsdelivr.net/npm/webslm@0.21.2/dist/index.js`) or esm.sh (`https://esm.sh/webslm@0.21.2`, without `?bundle`); webslm starts its workers through same-origin `blob:` workers when its files come from another origin. Guides for Next.js, Vite, webpack, Node servers, Bun, Deno and CDNs, each with a tested example: <https://github.com/maxgfr/webslm#frameworks-bundlers-and-runtimes>.

## Errors

Every error is a `WebslmError` with a stable `code`: `ABORTED`, `NOT_FOUND`, `UNAUTHORIZED` (gated repository), `NETWORK`, `UNSUPPORTED_MODEL`, `UNSUPPORTED_TASK` (generating with an encoder, or `embed` on a language model), `UNSUPPORTED_DEVICE`, `INVALID_CHECKPOINT`, `INVALID_ADAPTER`, `NO_CHAT_TEMPLATE`, `INVALID_STATE`, `INVALID_ARGUMENT`, `BUSY`, `DISPOSED`, `READ_FAILED`, `INTEGRITY`, `CACHE`, `WORKER`, `GPU_OUT_OF_MEMORY`, `GPU_DEVICE_LOST`, `GPU_ERROR`, `ENGINE`.

WebGPU reports failures asynchronously; webslm checks the device's error scopes, its uncaptured errors and its lost callback, so a model that does not fit fails instead of producing zeros. Before uploading anything, the weights and KV cache are estimated against the adapter's `maxBufferSize` and `maxStorageBufferBindingSize`: a model that cannot fit rejects with `GPU_OUT_OF_MEMORY` (on `device: "webgpu"`) or loads on the CPU (on `"auto"`, with `deviceNote`). An allocation the device refuses while loading or running rejects with `GPU_OUT_OF_MEMORY`, a lost device (driver reset, GPU removed) with `GPU_DEVICE_LOST`: load the model again.

## License

MIT
