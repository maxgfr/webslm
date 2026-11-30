/**
 * End-to-end smoke test of the WebAssembly engine in Node: loads
 * SmolLM2-135M-Instruct from `fixtures/cache/` through the `files` source
 * and compares it with the `transformers` golden outputs, like the Rust
 * golden test (32 greedy tokens in f32, at least 16 in q8).
 *
 * Skipped when the wasm build or the checkpoint is missing; download it with
 * `cargo xtask fixtures --models smollm2 --download-only`.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import type { Model } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const golden = fileURLToPath(new URL("fixtures/golden/smollm2.json", root));
const distEntry = fileURLToPath(new URL("packages/webslm/dist/index.js", root));

const FILES = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "model.safetensors",
];

interface GoldenCase {
  name: string;
  messages: { role: string; content: string }[] | null;
  prompt: string;
  input_ids: number[];
  top_logits: [number, number][];
  greedy_ids: number[];
}

const ready = existsSync(wasmFile) && FILES.every((f) => existsSync(checkpoint + f));
if (!ready) {
  console.warn(
    "SKIPPED wasm smoke test: build the wasm (`pnpm build:wasm`) and download the checkpoint (`cargo xtask fixtures --models smollm2 --download-only`)",
  );
}

function files(): Record<string, Uint8Array> {
  return Object.fromEntries(FILES.map((f) => [f, new Uint8Array(readFileSync(checkpoint + f))]));
}

function chatCase(): GoldenCase {
  const cases = (JSON.parse(readFileSync(golden, "utf8")) as { cases: GoldenCase[] }).cases;
  const found = cases.find((c) => c.name === "chat");
  if (found === undefined) throw new Error("no chat case in the golden file");
  return found;
}

async function greedyTokens(model: Model, messages: GoldenCase["messages"]): Promise<number[]> {
  const stream = model.chat(messages ?? [], { maxTokens: 32, temperature: 0, ignoreStopTokens: true });
  for await (const delta of stream) void delta;
  return [...(await stream.result).tokens];
}

function argmax(values: Float32Array, offset = 0, length = values.length): number {
  let best = 0;
  for (let i = 1; i < length; i++) if (values[offset + i]! > values[offset + best]!) best = i;
  return best;
}

describe.skipIf(!ready)("SmolLM2-135M in wasm (Node)", () => {
  const golden = ready ? chatCase() : undefined;
  let f32: Model;

  beforeAll(async () => {
    const { loadModel } = await import("../src/index.js");
    f32 = await loadModel({ files: files() }, { quant: "f32", worker: false });
  }, 120_000);

  afterAll(async () => {
    await f32?.unload();
  });

  it("reports the model and the hashes of the files it read", () => {
    const info = f32.info();
    expect(info.backend).toMatch(/^CPU \(wasm, (SIMD128|relaxed SIMD), \d+ threads?\)$/);
    expect(info.cpu?.deterministic).toBe(false);
    expect(info).toMatchObject({
      modelType: "llama",
      device: "cpu",
      quant: "f32",
      numLayers: 30,
      hiddenSize: 576,
      vocabSize: 49152,
      hasChatTemplate: true,
      stopTokens: [2],
    });
    // `device: "auto"` with a 135M model: WebGPU is wanted but Node has
    // none, so the engine says why it runs on the CPU.
    expect(info.deviceNote).toMatch(/WebGPU unavailable/);
    // Its generation_config.json sets no sampling defaults.
    expect(info.generationConfig).toEqual({});
    const weights = info.files.find((f) => f.file === "model.safetensors");
    expect(weights?.sha256).toBe("5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c");
    expect(info.files.every((f) => /^[0-9a-f]{64}$/.test(f.sha256 ?? ""))).toBe(true);
  });

  it("renders and tokenizes the prompt like transformers", async () => {
    const g = golden!;
    expect(await f32.renderChat(g.messages ?? [])).toBe(g.prompt);
    expect(Array.from(await f32.tokenize(g.prompt))).toEqual(g.input_ids);
    expect(await f32.detokenize(g.input_ids)).toBe(g.prompt);
  });

  it("matches the 32 golden greedy tokens in f32", async () => {
    expect(await greedyTokens(f32, golden!.messages)).toEqual(golden!.greedy_ids);
  }, 120_000);

  it("scores like transformers and step() continues score()", async () => {
    const g = golden!;
    const session = await f32.session();
    const all = await session.score(g.input_ids, { logits: "all", hiddenStates: [0, 30] });
    const vocab = all.vocabSize;
    expect(all.positions).toBe(g.input_ids.length);
    expect(all.logits?.length).toBe(g.input_ids.length * vocab);
    expect(all.hidden[30]?.length).toBe(g.input_ids.length * all.hiddenSize);
    expect(session.length).toBe(g.input_ids.length);
    const lastRow = (g.input_ids.length - 1) * vocab;
    for (const [id, value] of g.top_logits) {
      const ours = all.logits![lastRow + id]!;
      expect(Math.abs(ours - value) <= Math.max(1e-3, 1e-4 * Math.abs(value))).toBe(true);
    }

    // score(N) then step(N+1) equals score(N+1).
    const next = argmax(all.logits!, lastRow, vocab);
    expect(next).toBe(g.greedy_ids[0]);
    const stepped = await session.step(next, { logits: true });
    const reference = await f32.session();
    const whole = await reference.score([...g.input_ids, next], { logits: "last" });
    let maxDiff = 0;
    for (let i = 0; i < vocab; i++) maxDiff = Math.max(maxDiff, Math.abs(stepped.logits![i]! - whole.logits![i]!));
    expect(maxDiff).toBeLessThan(1e-3);

    await session.truncate(4);
    expect(session.length).toBe(4);
    await session.reset();
    expect(session.length).toBe(0);
    await session.dispose();
    await reference.dispose();
  }, 120_000);

  it.skipIf(!existsSync(distEntry))(
    "gives bit-identical deterministic logits in every wasm flavour",
    async () => {
      const { loadModel } = (await import(distEntry)) as typeof import("../src/index.js");
      const flavours = (["simd", "relaxed", "threads"] as const).filter((f) =>
        existsSync(fileURLToPath(new URL(`packages/webslm/wasm/${f}/webslm_wasm_bg.wasm`, root))),
      );
      const ids = golden!.input_ids;
      for (const quant of ["f32", "q8"] as const) {
        let reference: Float32Array | undefined;
        for (const wasmFlavour of flavours) {
          // One worker per load: each instantiates its own flavour.
          const model = await loadModel(
            { files: files() },
            { quant, deterministic: true, wasmFlavour, threads: 4 },
          );
          try {
            const cpu = model.info().cpu;
            expect(cpu).toMatchObject({ flavour: wasmFlavour, deterministic: true });
            expect(cpu?.threads).toBe(wasmFlavour === "threads" ? 4 : 1);
            const session = await model.session();
            const logits = (await session.score(ids, { logits: "last" })).logits!;
            if (reference === undefined) reference = logits;
            else expect(new Uint32Array(logits.buffer)).toEqual(new Uint32Array(reference.buffer));
          } finally {
            await model.unload();
          }
        }
      }
    },
    300_000,
  );

  it.skipIf(!existsSync(distEntry))(
    "matches at least 16 golden tokens in q8, in a worker thread",
    async () => {
      const { loadModel } = (await import(distEntry)) as typeof import("../src/index.js");
      const q8 = await loadModel({ files: files() }, { quant: "q8" });
      try {
        expect(q8.info().quant).toBe("q8_0");
        const tokens = await greedyTokens(q8, golden!.messages);
        let prefix = 0;
        while (prefix < tokens.length && tokens[prefix] === golden!.greedy_ids[prefix]) prefix++;
        expect(prefix).toBeGreaterThanOrEqual(16);

        // A second load of the same files from a custom fetch source gives the same tokens.
        const bytes = files();
        const fromFetch = await loadModel(
          {
            fetch: async (path, range) => {
              const file = bytes[path];
              if (file === undefined) return null;
              return range === undefined ? file : file.subarray(range[0], range[1]);
            },
          },
          { quant: "q8", worker: false },
        );
        try {
          expect(await greedyTokens(fromFetch, golden!.messages)).toEqual(tokens);
        } finally {
          await fromFetch.unload();
        }
      } finally {
        await q8.unload();
      }
    },
    180_000,
  );
});
