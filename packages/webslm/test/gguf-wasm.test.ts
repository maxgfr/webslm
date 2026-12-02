/**
 * GGUF files through the WebAssembly engine in Node: SmolLM2-135M converted
 * by llama.cpp (`scripts/fixtures/make_gguf_fixtures.py`) loads from bytes
 * (`{ files }`) and from a custom store (`{ fetch, file }`), in its own
 * format (Q8_0, no `quant`), with the same logits as the safetensors
 * checkpoint quantized to Q8_0. Skipped when the wasm build or the fixtures
 * are missing, like `smoke.test.ts`.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { ModelSource, WasmFlavour } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const flavour = (["relaxed", "simd"] as const).find((f) =>
  existsSync(fileURLToPath(new URL(`packages/webslm/wasm/${f}/webslm_wasm_bg.wasm`, root))),
);
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const ggufFile = fileURLToPath(new URL("fixtures/cache/gguf/SmolLM2-135M-Instruct-q8_0.gguf", root));
const FILES = ["config.json", "tokenizer.json", "model.safetensors"];
const ready = flavour !== undefined && existsSync(ggufFile) && FILES.every((f) => existsSync(checkpoint + f));

describe.skipIf(!ready)("GGUF in wasm (SmolLM2-135M, llama.cpp's Q8_0 file)", () => {
  const ids = Array.from({ length: 32 }, (_, i) => 3 + ((i * 37) % 500));

  async function run(source: ModelSource, quant?: "q8") {
    const { loadModel } = await import("../src/index.js");
    const model = await loadModel(source, {
      worker: false,
      backend: "wasm",
      wasmFlavour: flavour as WasmFlavour,
      device: "cpu",
      contextLength: 64,
      ...(quant === undefined ? {} : { quant }),
    });
    try {
      const out = await (await model.session()).score(ids, { logits: "all" });
      const text = await model.generate("The capital of France is", { maxTokens: 8, temperature: 0, raw: true });
      return { logits: out.logits!, text, info: model.info() };
    } finally {
      await model.unload();
    }
  }

  it(
    "loads from bytes and from a custom store, with the checkpoint's logits",
    async () => {
      const gguf = new Uint8Array(readFileSync(ggufFile));
      const fromBytes = await run({ files: { "model.gguf": gguf } });
      expect(fromBytes.info.quant).toBe("q8_0");
      const fromFetch = await run({
        fetch: async (path, range) => {
          if (path !== "model.gguf") return null;
          return range === undefined ? gguf : gguf.subarray(range[0], Math.min(range[1], gguf.length));
        },
        file: "model.gguf",
      });
      const files = Object.fromEntries(FILES.map((f) => [f, new Uint8Array(readFileSync(checkpoint + f))]));
      const reference = await run({ files }, "q8");
      expect(Buffer.from(fromBytes.logits.buffer).equals(Buffer.from(reference.logits.buffer))).toBe(true);
      expect(Buffer.from(fromFetch.logits.buffer).equals(Buffer.from(reference.logits.buffer))).toBe(true);
      expect(fromBytes.text).toBe(reference.text);
    },
    240_000,
  );
});
