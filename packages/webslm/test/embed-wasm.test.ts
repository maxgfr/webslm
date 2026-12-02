/**
 * Encoders through the WebAssembly engine in Node: all-MiniLM-L6-v2 and
 * potion-base-2M load from bytes (`{ files }`), in f32 by default, and
 * `embed` matches the sentence-transformers and model2vec goldens
 * (`scripts/fixtures/make_encoder_fixtures.py`). Language-model calls
 * reject on an encoder with `UNSUPPORTED_TASK`. Skipped when the wasm build
 * or the checkpoints are missing, like `smoke.test.ts`.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { WasmFlavour } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const flavour = (["relaxed", "simd"] as const).find((f) =>
  existsSync(fileURLToPath(new URL(`packages/webslm/wasm/${f}/webslm_wasm_bg.wasm`, root))),
);

interface Golden {
  readonly repo: string;
  readonly max_length: number;
  readonly pooling: readonly string[];
  readonly normalize: boolean;
  readonly cases: readonly { readonly text: string; readonly input_ids: readonly number[]; readonly embedding: readonly number[] }[];
}

const FILES = [
  "config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "modules.json",
  "sentence_bert_config.json",
  "config_sentence_transformers.json",
  "1_Pooling/config.json",
  "model.safetensors",
];

function golden(key: string): Golden {
  return JSON.parse(readFileSync(fileURLToPath(new URL(`fixtures/golden/encoder_${key}.json`, root)), "utf8")) as Golden;
}

/** The checkpoint's files, when downloaded. */
function files(repo: string): Record<string, Uint8Array> | undefined {
  const dir = new URL(`fixtures/cache/${repo.replace("/", "__")}/`, root);
  if (!existsSync(fileURLToPath(new URL("model.safetensors", dir)))) return undefined;
  const out: Record<string, Uint8Array> = {};
  for (const file of FILES) {
    const path = fileURLToPath(new URL(file, dir));
    if (existsSync(path)) out[file] = new Uint8Array(readFileSync(path));
  }
  return out;
}

/** Largest difference relative to the reference's largest magnitude. */
function relativeError(got: Float32Array, want: readonly number[]): number {
  expect(got.length).toBe(want.length);
  const scale = Math.max(...want.map(Math.abs));
  let diff = 0;
  for (let i = 0; i < want.length; i++) diff = Math.max(diff, Math.abs(got[i]! - want[i]!));
  return scale === 0 ? diff : diff / scale;
}

describe.skipIf(flavour === undefined)("encoders in wasm", () => {
  for (const key of ["minilm", "potion"]) {
    const reference = golden(key);
    const checkpoint = files(reference.repo);
    it.skipIf(checkpoint === undefined)(
      `${key}: embeddings match the reference`,
      async () => {
        const { loadModel, WebslmError } = await import("../src/index.js");
        const model = await loadModel(
          { files: checkpoint! },
          { worker: false, backend: "wasm", wasmFlavour: flavour as WasmFlavour, device: "cpu" },
        );
        try {
          const info = model.info();
          expect(info.quant).toBe("f32");
          expect(info.embedding).toMatchObject({
            pooling: reference.pooling,
            normalize: reference.normalize,
            maxLength: reference.max_length,
          });
          const texts = reference.cases.map((c) => c.text);
          const out = await model.embed(texts);
          expect(out.vectors.length).toBe(texts.length);
          expect(out.dimensions).toBe(info.embedding!.dimensions);
          expect(out.tokens).toEqual(reference.cases.map((c) => c.input_ids.length));
          for (const [i, c] of reference.cases.entries()) {
            expect(relativeError(out.vectors[i]!, c.embedding), c.text).toBeLessThan(1e-5);
          }
          // One text, and per-call options.
          const single = await model.embed(texts[0]!, { normalize: false });
          expect(single.vectors.length).toBe(1);
          // A language-model call is refused.
          await expect(model.generate("x", { maxTokens: 1 })).rejects.toBeInstanceOf(WebslmError);
          await expect(model.generate("x", { maxTokens: 1 })).rejects.toMatchObject({ code: "UNSUPPORTED_TASK" });
        } finally {
          await model.unload();
        }
      },
      120_000,
    );
  }
});
