/**
 * `activations: "f32"` through the WebAssembly engine in Node: SmolLM2-135M
 * from `fixtures/cache/` with every matrix quantized and dequantized in
 * Q8_0 blocks (the f32 checkpoint of a Q8_0 model), loaded as `q8` with f32
 * activations, gives the logits of `quant: "f32"` (issue #40), and still
 * does with a LoRA adapter, which runs unmerged by default (issue #44).
 * Skipped when the wasm build or the checkpoint is missing, like
 * `smoke.test.ts`.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { Activations, AdapterMode, LoraInfo, Quant } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const FILES = ["config.json", "tokenizer.json", "model.safetensors"];
const adapterDir = fileURLToPath(new URL("fixtures/cache/adapters/smollm2-lora-upper/", root));
const ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"];
const adapterReady = ADAPTER_FILES.every((f) => existsSync(adapterDir + f));

const f16round = (Math as { f16round?: (x: number) => number }).f16round;
const ready = existsSync(wasmFile) && FILES.every((f) => existsSync(checkpoint + f)) && f16round !== undefined;

interface TensorEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

/** ggml's Q8_0 quantization of 32 values, then dequantization, in place. */
function q8RoundTrip(block: Float32Array): void {
  const amax = block.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const d = Math.fround(amax / 127);
  const id = d === 0 ? 0 : Math.fround(1 / d);
  const scale = f16round!(d);
  for (let i = 0; i < block.length; i++) {
    const v = Math.fround(block[i]! * id);
    // Half away from zero, like C's roundf.
    const q = Math.sign(v) * Math.round(Math.abs(v));
    block[i] = Math.fround(q * scale);
  }
}

/** The checkpoint in F32, its matrices made Q8_0-exact. */
function q8ExactSafetensors(bytes: Uint8Array): Uint8Array {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength))) as Record<
    string,
    TensorEntry
  >;
  const dataStart = 8 + headerLength;
  const names = Object.keys(header).filter((n) => n !== "__metadata__");
  const tensors: [string, Float32Array, number[]][] = [];
  for (const name of names) {
    const t = header[name]!;
    const count = t.shape.reduce((a, b) => a * b, 1);
    const bits = new Uint32Array(count);
    const values = new Float32Array(bits.buffer);
    const start = dataStart + t.data_offsets[0];
    if (t.dtype === "BF16") {
      for (let i = 0; i < count; i++) bits[i] = view.getUint16(start + 2 * i, true) << 16;
    } else if (t.dtype === "F32") {
      for (let i = 0; i < count; i++) values[i] = view.getFloat32(start + 4 * i, true);
    } else {
      throw new Error(`unexpected dtype ${t.dtype}`);
    }
    const cols = t.shape[t.shape.length - 1]!;
    if (t.shape.length === 2 && cols % 32 === 0) {
      for (let b = 0; b < count; b += 32) q8RoundTrip(values.subarray(b, b + 32));
    }
    tensors.push([name, values, t.shape]);
  }
  const out: Record<string, TensorEntry> = {};
  let offset = 0;
  for (const [name, values, shape] of tensors) {
    out[name] = { dtype: "F32", shape, data_offsets: [offset, offset + 4 * values.length] };
    offset += 4 * values.length;
  }
  let json = JSON.stringify(out);
  json += " ".repeat((8 - (json.length % 8)) % 8);
  const result = new Uint8Array(8 + json.length + offset);
  new DataView(result.buffer).setBigUint64(0, BigInt(json.length), true);
  result.set(new TextEncoder().encode(json), 8);
  let at = 8 + json.length;
  for (const [, values] of tensors) {
    result.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), at);
    at += values.byteLength;
  }
  return result;
}

describe.skipIf(!ready)("f32 activations in wasm (SmolLM2-135M, Q8_0-exact weights)", () => {
  const ids = Array.from({ length: 48 }, (_, i) => 3 + ((i * 37) % 500));

  async function logits(
    files: Record<string, Uint8Array>,
    quant: Quant,
    activations: Activations,
    deterministic: boolean,
    lora?: { files: Record<string, Uint8Array>; mode?: AdapterMode },
  ): Promise<{ logits: Float32Array; activations: Activations; backend: string; lora?: LoraInfo }> {
    const { loadModel } = await import("../src/index.js");
    const model = await loadModel(
      { files },
      {
        worker: false,
        device: "cpu",
        quant,
        activations,
        deterministic,
        contextLength: 64,
        ...(lora === undefined ? {} : { adapter: { files: lora.files } }),
        ...(lora?.mode === undefined ? {} : { adapterMode: lora.mode }),
      },
    );
    try {
      const out = await (await model.session()).score(ids, { logits: "all" });
      const info = model.info();
      return {
        logits: out.logits!,
        activations: info.activations,
        backend: info.backend,
        ...(info.lora === undefined ? {} : { lora: info.lora }),
      };
    } finally {
      await model.unload();
    }
  }

  const maxDiff = (a: Float32Array, b: Float32Array) => {
    expect(a.length).toBe(b.length);
    let max = 0;
    for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i]! - b[i]!));
    return max;
  };

  it(
    "q8 with f32 activations gives the logits of f32 weights",
    async () => {
      const files: Record<string, Uint8Array> = {};
      for (const f of FILES) files[f] = new Uint8Array(readFileSync(checkpoint + f));
      files["model.safetensors"] = q8ExactSafetensors(files["model.safetensors"]!);
      for (const deterministic of [true, false]) {
        const f32 = await logits(files, "f32", "quantized", deterministic);
        const q8f32 = await logits(files, "q8", "f32", deterministic);
        const q8 = await logits(files, "q8", "quantized", deterministic);
        expect(q8f32.activations).toBe("f32");
        expect(q8f32.backend).toContain("f32 activations");
        expect(q8.activations).toBe("quantized");
        const exact = maxDiff(q8f32.logits, f32.logits);
        const quantized = maxDiff(q8.logits, f32.logits);
        console.log(
          `deterministic=${deterministic}: max |q8 f32-activations - f32| = ${exact}, ` +
            `max |q8 quantized-activations - f32| = ${quantized}`,
        );
        // The same f32 kernels on the same values: the same bits.
        expect(exact).toBe(0);
        expect(quantized).toBeGreaterThan(1e-4);
      }
    },
    600_000,
  );

  it.skipIf(!adapterReady)(
    "and with a LoRA adapter, unmerged by default (issue #44)",
    async () => {
      const files: Record<string, Uint8Array> = {};
      for (const f of FILES) files[f] = new Uint8Array(readFileSync(checkpoint + f));
      files["model.safetensors"] = q8ExactSafetensors(files["model.safetensors"]!);
      const adapter: Record<string, Uint8Array> = {};
      for (const f of ADAPTER_FILES) adapter[f] = new Uint8Array(readFileSync(adapterDir + f));
      const f32 = await logits(files, "f32", "quantized", true, { files: adapter });
      const q8f32 = await logits(files, "q8", "f32", true, { files: adapter });
      const merged = await logits(files, "q8", "f32", true, { files: adapter, mode: "merged" });
      expect(f32.lora?.mode).toBe("unmerged");
      expect(q8f32.lora?.mode).toBe("unmerged");
      expect(merged.lora?.mode).toBe("merged");
      const exact = maxDiff(q8f32.logits, f32.logits);
      const requantized = maxDiff(merged.logits, f32.logits);
      console.log(
        `LoRA (unmerged): max |q8 f32-activations - f32| = ${exact}; ` +
          `merged into the Q8_0 weights: ${requantized}`,
      );
      // The same f32 kernels on the same values, then the same f32 delta.
      expect(Buffer.from(q8f32.logits.buffer).equals(Buffer.from(f32.logits.buffer))).toBe(true);
      expect(requantized).toBeGreaterThan(1e-3);
    },
    600_000,
  );
});
