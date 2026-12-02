/**
 * The tiny text-to-image pipeline of `fixtures/golden/diffusion_tiny.json`
 * (a few thousand parameters, drawn from the seeded rule of
 * `scripts/fixtures/make_diffusion_fixtures.py`) as the files of a
 * diffusers repository, and the image `diffusers` made with it.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export interface TinyCase {
  name: string;
  prompt: string;
  seed: number;
  width: number;
  height: number;
  files: Record<string, unknown>;
  tensors: Record<string, [string, number[]][]>;
  image: number[];
}

const MASK = (1n << 64n) - 1n;

function splitmix64(state: { value: bigint }): bigint {
  state.value = (state.value + 0x9e3779b97f4a7c15n) & MASK;
  let z = state.value;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK;
  return z ^ (z >> 31n);
}

/** `webslm_core::diffusion::gaussian_noise`: splitmix64 and Box-Muller in f64, rounded to f32. */
export function gaussianNoise(seed: bigint, n: number): Float32Array {
  const out = new Float32Array(n);
  const state = { value: seed };
  for (let i = 0; i < n; i += 2) {
    const a = splitmix64(state);
    const b = splitmix64(state);
    const u = Number((a >> 11n) + 1n) / 2 ** 53;
    const v = Number(b >> 11n) / 2 ** 53;
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

function fnv1a64(text: string): bigint {
  let h = 0xcbf29ce484222325n;
  for (const byte of new TextEncoder().encode(text)) h = ((h ^ BigInt(byte)) * 0x100000001b3n) & MASK;
  return h;
}

/** A tensor's values, as the fixture script draws them. */
function fill(name: string, shape: number[]): Float32Array {
  const g = gaussianNoise(fnv1a64(name), shape.reduce((a, b) => a * b, 1));
  if (shape.length === 1) {
    const base = name.endsWith(".weight") ? 1 : 0;
    return g.map((v) => base + 0.1 * v);
  }
  const scale = Math.sqrt(shape.slice(1).reduce((a, b) => a * b, 1));
  return g.map((v) => v / scale);
}

function safetensors(tensors: [string, number[]][]): Uint8Array {
  const header: Record<string, unknown> = {};
  const parts: Float32Array[] = [];
  let offset = 0;
  for (const [name, shape] of tensors) {
    const values = fill(name, shape);
    header[name] = { dtype: "F32", shape, data_offsets: [offset, offset + values.byteLength] };
    offset += values.byteLength;
    parts.push(values);
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  let at = 8 + json.length;
  for (const part of parts) {
    out.set(new Uint8Array(part.buffer), at);
    at += part.byteLength;
  }
  return out;
}

/** `to_rgba`: `[-1, 1]` channels-last RGB to 8-bit RGBA. */
export function toRgba(values: number[]): Uint8Array {
  const out = new Uint8Array((values.length / 3) * 4);
  for (let p = 0; p < values.length / 3; p++) {
    for (let c = 0; c < 3; c++) {
      const unit = Math.min(1, Math.max(0, values[p * 3 + c]! / 2 + 0.5));
      out[p * 4 + c] = Math.round(unit * 255);
    }
    out[p * 4 + 3] = 255;
  }
  return out;
}

/**
 * The files of case `name` (default `one_step_tiny_decoder`), by path, and
 * the case (prompt, seed, size and reference pixels).
 */
export function tinyPipeline(name = "one_step_tiny_decoder"): { files: Record<string, Uint8Array>; tinyCase: TinyCase } {
  const tiny = JSON.parse(
    readFileSync(fileURLToPath(new URL("../../../fixtures/golden/diffusion_tiny.json", import.meta.url)), "utf8"),
  ) as { shared_files: Record<string, unknown>; cases: TinyCase[] };
  const tinyCase = tiny.cases.find((c) => c.name === name);
  if (tinyCase === undefined) throw new Error(`no case ${name}`);
  const files: Record<string, Uint8Array> = {};
  const encoder = new TextEncoder();
  for (const [file, value] of Object.entries({ ...tiny.shared_files, ...tinyCase.files })) {
    files[file] = encoder.encode(typeof value === "string" ? value : JSON.stringify(value));
  }
  for (const [component, tensors] of Object.entries(tinyCase.tensors)) {
    const file =
      component === "text_encoder" ? "text_encoder/model.safetensors" : `${component}/diffusion_pytorch_model.safetensors`;
    files[file] = safetensors(tensors);
  }
  return { files, tinyCase };
}

/** The largest difference between two 8-bit images. */
export function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error(`${a.length} and ${b.length} bytes`);
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i]! - b[i]!));
  return max;
}
