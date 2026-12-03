/**
 * Smoke test of the WebAssembly build. Skipped until `pnpm build:wasm` has
 * generated `wasm/simd/`.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

const wasmFile = fileURLToPath(new URL("../wasm/simd/webslm_wasm_bg.wasm", import.meta.url));
const cargoToml = fileURLToPath(new URL("../../../Cargo.toml", import.meta.url));

/** Builds an in-memory safetensors file holding a single F32 vector. */
function safetensors(): Uint8Array {
  const header = JSON.stringify({
    __metadata__: { format: "pt" },
    "model.norm.weight": { dtype: "F32", shape: [2], data_offsets: [0, 8] },
  });
  const json = new TextEncoder().encode(header);
  const bytes = new Uint8Array(8 + json.length + 8);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
  bytes.set(json, 8);
  return bytes;
}

describe.skipIf(!existsSync(wasmFile))("wasm engine", () => {
  async function engine() {
    const { loadWasm } = await import("../src/wasm.js");
    await loadWasm(readFileSync(wasmFile));
    return import("../src/index.js");
  }

  it("reports the workspace version", async () => {
    const { version } = await engine();
    const workspaceVersion = /^version = "(.+)"$/m.exec(readFileSync(cargoToml, "utf8"))?.[1];
    await expect(version()).resolves.toBe(workspaceVersion);
  });

  it("parses a safetensors header", async () => {
    const { parseSafetensorsHeader } = await engine();
    const bytes = safetensors();
    const header = await parseSafetensorsHeader(bytes);
    expect(header.dataStart).toBe(bytes.length - 8);
    expect(Object.keys(header.tensors)).toEqual(["model.norm.weight"]);
    expect(header.tensors["model.norm.weight"]).toEqual({
      name: "model.norm.weight",
      dtype: "F32",
      shape: [2],
      dataOffsets: [0, 8],
    });
  });

  it("lists the model types the TypeScript side advertises", async () => {
    const { loadWasm } = await import("../src/wasm.js");
    const wasm = await loadWasm(readFileSync(wasmFile));
    const { SUPPORTED_MODEL_TYPES } = await import("../src/hub.js");
    expect(wasm.supportedModelTypes()).toEqual(SUPPORTED_MODEL_TYPES);
    const { ENCODER_MODEL_TYPES } = await import("../src/hub.js");
    expect(wasm.supportedEncoderTypes()).toEqual(ENCODER_MODEL_TYPES);
    const { SPEECH_MODEL_TYPES } = await import("../src/hub.js");
    expect(wasm.supportedSpeechTypes()).toEqual(SPEECH_MODEL_TYPES);
  });

  it("hashes incrementally", async () => {
    const { loadWasm } = await import("../src/wasm.js");
    const wasm = await loadWasm(readFileSync(wasmFile));
    const hasher = new wasm.Sha256Hasher();
    hasher.update(new TextEncoder().encode("a"));
    hasher.update(new TextEncoder().encode("bc"));
    expect(hasher.finish()).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    hasher.free();
  });

  it("throws on a malformed header", async () => {
    const { parseSafetensorsHeader } = await engine();
    await expect(parseSafetensorsHeader(new Uint8Array([1, 2, 3]))).rejects.toThrow(/at least 8/);
  });
});
