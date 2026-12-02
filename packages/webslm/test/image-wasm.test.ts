/**
 * Text-to-image through the WebAssembly engine in Node, against `diffusers`
 * (`fixtures/golden/diffusion_tiny.json`): the tiny pipeline is served as
 * files, and its image must match the reference's pixels within one level.
 */

import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { maxDiff, tinyPipeline, toRgba } from "./tiny-pipeline.js";

const wasmFile = fileURLToPath(new URL("../wasm/simd/webslm_wasm_bg.wasm", import.meta.url));

describe.skipIf(!existsSync(wasmFile))("text-to-image in wasm", () => {
  it("matches diffusers on the tiny pipeline", async () => {
    const { files, tinyCase } = tinyPipeline();
    const { loadImageModel } = await import("../src/index.js");
    const model = await loadImageModel({ files }, { quant: "f32", device: "cpu", worker: false, backend: "wasm" });
    try {
      expect(model.info()).toMatchObject({ runtime: "wasm", device: "cpu", decoder: "tiny", quant: "f32" });
      const phases: string[] = [];
      const image = await model.generate(tinyCase.prompt, {
        width: tinyCase.width,
        height: tinyCase.height,
        seed: tinyCase.seed,
        onProgress: (p) => phases.push(p.phase),
      });
      expect(phases).toEqual(["encoding", "denoising", "decoding"]);
      expect([image.width, image.height, image.seed]).toEqual([tinyCase.width, tinyCase.height, tinyCase.seed]);
      expect(maxDiff(image.data, toRgba(tinyCase.image))).toBeLessThanOrEqual(1);
      // A size that is not a multiple of the latent scale is refused.
      await expect(model.generate("x", { size: 15 })).rejects.toThrow(/multiples of/);
    } finally {
      await model.unload();
    }
  });
});
