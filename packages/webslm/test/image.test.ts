/** The text-to-image API over a scripted engine, PNG encoding and Hub file selection. */

import { inflateSync } from "node:zlib";

import { describe, expect, it } from "vitest";

import { WebslmImageModel, ImageModelSlot, sizeOfAspectRatio } from "../src/ai-sdk/image-model.js";
import { selectCheckpointFiles } from "../src/hub.js";
import { encodePng, GeneratedImage, ImageModel, type ImageModelInfo, wireImageOptions } from "../src/image.js";
import type { Request } from "../src/protocol.js";
import { fakeEngine } from "./fake-engine.js";

const IMAGE_INFO: ImageModelInfo = {
  pipeline: "StableDiffusionPipeline",
  decoder: "tiny",
  scheduler: "EulerDiscreteScheduler",
  sizeMultiple: 8,
  defaultSize: 512,
  defaultSteps: 1,
  defaultGuidance: 0,
  device: "cpu",
  backend: "WebAssembly CPU",
  runtime: "wasm",
  quant: "f16",
  textQuant: "f16",
  fromCache: true,
  loadTimeMs: 1,
};

/** Decodes the PNG files `encodePng` writes (8-bit RGBA, filter 0). */
function decodePng(png: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  expect([...png.subarray(0, 8)]).toEqual([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  let offset = 8;
  let width = 0;
  let height = 0;
  const idat: Uint8Array[] = [];
  while (offset < png.length) {
    const length = view.getUint32(offset);
    const type = String.fromCharCode(...png.subarray(offset + 4, offset + 8));
    const data = png.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") {
      width = view.getUint32(offset + 8);
      height = view.getUint32(offset + 12);
      expect([...data.subarray(8)]).toEqual([8, 6, 0, 0, 0]);
    }
    if (type === "IDAT") idat.push(data);
    offset += 12 + length;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    expect(raw[y * (width * 4 + 1)]).toBe(0);
    rgba.set(raw.subarray(y * (width * 4 + 1) + 1, (y + 1) * (width * 4 + 1)), y * width * 4);
  }
  return { width, height, rgba };
}

/** A scripted engine answering `generateImage` with a gradient and progress events. */
function imageEngine() {
  return fakeEngine((request, send) => {
    if (request.type === "generateImage") {
      const { width = 512, height = 512, steps = 1, seed = 0 } = request.options;
      send({ type: "imageProgress", id: request.id, phase: "encoding", step: 0, steps });
      for (let step = 0; step < steps; step++) {
        send({ type: "imageProgress", id: request.id, phase: "denoising", step, steps });
      }
      send({ type: "imageProgress", id: request.id, phase: "decoding", step: steps, steps });
      const rgba = new Uint8Array(width * height * 4).map((_, i) => (i % 4 === 3 ? 255 : (i + seed) % 256));
      send({ type: "result", id: request.id, value: { width, height, seed, rgba, timeMs: 3 } });
    } else if (request.type === "unload") {
      send({ type: "result", id: request.id, value: true });
    }
  });
}

describe("image options", () => {
  it("reads sizes and validates", () => {
    expect(wireImageOptions({ size: 256, seed: 1 })).toEqual({ width: 256, height: 256, seed: 1 });
    expect(wireImageOptions({ size: "768x512", steps: 4, guidance: 1.5, seed: 2, negativePrompt: "blur" })).toEqual({
      width: 768,
      height: 512,
      steps: 4,
      guidance: 1.5,
      seed: 2,
      negativePrompt: "blur",
    });
    const random = wireImageOptions({}).seed!;
    expect(Number.isSafeInteger(random) && random >= 0).toBe(true);
    for (const bad of [
      { size: 256, width: 256 },
      { size: "big" as `${number}x${number}` },
      { width: 0 },
      { steps: 1.5 },
      { guidance: -1 },
      { seed: -1 },
      { seed: 2 ** 53 },
    ]) {
      expect(() => wireImageOptions(bad), JSON.stringify(bad)).toThrow(expect.objectContaining({ code: "INVALID_ARGUMENT" }));
    }
  });
});

describe("PNG encoding", () => {
  it("round-trips RGBA pixels", async () => {
    const rgba = new Uint8Array(3 * 2 * 4).map((_, i) => (i * 37) % 256);
    const png = await encodePng(3, 2, rgba);
    expect(decodePng(png)).toEqual({ width: 3, height: 2, rgba });
    await expect(encodePng(3, 3, rgba)).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
  });

  it("GeneratedImage converts to PNG and checks its size", async () => {
    const data = new Uint8ClampedArray(2 * 2 * 4).fill(128);
    const image = new GeneratedImage(2, 2, 7, data);
    expect(decodePng(await image.toPng()).rgba).toEqual(new Uint8Array(data));
    expect((await image.toBlob()).type).toBe("image/png");
    expect(() => new GeneratedImage(3, 2, 7, data)).toThrow(/RGBA/);
  });
});

describe("ImageModel", () => {
  it("generates through the engine, with progress", async () => {
    const engine = imageEngine();
    const model = new ImageModel(engine.client, 1, IMAGE_INFO);
    const progress: string[] = [];
    const image = await model.generate("a fox", {
      size: 16,
      steps: 2,
      seed: 5,
      onProgress: (p) => progress.push(`${p.phase}:${p.step}/${p.steps}`),
    });
    expect(progress).toEqual(["encoding:0/2", "denoising:0/2", "denoising:1/2", "decoding:2/2"]);
    expect([image.width, image.height, image.seed, image.timeMs]).toEqual([16, 16, 5, 3]);
    expect(image.data[0]).toBe(5);
    expect(image.data[3]).toBe(255);
    const request = engine.sent.find((r) => r.type === "generateImage") as Extract<Request, { type: "generateImage" }>;
    expect(request).toMatchObject({ model: 1, prompt: "a fox", options: { width: 16, height: 16, steps: 2, seed: 5 } });
    await model.unload();
    expect(engine.terminated()).toBe(true);
    await expect(model.generate("x")).rejects.toMatchObject({ code: "DISPOSED" });
  });
});

describe("AI SDK image model", () => {
  it("returns PNG files with consecutive seeds", async () => {
    const engine = imageEngine();
    const loaded = new ImageModel(engine.client, 1, IMAGE_INFO);
    let loads = 0;
    const slot = new ImageModelSlot(
      {
        loadImageModel: async () => {
          loads++;
          return loaded;
        },
      },
      "test/tiny",
      {},
    );
    const model = new WebslmImageModel("test/tiny", slot, { steps: 2 });
    expect(model.specificationVersion).toBe("v4");
    const result = await model.doGenerate({
      prompt: "a fox",
      n: 2,
      size: undefined,
      aspectRatio: "2:1",
      seed: 10,
      files: undefined,
      mask: { type: "url", url: "https://example.com/mask.png" },
      providerOptions: { webslm: { guidance: 0 } },
    });
    expect(loads).toBe(1);
    expect(result.images).toHaveLength(2);
    const first = decodePng(result.images[0] as Uint8Array);
    expect([first.width, first.height]).toEqual([512, 256]);
    expect(result.providerMetadata?.["webslm"]?.images).toEqual([
      { seed: 10, width: 512, height: 256, timeMs: 3 },
      { seed: 11, width: 512, height: 256, timeMs: 3 },
    ]);
    expect(result.warnings).toEqual([expect.objectContaining({ type: "unsupported", feature: "mask" })]);
    const sent = engine.sent.filter((r) => r.type === "generateImage") as Extract<Request, { type: "generateImage" }>[];
    expect(sent.map((r) => r.options.steps)).toEqual([2, 2]);
    expect(result.response.modelId).toBe("test/tiny");
  });

  it("sizes aspect ratios", () => {
    expect(sizeOfAspectRatio("16:9", 512, 8)).toEqual({ width: 512, height: 288 });
    expect(sizeOfAspectRatio("1:2", 512, 8)).toEqual({ width: 256, height: 512 });
    expect(sizeOfAspectRatio("wide", 512, 8)).toBeUndefined();
  });
});

describe("Hub files of a pipeline", () => {
  it("picks the metadata and one weight file per component, half precision first", () => {
    const selected = selectCheckpointFiles([
      "model_index.json",
      "scheduler/scheduler_config.json",
      "text_encoder/config.json",
      "text_encoder/model.safetensors",
      "tokenizer/vocab.json",
      "tokenizer/merges.txt",
      "unet/config.json",
      "unet/diffusion_pytorch_model.safetensors",
      "unet/diffusion_pytorch_model.fp16.safetensors",
      "vae/config.json",
      "vae/diffusion_pytorch_model.safetensors",
      "README.md",
    ]);
    expect(selected.side).toContain("model_index.json");
    expect(selected.side).not.toContain("README.md");
    expect(selected.weights).toEqual([
      "text_encoder/model.safetensors",
      "unet/diffusion_pytorch_model.fp16.safetensors",
      "vae/diffusion_pytorch_model.safetensors",
    ]);
    // Sana-Sprint: a transformer and a sharded text encoder.
    expect(
      selectCheckpointFiles([
        "model_index.json",
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "text_encoder/model-00002-of-00002.safetensors",
        "text_encoder/model-00001-of-00002.safetensors",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
      ]),
    ).toEqual({
      side: [
        "model_index.json",
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "transformer/config.json",
        "vae/config.json",
      ],
      weights: [
        "text_encoder/model-00001-of-00002.safetensors",
        "text_encoder/model-00002-of-00002.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
      ],
    });
    // A component without weights: nothing to load.
    expect(selectCheckpointFiles(["model_index.json", "unet/diffusion_pytorch_model.safetensors"]).weights).toEqual([]);
  });

  it("picks a standalone autoencoder's files", () => {
    expect(
      selectCheckpointFiles(["config.json", "diffusion_pytorch_model.safetensors", "taesd_decoder.safetensors"]),
    ).toEqual({ side: ["config.json"], weights: ["diffusion_pytorch_model.safetensors"] });
    // Language models are unchanged.
    expect(selectCheckpointFiles(["config.json", "tokenizer.json", "model.safetensors"]).weights).toEqual([
      "model.safetensors",
    ]);
  });
});
