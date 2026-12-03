/**
 * Text-to-image models: {@link loadImageModel}, {@link ImageModel},
 * {@link generateImage} and the {@link GeneratedImage} they return.
 *
 * They run `diffusers` pipelines (a `model_index.json` and its `unet/`,
 * `text_encoder/`, `vae/`, `tokenizer/` and `scheduler/` folders) from their
 * original checkpoints, on WebGPU when there is one (the native GPU in Node)
 * and on the CPU otherwise.
 */

import { EngineClient } from "./client.js";
import { WebslmError, abortError, isAborted, toWebslmError } from "./errors.js";
import { EngineHandle, normalizeSource, resolveBackend, resolveDevice, toWire } from "./models.js";
import type { ImageLoadResult, WireImageOptions, WireImageResult } from "./protocol.js";
import type { Backend, Device, LoadProgress, ModelSource } from "./types.js";
import type { WasmFlavour } from "./wasm-flavour.js";

/**
 * A one-step distilled Stable Diffusion model (SDXS, 512×512, a tiny
 * autoencoder): what {@link generateImage} loads by default.
 */
export const DEFAULT_IMAGE_MODEL = "IDKiro/sdxs-512-dreamshaper";

/**
 * How the pipeline's weights are stored once loaded: half precision (the
 * default) halves the memory of f32 checkpoints for a negligible change in
 * the image.
 */
export type ImageQuant = "f16" | "f32" | "q8";

const IMAGE_QUANTS: readonly ImageQuant[] = ["f16", "f32", "q8"];

/**
 * How the text encoder's weights are stored, when they differ from the
 * others: Sana-Sprint's Gemma 2 encoder takes 5.2 GB in f16, 2.8 GB in q8
 * and 1.5 GB in q4.
 */
export type ImageTextQuant = ImageQuant | "q4";

const IMAGE_TEXT_QUANTS: readonly ImageTextQuant[] = [...IMAGE_QUANTS, "q4"];

/** Where a generation is. */
export type ImagePhase = "encoding" | "denoising" | "decoding";

/** Progress of {@link ImageModel.generate}. */
export interface ImageProgress {
  readonly phase: ImagePhase;
  /** Denoising steps done. */
  readonly step: number;
  readonly steps: number;
}

/** What {@link ImageModel.info} reports. */
export interface ImageModelInfo {
  /** The pipeline class, e.g. `"StableDiffusionPipeline"`. */
  readonly pipeline: string;
  /** `"tiny"` (TAESD), `"kl"` (the full VAE) or `"dc"` (DC-AE, Sana's). */
  readonly decoder: "tiny" | "kl" | "dc";
  /** The scheduler class, e.g. `"EulerDiscreteScheduler"`. */
  readonly scheduler: string;
  /** Width and height must be multiples of it. */
  readonly sizeMultiple: number;
  /** Default width and height (512 for SDXS, 1024 for Sana-Sprint). */
  readonly defaultSize: number;
  /** Default denoising steps (1 for SDXS, 2 for Sana-Sprint). */
  readonly defaultSteps: number;
  /** Default guidance scale (0 for SDXS: none; 4.5 for Sana-Sprint). */
  readonly defaultGuidance: number;
  /** `"webgpu"` (WebAssembly engine), `"gpu"` (native engine) or `"cpu"`. */
  readonly device: "webgpu" | "gpu" | "cpu";
  /** What runs it, e.g. `"WebGPU (apple)"`. */
  readonly backend: string;
  /** `"wasm"` or `"native"` (Node). */
  readonly runtime: "wasm" | "native";
  /** The storage format of the weights. */
  readonly quant: string;
  /** The storage format of the text encoder's weights. */
  readonly textQuant: string;
  readonly repo?: string;
  readonly revision?: string;
  /** Why the requested device was not used, when it was not. */
  readonly deviceNote?: string;
  /** Why the native engine was not used, when it was not. */
  readonly runtimeNote?: string;
  readonly fromCache: boolean;
  readonly loadTimeMs: number;
}

/** Options of {@link loadImageModel}. */
export interface LoadImageModelOptions {
  /** Defaults to `"f16"`. */
  readonly quant?: ImageQuant;
  /**
   * The text encoder's format (defaults to `quant`). `"q4"` or `"q8"` fits
   * Sana-Sprint's 2.6B-parameter Gemma 2 encoder in a browser tab.
   */
  readonly textQuant?: ImageTextQuant;
  /**
   * Defaults to `"auto"`: the GPU whenever one is available (image models are
   * compute-bound), the CPU otherwise.
   */
  readonly device?: Device;
  /** The engine build in Node (see {@link Backend}). */
  readonly backend?: Backend;
  /**
   * A standalone autoencoder replacing the pipeline's decoder, e.g.
   * `"madebyollin/taesd"` (a tiny decoder: fast previews of a Stable
   * Diffusion 1.x or 2.x pipeline).
   */
  readonly decoder?: string | ModelSource;
  readonly revision?: string;
  /** Hugging Face token for gated or private repositories. */
  readonly token?: string;
  /** Node: the cache directory (defaults to the command-line tool's). */
  readonly cacheDir?: string;
  readonly onProgress?: (progress: LoadProgress) => void;
  readonly signal?: AbortSignal;
  /** Run the engine on the calling thread instead of a worker. */
  readonly worker?: boolean;
  /** An engine shared with other models (see `createEngine`). */
  readonly engine?: EngineHandle;
  readonly wasmFlavour?: WasmFlavour;
  readonly threads?: number;
}

/** Options of {@link ImageModel.generate}. */
export interface ImageGenerationOptions {
  /**
   * Width in pixels (default {@link ImageModelInfo.defaultSize}), a multiple
   * of {@link ImageModelInfo.sizeMultiple}.
   */
  readonly width?: number;
  /** Height in pixels (default {@link ImageModelInfo.defaultSize}). */
  readonly height?: number;
  /** Both sides: `512`, or `"768x512"` (width × height). */
  readonly size?: number | `${number}x${number}`;
  /** Denoising steps (default {@link ImageModelInfo.defaultSteps}: 1 for SDXS, 2 for Sana-Sprint). */
  readonly steps?: number;
  /**
   * Guidance scale (default {@link ImageModelInfo.defaultGuidance}). For
   * Stable Diffusion UNets, classifier-free guidance: 0 (none) for
   * distilled models; above 1, the model also runs on `negativePrompt`.
   * Sana-Sprint reads it as an input of its transformer (4.5 by default).
   */
  readonly guidance?: number;
  /** Seed of the initial noise: the same seed gives the same image. Random when omitted. */
  readonly seed?: number;
  /** What the image should not show (with `guidance` above 1). */
  readonly negativePrompt?: string;
  readonly onProgress?: (progress: ImageProgress) => void;
  readonly signal?: AbortSignal;
}

/** A generated image: 8-bit RGBA pixels, row-major. */
export class GeneratedImage {
  readonly width: number;
  readonly height: number;
  /** The seed it was generated with. */
  readonly seed: number;
  /** `width * height * 4` bytes, as `ImageData` holds them. */
  readonly data: Uint8ClampedArray<ArrayBuffer>;
  /** Time the generation took, in milliseconds. */
  readonly timeMs: number;

  /** @internal */
  constructor(width: number, height: number, seed: number, data: Uint8ClampedArray<ArrayBuffer>, timeMs = 0) {
    if (data.length !== width * height * 4) {
      throw new WebslmError("INVALID_ARGUMENT", `${data.length} bytes are not ${width}x${height} RGBA pixels`);
    }
    this.width = width;
    this.height = height;
    this.seed = seed;
    this.data = data;
    this.timeMs = timeMs;
  }

  /** The pixels as an `ImageData`, for `CanvasRenderingContext2D.putImageData`. */
  toImageData(): ImageData {
    if (typeof ImageData === "undefined") {
      throw new WebslmError("UNSUPPORTED_DEVICE", "ImageData is not available here; use `data` or `toPng()`");
    }
    return new ImageData(this.data, this.width, this.height);
  }

  /** The image as an `ImageBitmap`, to draw on a canvas or transfer to a worker. */
  toImageBitmap(): Promise<ImageBitmap> {
    if (typeof createImageBitmap === "undefined") {
      return Promise.reject(
        new WebslmError("UNSUPPORTED_DEVICE", "createImageBitmap is not available here; use `data` or `toPng()`"),
      );
    }
    return createImageBitmap(this.toImageData());
  }

  /** The image as a PNG file. */
  toPng(): Promise<Uint8Array<ArrayBuffer>> {
    return encodePng(this.width, this.height, this.data);
  }

  /** The image as a PNG `Blob`, e.g. for `URL.createObjectURL`. */
  async toBlob(): Promise<Blob> {
    return new Blob([await this.toPng()], { type: "image/png" });
  }
}

/** Largest seed: seeds are integers below 2^53. */
const MAX_SEED = Number.MAX_SAFE_INTEGER;

function randomSeed(): number {
  const words = new Uint32Array(2);
  globalThis.crypto.getRandomValues(words);
  // 53 random bits.
  return (words[0]! >>> 11) * 2 ** 32 + words[1]!;
}

function checkPositiveInteger(name: string, value: number | undefined): void {
  if (value !== undefined && !(Number.isInteger(value) && value > 0)) {
    throw new WebslmError("INVALID_ARGUMENT", `${name} must be a positive integer`);
  }
}

/** The image options sent to the engine (a random seed when none is given). */
export function wireImageOptions(options: ImageGenerationOptions): WireImageOptions {
  let { width, height } = options;
  if (options.size !== undefined) {
    if (width !== undefined || height !== undefined) {
      throw new WebslmError("INVALID_ARGUMENT", "give either size or width and height");
    }
    if (typeof options.size === "number") {
      width = options.size;
      height = options.size;
    } else {
      const match = /^(\d+)x(\d+)$/.exec(String(options.size));
      if (match === null) throw new WebslmError("INVALID_ARGUMENT", 'size must be a number or "<width>x<height>"');
      width = Number(match[1]);
      height = Number(match[2]);
    }
  }
  checkPositiveInteger("width", width);
  checkPositiveInteger("height", height);
  checkPositiveInteger("steps", options.steps);
  const { guidance } = options;
  if (guidance !== undefined && !(Number.isFinite(guidance) && guidance >= 0)) {
    throw new WebslmError("INVALID_ARGUMENT", "guidance must be a finite number of at least 0");
  }
  const seed = options.seed ?? randomSeed();
  if (!(Number.isInteger(seed) && seed >= 0 && seed <= MAX_SEED)) {
    throw new WebslmError("INVALID_ARGUMENT", "seed must be an integer from 0 to 2^53 - 1");
  }
  return {
    ...(width === undefined ? {} : { width }),
    ...(height === undefined ? {} : { height }),
    ...(options.steps === undefined ? {} : { steps: options.steps }),
    ...(guidance === undefined ? {} : { guidance }),
    seed,
    ...(options.negativePrompt === undefined ? {} : { negativePrompt: options.negativePrompt }),
  };
}

/** A loaded text-to-image pipeline. */
export class ImageModel {
  readonly #client: EngineClient;
  readonly #modelId: number;
  readonly #info: ImageModelInfo;
  readonly #ownsEngine: boolean;
  #unloaded = false;

  /** @internal */
  constructor(client: EngineClient, modelId: number, info: ImageModelInfo, ownsEngine = true) {
    this.#client = client;
    this.#modelId = modelId;
    this.#info = info;
    this.#ownsEngine = ownsEngine;
  }

  /** The pipeline, the device it runs on and the weight format. */
  info(): ImageModelInfo {
    return this.#info;
  }

  /**
   * Generates an image of `prompt`. Generations of one model run one after
   * the other. `signal` stops one before its next step (it rejects with
   * `ABORTED`).
   *
   * ```ts
   * const image = await model.generate("a lighthouse at dusk, oil painting", { seed: 42 });
   * canvas.getContext("2d")!.putImageData(image.toImageData(), 0, 0);
   * ```
   */
  async generate(prompt: string, options: ImageGenerationOptions = {}): Promise<GeneratedImage> {
    if (typeof prompt !== "string") throw new WebslmError("INVALID_ARGUMENT", "the prompt must be a string");
    if (this.#unloaded) throw new WebslmError("DISPOSED", "this image model was unloaded");
    const wire = wireImageOptions(options);
    const { onProgress } = options;
    try {
      const result = await this.#client.request<WireImageResult>(
        { type: "generateImage", model: this.#modelId, prompt, options: wire },
        {
          ...(onProgress === undefined
            ? {}
            : { onImageProgress: (p) => onProgress({ phase: p.phase, step: p.step, steps: p.steps }) }),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        },
      );
      const rgba = result.rgba;
      const data = new Uint8ClampedArray(rgba.buffer as ArrayBuffer, rgba.byteOffset, rgba.byteLength);
      return new GeneratedImage(result.width, result.height, result.seed, data, result.timeMs);
    } catch (error) {
      if (isAborted(options.signal)) throw abortError(options.signal);
      throw toWebslmError(error);
    }
  }

  /** Frees the model and stops its worker (unless it runs in a shared engine). */
  async unload(): Promise<void> {
    if (this.#unloaded) return;
    this.#unloaded = true;
    try {
      await this.#client.request({ type: "unload", model: this.#modelId });
    } catch {
      // The worker may already be gone.
    }
    if (this.#ownsEngine) await this.#client.terminate();
  }
}

/**
 * Loads a text-to-image pipeline from the Hugging Face Hub (or local files,
 * or a custom store), downloaded once into the cache like language models.
 *
 * ```ts
 * import { loadImageModel } from "webslm";
 *
 * const model = await loadImageModel("IDKiro/sdxs-512-dreamshaper");
 * const image = await model.generate("a red fox in the snow", { seed: 7 });
 * document.body.append(Object.assign(document.createElement("img"), {
 *   src: URL.createObjectURL(await image.toBlob()),
 * }));
 * ```
 */
export async function loadImageModel(
  source: string | ModelSource = DEFAULT_IMAGE_MODEL,
  options: LoadImageModelOptions = {},
): Promise<ImageModel> {
  const device = resolveDevice(options.device);
  const backend = resolveBackend(options.backend);
  const quant = options.quant ?? "f16";
  if (!IMAGE_QUANTS.includes(quant)) {
    throw new WebslmError("INVALID_ARGUMENT", `quant must be one of ${IMAGE_QUANTS.join(", ")}`);
  }
  const { textQuant } = options;
  if (textQuant !== undefined && !IMAGE_TEXT_QUANTS.includes(textQuant)) {
    throw new WebslmError("INVALID_ARGUMENT", `textQuant must be one of ${IMAGE_TEXT_QUANTS.join(", ")}`);
  }
  const normalized = normalizeSource(source, options.revision);
  if (normalized.kind === "hub" && normalized.file !== undefined) {
    throw new WebslmError("INVALID_ARGUMENT", "image models load from diffusers pipelines, not single files");
  }
  const decoder = options.decoder === undefined ? undefined : normalizeSource(options.decoder);
  if (isAborted(options.signal)) throw abortError(options.signal);
  const shared = options.engine;
  if (shared !== undefined && !(shared instanceof EngineHandle)) {
    throw new WebslmError("INVALID_ARGUMENT", "`engine` must come from createEngine()");
  }
  const client = shared?.client ?? (await EngineClient.start(options.worker === false ? { worker: false } : {}));
  try {
    const result = await client.request<ImageLoadResult>(
      {
        type: "loadImage",
        source: toWire(normalized, options.token),
        ...(decoder === undefined ? {} : { decoder: toWire(decoder, options.token) }),
        options: {
          quant,
          ...(textQuant === undefined ? {} : { textQuant }),
          device,
          ...(backend === "auto" ? {} : { backend }),
          ...(options.cacheDir === undefined ? {} : { cacheDir: options.cacheDir }),
          ...(options.wasmFlavour === undefined ? {} : { wasmFlavour: options.wasmFlavour }),
          ...(options.threads === undefined ? {} : { threads: options.threads }),
        },
      },
      {
        ...(options.onProgress === undefined ? {} : { onProgress: options.onProgress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(normalized.kind === "fetch" ? { onRead: normalized.fetch } : {}),
        ...(decoder?.kind === "fetch" ? { onDecoderRead: decoder.fetch } : {}),
      },
    );
    return new ImageModel(client, result.model, result.info, shared === undefined);
  } catch (error) {
    if (shared === undefined) await client.terminate().catch(() => {});
    if (isAborted(options.signal)) throw abortError(options.signal);
    throw toWebslmError(error);
  }
}

/** Options of {@link generateImage}. */
export interface GenerateImageOptions extends ImageGenerationOptions {
  /**
   * A repository id (default {@link DEFAULT_IMAGE_MODEL}), loaded on first
   * use with the default options and kept for later calls (see
   * {@link unloadImageModels}), or a loaded {@link ImageModel}.
   */
  readonly model?: string | ImageModel;
}

/** Models loaded by {@link generateImage}, by repository id. */
const sharedImageModels = new Map<string, Promise<ImageModel>>();

function sharedImageModel(repo: string): Promise<ImageModel> {
  const key = repo.trim();
  let pending = sharedImageModels.get(key);
  if (pending === undefined) {
    const loading = loadImageModel(key);
    // A failed load is retried by the next call.
    loading.catch(() => {
      if (sharedImageModels.get(key) === loading) sharedImageModels.delete(key);
    });
    sharedImageModels.set(key, loading);
    pending = loading;
  }
  return pending;
}

/**
 * Generates an image of `prompt` with a model loaded on first use and kept
 * for later calls.
 *
 * ```ts
 * import { generateImage } from "webslm";
 *
 * const image = await generateImage("a watercolor of a fox", { seed: 42 });
 * const bitmap = await image.toImageBitmap();
 * ```
 */
export async function generateImage(prompt: string, options: GenerateImageOptions = {}): Promise<GeneratedImage> {
  const { model, ...rest } = options;
  const loaded = model instanceof ImageModel ? model : await sharedImageModel(model ?? DEFAULT_IMAGE_MODEL);
  return loaded.generate(prompt, rest);
}

/** Unloads every model loaded by {@link generateImage}. */
export async function unloadImageModels(): Promise<void> {
  const pending = [...sharedImageModels.values()];
  sharedImageModels.clear();
  await Promise.all(pending.map((p) => p.then((model) => model.unload(), () => {})));
}

// ---------------------------------------------------------------------------
// PNG

let crcTable: Uint32Array | undefined;

function crc32(bytes: Uint8Array, crc = 0xffffffff): number {
  if (crcTable === undefined) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c >>> 0;
    }
  }
  for (const byte of bytes) crc = crcTable[(crc ^ byte) & 0xff]! ^ (crc >>> 8);
  return crc;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, (crc32(out.subarray(4, 8 + data.length)) ^ 0xffffffff) >>> 0);
  return out;
}

async function zlibDeflate(bytes: Uint8Array<ArrayBuffer>): Promise<Uint8Array> {
  if (typeof CompressionStream === "undefined") {
    throw new WebslmError("UNSUPPORTED_DEVICE", "PNG encoding needs CompressionStream");
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Encodes 8-bit RGBA pixels (row-major, `width * height * 4` bytes) as a
 * PNG file.
 */
export async function encodePng(width: number, height: number, rgba: ArrayLike<number>): Promise<Uint8Array<ArrayBuffer>> {
  if (!(Number.isInteger(width) && width > 0 && Number.isInteger(height) && height > 0)) {
    throw new WebslmError("INVALID_ARGUMENT", `a ${width}x${height} image`);
  }
  if (rgba.length !== width * height * 4) {
    throw new WebslmError("INVALID_ARGUMENT", `${rgba.length} bytes are not ${width}x${height} RGBA pixels`);
  }
  // Each row starts with its filter type (0: none).
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  const pixels = rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray ? rgba : Uint8Array.from(rgba);
  for (let y = 0; y < height; y++) raw.set(pixels.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  header[8] = 8; // bit depth
  header[9] = 6; // RGBA
  const parts = [
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", await zlibDeflate(raw)),
    chunk("IEND", new Uint8Array(0)),
  ];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}
