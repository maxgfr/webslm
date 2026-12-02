/** webslm text-to-image models behind the AI SDK's `ImageModelV4` interface. */

import type {
  ImageModelV4,
  ImageModelV4CallOptions,
  ImageModelV4Result,
  SharedV4Warning,
} from "@ai-sdk/provider";

import { toWebslmError } from "../errors.js";
import { type ImageModel, type LoadImageModelOptions, loadImageModel } from "../image.js";
import { raceAbort } from "./loader.js";

const PROVIDER = "webslm";

/** Most images one `doGenerate` call makes (they are generated one after the other). */
export const MAX_IMAGES_PER_CALL = 4;

/** Load options of an image model (not callbacks). */
export type WebslmImageLoadOptions = Omit<LoadImageModelOptions, "signal" | "onProgress">;

/** Settings of a webslm image model: load options and generation defaults. */
export interface WebslmImageModelSettings extends WebslmImageLoadOptions {
  /** Denoising steps (default 1). `providerOptions.webslm.steps` overrides it. */
  readonly steps?: number;
  /** Classifier-free guidance scale (default 0). */
  readonly guidance?: number;
  readonly negativePrompt?: string;
  /** Progress of the first load. */
  readonly onProgress?: LoadImageModelOptions["onProgress"];
}

/** What loads image models (webslm's `loadImageModel` by default). */
export interface WebslmImageEngine {
  loadImageModel(source: string, options: LoadImageModelOptions): Promise<ImageModel>;
}

/** One loaded image model, shared by the image models of a provider with the same id and options. */
export class ImageModelSlot {
  readonly #engine: WebslmImageEngine;
  readonly #modelId: string;
  readonly #options: LoadImageModelOptions;
  #loading: Promise<ImageModel> | undefined;

  constructor(engine: WebslmImageEngine, modelId: string, options: LoadImageModelOptions) {
    this.#engine = engine;
    this.#modelId = modelId;
    this.#options = options;
  }

  /** The model, loaded on first use; a failed load is retried by the next call. */
  get(signal?: AbortSignal): Promise<ImageModel> {
    if (this.#loading === undefined) {
      const loading = this.#engine.loadImageModel(this.#modelId, this.#options);
      loading.catch(() => {
        if (this.#loading === loading) this.#loading = undefined;
      });
      this.#loading = loading;
    }
    return raceAbort(this.#loading, signal);
  }

  async unload(): Promise<void> {
    const loading = this.#loading;
    this.#loading = undefined;
    await loading?.then((model) => model.unload(), () => {});
  }
}

/** `providerOptions.webslm` of a call, read leniently. */
function callSettings(options: ImageModelV4CallOptions): { steps?: number; guidance?: number; negativePrompt?: string } {
  const raw = options.providerOptions?.[PROVIDER];
  if (raw === undefined || raw === null || typeof raw !== "object") return {};
  const out: { steps?: number; guidance?: number; negativePrompt?: string } = {};
  if (typeof raw["steps"] === "number") out.steps = raw["steps"];
  if (typeof raw["guidance"] === "number") out.guidance = raw["guidance"];
  if (typeof raw["negativePrompt"] === "string") out.negativePrompt = raw["negativePrompt"];
  return out;
}

/** Rounds `value` to a positive multiple of `multiple`. */
function roundTo(value: number, multiple: number): number {
  return Math.max(multiple, Math.round(value / multiple) * multiple);
}

/**
 * The size of an `aspectRatio` (`"16:9"`): the longer side is `base`
 * pixels, both sides multiples of `multiple`.
 */
export function sizeOfAspectRatio(aspectRatio: string, base: number, multiple: number): { width: number; height: number } | undefined {
  const match = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(aspectRatio);
  if (match === null) return undefined;
  const w = Number(match[1]);
  const h = Number(match[2]);
  if (!(w > 0 && h > 0)) return undefined;
  return w >= h
    ? { width: roundTo(base, multiple), height: roundTo((base * h) / w, multiple) }
    : { width: roundTo((base * w) / h, multiple), height: roundTo(base, multiple) };
}

/** Default side of the images, in pixels. */
const DEFAULT_SIDE = 512;

/**
 * A webslm text-to-image model for the AI SDK's `generateImage`. Images are
 * PNG files; `n` images get seeds `seed`, `seed + 1`... (a random `seed`
 * when none is given), reported in `providerMetadata.webslm.images`.
 */
export class WebslmImageModel implements ImageModelV4 {
  readonly specificationVersion = "v4";
  readonly provider = PROVIDER;
  readonly modelId: string;
  readonly maxImagesPerCall = MAX_IMAGES_PER_CALL;
  readonly supportsFileInputs = false;
  readonly supportsMaskInputs = false;
  readonly #slot: ImageModelSlot;
  readonly #settings: WebslmImageModelSettings;

  constructor(modelId: string, slot: ImageModelSlot, settings: WebslmImageModelSettings = {}) {
    this.modelId = modelId;
    this.#slot = slot;
    this.#settings = settings;
  }

  async doGenerate(options: ImageModelV4CallOptions): Promise<ImageModelV4Result> {
    const timestamp = new Date();
    const warnings: SharedV4Warning[] = [];
    if (options.files !== undefined && options.files.length > 0) {
      warnings.push({ type: "unsupported", feature: "files", details: "webslm generates images from text only" });
    }
    if (options.mask !== undefined) {
      warnings.push({ type: "unsupported", feature: "mask", details: "webslm generates images from text only" });
    }
    try {
      const model = await this.#slot.get(options.abortSignal);
      const multiple = model.info().sizeMultiple;
      let size: { width: number; height: number } | undefined;
      if (options.size !== undefined) {
        const [w, h] = options.size.split("x").map(Number);
        size = { width: w!, height: h! };
        if (options.aspectRatio !== undefined) {
          warnings.push({ type: "unsupported", feature: "aspectRatio", details: "size takes precedence" });
        }
      } else if (options.aspectRatio !== undefined) {
        size = sizeOfAspectRatio(options.aspectRatio, DEFAULT_SIDE, multiple);
        if (size === undefined) {
          warnings.push({ type: "unsupported", feature: "aspectRatio", details: `invalid ${options.aspectRatio}` });
        }
      }
      const call = { ...this.#settings, ...callSettings(options) };
      const n = Math.max(1, options.n);
      const first = options.seed ?? Math.floor(Math.random() * 2 ** 31);
      const images: Uint8Array[] = [];
      const metadata: { seed: number; width: number; height: number; timeMs: number }[] = [];
      for (let i = 0; i < n; i++) {
        const image = await model.generate(options.prompt ?? "", {
          ...size,
          seed: first + i,
          ...(call.steps === undefined ? {} : { steps: call.steps }),
          ...(call.guidance === undefined ? {} : { guidance: call.guidance }),
          ...(call.negativePrompt === undefined ? {} : { negativePrompt: call.negativePrompt }),
          ...(options.abortSignal === undefined ? {} : { signal: options.abortSignal }),
        });
        images.push(await image.toPng());
        metadata.push({ seed: image.seed, width: image.width, height: image.height, timeMs: image.timeMs });
      }
      return {
        images,
        warnings,
        providerMetadata: { [PROVIDER]: { images: metadata } },
        response: { timestamp, modelId: this.modelId, headers: undefined },
      };
    } catch (error) {
      if (options.abortSignal?.aborted === true) throw error;
      throw toWebslmError(error);
    }
  }
}
