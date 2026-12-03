/**
 * The image generation page: `loadImageModel` and `ImageModel.generate` on a
 * few-step diffusion model (SDXS or Sana-Sprint), with load and denoising progress, the image
 * drawn on a canvas and a PNG download.
 */

import { DEFAULT_IMAGE_MODEL, loadImageModel, type Device, type ImageModel, type ImageTextQuant } from "webslm";

import { formatBytes } from "./catalog";
import "./styles.css";
import "./ai-sdk.css";

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (found === null) throw new Error(`missing #${id}`);
  return found as T;
}

const form = element<HTMLFormElement>("form");
const modelInput = element<HTMLInputElement>("model");
const prompt = element<HTMLTextAreaElement>("prompt");
const size = element<HTMLSelectElement>("size");
const steps = element<HTMLInputElement>("steps");
const seed = element<HTMLInputElement>("seed");
const textQuant = element<HTMLSelectElement>("text-quant");
const device = element<HTMLSelectElement>("device");
const run = element<HTMLButtonElement>("run");
const stop = element<HTMLButtonElement>("stop");
const status = element<HTMLSpanElement>("status");
const canvas = element<HTMLCanvasElement>("canvas");
const details = element<HTMLParagraphElement>("details");
const download = element<HTMLAnchorElement>("download");

modelInput.value = DEFAULT_IMAGE_MODEL;

/** The loaded model, and what it was loaded as. */
let loaded: { readonly key: string; readonly model: ImageModel } | undefined;
let controller: AbortController | undefined;

stop.addEventListener("click", () => controller?.abort());

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void generate();
});

async function model(signal: AbortSignal): Promise<ImageModel> {
  const repo = modelInput.value.trim();
  const key = `${repo}:${textQuant.value}:${device.value}`;
  if (loaded?.key === key) return loaded.model;
  await loaded?.model.unload();
  loaded = undefined;
  const model = await loadImageModel(repo, {
    device: device.value as Device,
    ...(textQuant.value === "" ? {} : { textQuant: textQuant.value as ImageTextQuant }),
    signal,
    onProgress: (p) => {
      status.textContent =
        p.phase === "download" && p.overallTotalBytes > 0
          ? `Downloading ${formatBytes(p.overallLoadedBytes)} of ${formatBytes(p.overallTotalBytes)}`
          : p.phase === "ready"
            ? "Ready"
            : `${p.phase[0]?.toUpperCase()}${p.phase.slice(1)}…`;
    },
  });
  loaded = { key, model };
  return model;
}

async function generate(): Promise<void> {
  controller = new AbortController();
  const { signal } = controller;
  run.disabled = true;
  stop.disabled = false;
  try {
    const imageModel = await model(signal);
    status.textContent = "Generating…";
    const side = Number(size.value);
    const image = await imageModel.generate(prompt.value, {
      size: side,
      steps: Number(steps.value),
      ...(seed.value === "" ? {} : { seed: Number(seed.value) }),
      signal,
      onProgress: (p) => {
        status.textContent =
          p.phase === "denoising" ? `Denoising, step ${p.step + 1} of ${p.steps}…` : `${p.phase[0]?.toUpperCase()}${p.phase.slice(1)}…`;
      },
    });
    canvas.width = image.width;
    canvas.height = image.height;
    canvas.getContext("2d")?.putImageData(image.toImageData(), 0, 0);
    canvas.hidden = false;
    const info = imageModel.info();
    details.textContent = `${image.width} × ${image.height}, seed ${image.seed}, ${(image.timeMs / 1000).toFixed(2)} s on ${info.backend} (${info.quant} weights)${info.deviceNote === undefined ? "" : `. ${info.deviceNote}`}`;
    if (download.href.startsWith("blob:")) URL.revokeObjectURL(download.href);
    download.href = URL.createObjectURL(await image.toBlob());
    download.download = `webslm-${image.seed}.png`;
    download.hidden = false;
    status.textContent = "Done";
  } catch (error) {
    status.textContent = signal.aborted ? "Stopped" : `Error: ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    run.disabled = false;
    stop.disabled = true;
  }
}
