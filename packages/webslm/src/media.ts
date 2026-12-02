/**
 * Images and videos of a conversation, turned into what the engine reads:
 * the messages with their image and video parts reduced to placeholders
 * (`{ type: "image" }`, `{ type: "video" }`), a JSON description of each
 * image or video, and one buffer holding their pixels (or image files)
 * back to back (see `webslm_bindings::media` in Rust).
 *
 * This runs where the caller's objects live (the page's main thread for an
 * `HTMLVideoElement`): images are decoded with `createImageBitmap` and a
 * canvas when the environment has them, and videos sampled by seeking a
 * `<video>` element. In Node, image files go to the native engine as they
 * are, which decodes PNG, JPEG, WebP and GIF; pass pixels
 * (`{ data, width, height }`) to the WebAssembly engine.
 */

import { WebslmError } from "./errors.js";
import type { WireMedia, WireMessage, WirePart } from "./protocol.js";
import type {
  ChatInputMessage,
  ContentPart,
  ImageInput,
  MediaOptions,
  MediaPart,
  RawImage,
  VideoFrames,
  VideoInput,
} from "./types.js";

/** One image or video, described for the engine. */
export type WireMediaEntry =
  | {
      readonly kind: "image";
      readonly encoding: "rgba";
      readonly width: number;
      readonly height: number;
      readonly byteLength: number;
    }
  | { readonly kind: "image"; readonly encoding: "file"; readonly byteLength: number }
  | {
      readonly kind: "video";
      readonly encoding: "rgba";
      readonly width: number;
      readonly height: number;
      readonly timestamps: readonly number[];
      readonly duration?: number;
      readonly byteLength: number;
    }
  | {
      readonly kind: "video";
      readonly encoding: "file";
      readonly frameByteLengths: readonly number[];
      readonly timestamps: readonly number[];
      readonly duration?: number;
      readonly byteLength: number;
    };

/** Video frames sampled per second when the caller sets no `media.fps`. */
export const DEFAULT_VIDEO_FPS = 2;
/** Most frames sampled from a video when the caller sets no `media.maxFrames`. */
export const DEFAULT_VIDEO_MAX_FRAMES = 32;
/**
 * Longest side of the frames captured from a video: the processors scale
 * frames down further (SmolVLM to 512 pixels), and full-size frames would
 * take hundreds of megabytes.
 */
export const VIDEO_CAPTURE_EDGE = 768;

/** The parts of a message: its media then its text, or its content parts. */
export function messageParts(message: ChatInputMessage): readonly ContentPart[] {
  if (typeof message.content !== "string") return message.content;
  const media = "media" in message && message.media !== undefined ? message.media : [];
  return message.content === "" && media.length > 0 ? media : [...media, { type: "text", text: message.content }];
}

/** Whether a message holds images or videos. */
export function hasMedia(messages: readonly ChatInputMessage[]): boolean {
  return messages.some((m) => messageParts(m).some((p) => p.type !== "text"));
}

/**
 * Checks a message and returns its wire form, with the images and videos
 * of its parts appended to `media` in order.
 */
export function wireMessage(message: ChatInputMessage, media: MediaPart[]): WireMessage {
  if (typeof message?.role !== "string") {
    throw new WebslmError("INVALID_ARGUMENT", "each message needs a string `role`");
  }
  const extra = "media" in message ? message.media : undefined;
  if (typeof message.content === "string") {
    if (extra === undefined || extra.length === 0) return { role: message.role, content: message.content };
    if (!Array.isArray(extra)) throw new WebslmError("INVALID_ARGUMENT", "a message's `media` is an array of parts");
    for (const part of extra) {
      if ((part as { type?: unknown } | undefined)?.type === "text") {
        throw new WebslmError("INVALID_ARGUMENT", "`media` holds image and video parts only");
      }
    }
  } else if (!Array.isArray(message.content)) {
    throw new WebslmError("INVALID_ARGUMENT", "a message's `content` is a string or an array of parts");
  } else if (extra !== undefined) {
    throw new WebslmError("INVALID_ARGUMENT", "`media` goes with string content; put the parts in `content` instead");
  }
  const parts: WirePart[] = messageParts(message).map((part) => {
    switch (part?.type) {
      case "text":
        if (typeof part.text !== "string") throw new WebslmError("INVALID_ARGUMENT", "a text part needs a string `text`");
        return { type: "text", text: part.text };
      case "image":
        if (part.image === undefined || part.image === null) {
          throw new WebslmError("INVALID_ARGUMENT", "an image part needs an `image`");
        }
        media.push({ type: "image", image: part.image });
        return { type: "image" };
      case "video":
        if (part.video === undefined || part.video === null) {
          throw new WebslmError("INVALID_ARGUMENT", "a video part needs a `video`");
        }
        media.push({ type: "video", video: part.video });
        return { type: "video" };
      default:
        throw new WebslmError(
          "INVALID_ARGUMENT",
          `unsupported content part type "${String((part as { type?: unknown } | undefined)?.type)}" (expected text, image or video)`,
        );
    }
  });
  // Text-only part lists are plain messages.
  if (parts.every((p) => p.type === "text")) {
    return { role: message.role, content: parts.map((p) => (p as { text: string }).text).join("") };
  }
  return { role: message.role, content: parts };
}

/**
 * The wire form of a conversation and its images and videos (`media` is
 * `undefined` without any).
 */
export async function prepareMessages(
  messages: readonly ChatInputMessage[],
  options: MediaOptions = {},
): Promise<{ messages: WireMessage[]; media?: WireMedia }> {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new WebslmError("INVALID_ARGUMENT", "messages must be a non-empty array");
  }
  const items: Parameters<typeof wireMessage>[1] = [];
  const wire = messages.map((m) => wireMessage(m, items));
  if (items.length === 0) return { messages: wire };
  const entries: WireMediaEntry[] = [];
  const chunks: Uint8Array[] = [];
  for (const item of items) {
    if (item.type === "image") {
      const image = await readImage(item.image);
      if (image.kind === "file") {
        entries.push({ kind: "image", encoding: "file", byteLength: image.bytes.byteLength });
        chunks.push(image.bytes);
      } else {
        entries.push({
          kind: "image",
          encoding: "rgba",
          width: image.width,
          height: image.height,
          byteLength: image.data.byteLength,
        });
        chunks.push(image.data);
      }
    } else {
      const { entry, bytes } = await readVideo(item.video, options);
      entries.push(entry);
      chunks.push(...bytes);
    }
  }
  return { messages: wire, media: { meta: JSON.stringify(entries), data: concat(chunks) } };
}

function concat(chunks: readonly Uint8Array[]): Uint8Array {
  const out = new Uint8Array(chunks.reduce((n, c) => n + c.byteLength, 0));
  let at = 0;
  for (const chunk of chunks) {
    out.set(chunk, at);
    at += chunk.byteLength;
  }
  return out;
}

type ReadImage =
  | { readonly kind: "rgba"; readonly width: number; readonly height: number; readonly data: Uint8Array }
  | { readonly kind: "file"; readonly bytes: Uint8Array };

function isRawImage(value: unknown): value is RawImage {
  return (
    typeof value === "object" &&
    value !== null &&
    "data" in value &&
    "width" in value &&
    "height" in value &&
    typeof (value as RawImage).width === "number" &&
    typeof (value as RawImage).height === "number"
  );
}

function rgbaOf(raw: RawImage): ReadImage {
  const { width, height } = raw;
  const data = raw.data instanceof Uint8Array ? raw.data : new Uint8Array(raw.data.buffer, raw.data.byteOffset, raw.data.byteLength);
  const channels = raw.channels ?? 4;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new WebslmError("INVALID_ARGUMENT", `invalid image size ${width}x${height}`);
  }
  if (![1, 3, 4].includes(channels) || data.byteLength !== width * height * channels) {
    throw new WebslmError(
      "INVALID_ARGUMENT",
      `${data.byteLength} bytes for a ${width}x${height} image with ${channels} channels`,
    );
  }
  if (channels === 4) return { kind: "rgba", width, height, data };
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    for (let c = 0; c < 3; c += 1) rgba[i * 4 + c] = data[i * channels + (channels === 1 ? 0 : c)] ?? 0;
    rgba[i * 4 + 3] = 255;
  }
  return { kind: "rgba", width, height, data: rgba };
}

const canDecode = (): boolean => typeof createImageBitmap === "function" && typeof OffscreenCanvas === "function";

/** RGBA pixels of something drawable. */
function pixelsOf(source: CanvasImageSource, width: number, height: number, maxEdge?: number): ReadImage {
  let w = width;
  let h = height;
  if (maxEdge !== undefined && Math.max(w, h) > maxEdge) {
    const scale = maxEdge / Math.max(w, h);
    w = Math.max(1, Math.round(w * scale));
    h = Math.max(1, Math.round(h * scale));
  }
  const canvas = new OffscreenCanvas(w, h);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (context === null) throw new WebslmError("ENGINE", "no 2D canvas to read the image's pixels");
  context.drawImage(source, 0, 0, w, h);
  const data = context.getImageData(0, 0, w, h).data;
  return { kind: "rgba", width: w, height: h, data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };
}

async function decodeBytes(bytes: Uint8Array, type = ""): Promise<ReadImage> {
  if (!canDecode()) return { kind: "file", bytes };
  const bitmap = await createImageBitmap(new Blob([bytes as BlobPart], type === "" ? {} : { type }), {
    premultiplyAlpha: "none",
    colorSpaceConversion: "none",
  });
  try {
    return pixelsOf(bitmap, bitmap.width, bitmap.height);
  } finally {
    bitmap.close();
  }
}

/** The bytes behind a URL (`data:`, `blob:`, `http(s):`). */
async function fetchBytes(url: string): Promise<{ bytes: Uint8Array; type: string }> {
  const response = await fetch(url);
  if (!response.ok) throw new WebslmError("NETWORK", `fetching ${url.slice(0, 64)} failed: HTTP ${response.status}`);
  return { bytes: new Uint8Array(await response.arrayBuffer()), type: response.headers.get("content-type") ?? "" };
}

async function readImage(input: ImageInput): Promise<ReadImage> {
  if (typeof input === "string" || input instanceof URL) {
    const { bytes, type } = await fetchBytes(String(input));
    return decodeBytes(bytes, type);
  }
  if (input instanceof Uint8Array) return decodeBytes(input);
  if (input instanceof ArrayBuffer) return decodeBytes(new Uint8Array(input));
  if (typeof Blob !== "undefined" && input instanceof Blob) {
    return decodeBytes(new Uint8Array(await input.arrayBuffer()), input.type);
  }
  if (typeof ImageData !== "undefined" && input instanceof ImageData) {
    return rgbaOf({ data: input.data, width: input.width, height: input.height });
  }
  if (isRawImage(input)) return rgbaOf(input);
  if (typeof ImageBitmap !== "undefined" && input instanceof ImageBitmap) {
    return pixelsOf(input, input.width, input.height);
  }
  if (typeof HTMLImageElement !== "undefined" && input instanceof HTMLImageElement) {
    if (!input.complete) await input.decode();
    return pixelsOf(input, input.naturalWidth, input.naturalHeight);
  }
  if (typeof HTMLVideoElement !== "undefined" && input instanceof HTMLVideoElement) {
    return pixelsOf(input, input.videoWidth, input.videoHeight);
  }
  if (
    (typeof HTMLCanvasElement !== "undefined" && input instanceof HTMLCanvasElement) ||
    (typeof OffscreenCanvas !== "undefined" && input instanceof OffscreenCanvas)
  ) {
    return pixelsOf(input, input.width, input.height);
  }
  throw new WebslmError(
    "INVALID_ARGUMENT",
    "unsupported image: pass a URL, bytes, a Blob, an ImageBitmap, ImageData, an image, canvas or video element, or { data, width, height }",
  );
}

function isVideoFrames(value: unknown): value is VideoFrames {
  return typeof value === "object" && value !== null && Array.isArray((value as VideoFrames).frames);
}

/** Sampling times of a `duration`-second video: `fps` per second, at most `maxFrames`, evenly spread. */
export function sampleTimes(duration: number, fps: number, maxFrames: number): number[] {
  const count = Math.max(1, Math.min(maxFrames, Math.round(duration * fps)));
  if (count === 1 || !(duration > 0)) return [0];
  const step = duration / count;
  return Array.from({ length: count }, (_, i) => i * step);
}

async function readVideo(
  input: VideoInput,
  options: MediaOptions,
): Promise<{ entry: WireMediaEntry; bytes: Uint8Array[] }> {
  if (isVideoFrames(input)) return readFrames(input);
  if (typeof document === "undefined" || typeof HTMLVideoElement === "undefined") {
    throw new WebslmError(
      "INVALID_ARGUMENT",
      "videos are sampled with a <video> element, in browsers; elsewhere pass { frames, fps } (the CLI samples files with ffmpeg)",
    );
  }
  let video: HTMLVideoElement;
  let objectUrl: string | undefined;
  if (input instanceof HTMLVideoElement) {
    video = input;
  } else {
    video = document.createElement("video");
    video.muted = true;
    video.preload = "auto";
    video.crossOrigin = "anonymous";
    if (typeof input === "string" || input instanceof URL) video.src = String(input);
    else {
      objectUrl = URL.createObjectURL(input);
      video.src = objectUrl;
    }
  }
  try {
    if (video.readyState < 1) {
      await new Promise<void>((resolve, reject) => {
        video.addEventListener("loadedmetadata", () => resolve(), { once: true });
        video.addEventListener("error", () => reject(new WebslmError("INVALID_ARGUMENT", "the video cannot be decoded")), {
          once: true,
        });
      });
    }
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    const times = sampleTimes(
      duration,
      options.fps ?? DEFAULT_VIDEO_FPS,
      options.maxFrames ?? DEFAULT_VIDEO_MAX_FRAMES,
    );
    const bytes: Uint8Array[] = [];
    let width = 0;
    let height = 0;
    for (const t of times) {
      await seek(video, t);
      const frame = pixelsOf(video, video.videoWidth, video.videoHeight, VIDEO_CAPTURE_EDGE);
      if (frame.kind !== "rgba") throw new WebslmError("ENGINE", "unexpected frame encoding");
      width = frame.width;
      height = frame.height;
      bytes.push(frame.data);
    }
    const byteLength = bytes.reduce((n, b) => n + b.byteLength, 0);
    return {
      entry: { kind: "video", encoding: "rgba", width, height, timestamps: times, duration, byteLength },
      bytes,
    };
  } finally {
    if (objectUrl !== undefined) URL.revokeObjectURL(objectUrl);
  }
}

function seek(video: HTMLVideoElement, time: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const done = () => {
      video.removeEventListener("seeked", done);
      video.removeEventListener("error", failed);
      resolve();
    };
    const failed = () => {
      video.removeEventListener("seeked", done);
      reject(new WebslmError("INVALID_ARGUMENT", "the video cannot be decoded"));
    };
    video.addEventListener("seeked", done);
    video.addEventListener("error", failed, { once: true });
    video.currentTime = time;
  });
}

async function readFrames(input: VideoFrames): Promise<{ entry: WireMediaEntry; bytes: Uint8Array[] }> {
  const n = input.frames.length;
  if (n === 0) throw new WebslmError("INVALID_ARGUMENT", "a video needs at least one frame");
  const timestamps =
    input.timestamps !== undefined
      ? [...input.timestamps]
      : Array.from({ length: n }, (_, i) => i / (input.fps ?? 1));
  if (timestamps.length !== n) {
    throw new WebslmError("INVALID_ARGUMENT", `${timestamps.length} timestamps for ${n} frames`);
  }
  const duration = input.duration ?? (input.fps !== undefined ? n / input.fps : undefined);
  const frames = await Promise.all(input.frames.map((f) => readImage(f)));
  const bytes = frames.map((f) => (f.kind === "file" ? f.bytes : f.data));
  const byteLength = bytes.reduce((s, b) => s + b.byteLength, 0);
  const extra = duration === undefined ? {} : { duration };
  if (frames.every((f) => f.kind === "file")) {
    return {
      entry: { kind: "video", encoding: "file", frameByteLengths: bytes.map((b) => b.byteLength), timestamps, ...extra, byteLength },
      bytes,
    };
  }
  const first = frames[0];
  if (frames.some((f) => f.kind !== "rgba") || first === undefined || first.kind !== "rgba") {
    throw new WebslmError("INVALID_ARGUMENT", "a video's frames are all pixels or all image files");
  }
  if (frames.some((f) => f.kind === "rgba" && (f.width !== first.width || f.height !== first.height))) {
    throw new WebslmError("INVALID_ARGUMENT", "a video's frames must all be the same size");
  }
  return {
    entry: { kind: "video", encoding: "rgba", width: first.width, height: first.height, timestamps, ...extra, byteLength },
    bytes,
  };
}
