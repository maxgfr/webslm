/**
 * Audio for speech recognition, turned into what the engine reads: mono PCM
 * samples (`Float32Array`) or the bytes of a WAV file, which the engine
 * decodes itself (16-bit, 24-bit, 32-bit and float PCM, any channel count,
 * any rate from 4 to 768 kHz).
 *
 * Other formats (MP3, Ogg, WebM, M4A...) are decoded where the caller's
 * objects live with Web Audio (`OfflineAudioContext.decodeAudioData`, which
 * resamples to 16 kHz), then mixed down to mono. Node has no Web Audio: pass
 * PCM or WAV there (ffmpeg converts anything: `ffmpeg -i in.mp3 -ac 1 -ar
 * 16000 out.wav`).
 */

import { WebslmError } from "./errors.js";
import type { AudioInput } from "./types.js";

/** The sample rate Whisper reads; other rates are resampled. */
export const SPEECH_SAMPLE_RATE = 16000;

/** Whether `bytes` start like a RIFF/WAVE (or RF64) file. */
export function isWav(bytes: Uint8Array): boolean {
  if (bytes.length < 12) return false;
  const tag = (at: number) => String.fromCharCode(bytes[at]!, bytes[at + 1]!, bytes[at + 2]!, bytes[at + 3]!);
  return (tag(0) === "RIFF" || tag(0) === "RF64") && tag(8) === "WAVE";
}

/** The minimal part of `OfflineAudioContext` used here. */
interface AudioContextLike {
  decodeAudioData(data: ArrayBuffer): Promise<{
    readonly numberOfChannels: number;
    readonly length: number;
    getChannelData(channel: number): Float32Array;
  }>;
}

type AudioContextConstructor = new (channels: number, length: number, sampleRate: number) => AudioContextLike;

/** `OfflineAudioContext`, when the environment has Web Audio. */
function offlineAudioContext(): AudioContextConstructor | undefined {
  const g = globalThis as { OfflineAudioContext?: AudioContextConstructor; webkitOfflineAudioContext?: AudioContextConstructor };
  return g.OfflineAudioContext ?? g.webkitOfflineAudioContext;
}

/**
 * Decodes an encoded audio file into mono samples at `sampleRate` (16 kHz
 * by default) with Web Audio. Browsers only: rejects with
 * `INVALID_ARGUMENT` where there is no `OfflineAudioContext` (Node, Web
 * Workers).
 */
export async function decodeAudio(
  input: ArrayBuffer | Uint8Array | Blob,
  sampleRate: number = SPEECH_SAMPLE_RATE,
): Promise<Float32Array> {
  const Context = offlineAudioContext();
  if (Context === undefined) {
    throw new WebslmError(
      "INVALID_ARGUMENT",
      "this environment has no Web Audio to decode the file: pass mono PCM samples (Float32Array) or a WAV file " +
        "(ffmpeg converts other formats: ffmpeg -i in.mp3 -ac 1 -ar 16000 out.wav)",
    );
  }
  const bytes = await toBytes(input);
  // decodeAudioData detaches its buffer: give it a copy (not `slice()`: a
  // Node Buffer's shares its memory).
  const copy = new Uint8Array(bytes).buffer;
  let buffer;
  try {
    buffer = await new Context(1, 1, sampleRate).decodeAudioData(copy);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new WebslmError("INVALID_ARGUMENT", `cannot decode the audio file: ${message}`);
  }
  const channels = buffer.numberOfChannels;
  if (channels === 1) return buffer.getChannelData(0).slice();
  const mono = new Float32Array(buffer.length);
  for (let c = 0; c < channels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] = mono[i]! + data[i]! / channels;
  }
  return mono;
}

async function toBytes(input: ArrayBuffer | Uint8Array | Blob): Promise<Uint8Array> {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (typeof Blob !== "undefined" && input instanceof Blob) return new Uint8Array(await input.arrayBuffer());
  throw new WebslmError("INVALID_ARGUMENT", "audio must be a Float32Array, an ArrayBuffer, a Uint8Array or a Blob");
}

/**
 * What the engine reads for `input`: PCM samples as they are, WAV bytes as
 * they are, other files decoded to 16 kHz mono samples with Web Audio.
 * Returns the sample rate of PCM it produced (`undefined` for WAV bytes).
 */
export async function prepareAudio(
  input: AudioInput,
  sampleRate: number | undefined,
): Promise<{ readonly audio: Float32Array | Uint8Array; readonly sampleRate?: number }> {
  if (input instanceof Float32Array) {
    return { audio: input, ...(sampleRate === undefined ? {} : { sampleRate }) };
  }
  if (ArrayBuffer.isView(input) && !(input instanceof Uint8Array)) {
    throw new WebslmError(
      "INVALID_ARGUMENT",
      "audio must be a Float32Array of samples, or an ArrayBuffer, Uint8Array or Blob holding a file",
    );
  }
  const bytes = await toBytes(input);
  if (isWav(bytes)) return { audio: bytes };
  return { audio: await decodeAudio(bytes, SPEECH_SAMPLE_RATE), sampleRate: SPEECH_SAMPLE_RATE };
}
