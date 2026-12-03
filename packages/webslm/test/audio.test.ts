/** Audio input of `transcribe`: WAV detection, Web Audio decoding (faked), and what goes to the engine. */

import { afterEach, describe, expect, it, vi } from "vitest";

import { decodeAudio, isWav, prepareAudio } from "../src/audio.js";

const header = (riff: string, wave: string) =>
  new Uint8Array([...riff, 0, 0, 0, 0, ...wave].map((c) => (typeof c === "string" ? c.charCodeAt(0) : c)));

/** A fake `OfflineAudioContext` that "decodes" any file into two channels at its rate. */
class FakeContext {
  static created: number[] = [];
  constructor(_channels: number, _length: number, readonly sampleRate: number) {
    FakeContext.created.push(sampleRate);
  }
  decodeAudioData(data: ArrayBuffer) {
    if (data.byteLength === 0) return Promise.reject(new Error("empty"));
    const left = new Float32Array([1, 0.5, 0]);
    const right = new Float32Array([0, 0.5, 1]);
    return Promise.resolve({
      numberOfChannels: 2,
      length: 3,
      getChannelData: (c: number) => (c === 0 ? left : right),
    });
  }
}

afterEach(() => {
  vi.unstubAllGlobals();
  FakeContext.created = [];
});

describe("audio", () => {
  it("recognizes WAV files", () => {
    expect(isWav(header("RIFF", "WAVE"))).toBe(true);
    expect(isWav(header("RF64", "WAVE"))).toBe(true);
    expect(isWav(header("RIFF", "AVI "))).toBe(false);
    expect(isWav(new Uint8Array(4))).toBe(false);
  });

  it("passes PCM and WAV through", async () => {
    const pcm = new Float32Array([0.1, 0.2]);
    expect(await prepareAudio(pcm, undefined)).toEqual({ audio: pcm });
    expect(await prepareAudio(pcm, 44100)).toEqual({ audio: pcm, sampleRate: 44100 });
    const wav = header("RIFF", "WAVE");
    expect((await prepareAudio(wav.buffer, 8000)).audio).toEqual(wav);
    expect((await prepareAudio(new Blob([wav]), undefined)).audio).toEqual(wav);
    await expect(prepareAudio(new Int16Array(4) as never, undefined)).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
  });

  it("needs Web Audio for other formats", async () => {
    await expect(prepareAudio(new Uint8Array([1, 2, 3]), undefined)).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
  });

  it("decodes other formats with Web Audio, at 16 kHz, in mono", async () => {
    vi.stubGlobal("OfflineAudioContext", FakeContext);
    const out = await prepareAudio(new Uint8Array([1, 2, 3]), 44100);
    expect(out.sampleRate).toBe(16000);
    expect(Array.from(out.audio)).toEqual([0.5, 0.5, 0.5]);
    expect(FakeContext.created).toEqual([16000]);
    await expect(decodeAudio(new Uint8Array(0))).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
  });
});
