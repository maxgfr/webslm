/**
 * Whisper through the WebAssembly engine in Node: whisper-tiny loads from
 * bytes (`{ files }`, in f32 by default) and `transcribe` gives the greedy
 * tokens and text of the transformers golden
 * (`scripts/fixtures/make_audio_fixtures.py`) from a WAV file or PCM
 * samples, streams its text, detects the language, stops on a signal, and
 * answers through the AI SDK transcription model. Other calls reject on a
 * speech model with `UNSUPPORTED_TASK`. Skipped when the wasm build or the
 * checkpoint is missing, like `smoke.test.ts`.
 */

import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { WasmFlavour } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const flavour = (["relaxed", "simd"] as const).find((f) =>
  existsSync(fileURLToPath(new URL(`packages/webslm/wasm/${f}/webslm_wasm_bg.wasm`, root))),
);

interface Golden {
  readonly repo: string;
  readonly clip: string;
  readonly cases: readonly {
    readonly name: string;
    readonly language?: string | null;
    readonly detected_language?: string;
    readonly sequence?: readonly number[];
    readonly text?: string;
  }[];
}

const FILES = [
  "config.json",
  "generation_config.json",
  "preprocessor_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "added_tokens.json",
  "model.safetensors",
];

const golden = JSON.parse(
  readFileSync(fileURLToPath(new URL("fixtures/golden/whisper_tiny.json", root)), "utf8"),
) as Golden;
const wav = new Uint8Array(readFileSync(fileURLToPath(new URL(`fixtures/audio/${golden.clip}`, root))));

/** The checkpoint's files, when downloaded. */
function files(repo: string): Record<string, Uint8Array> | undefined {
  const dir = new URL(`fixtures/cache/${repo.replace("/", "__")}/`, root);
  if (!existsSync(fileURLToPath(new URL("model.safetensors", dir)))) return undefined;
  const out: Record<string, Uint8Array> = {};
  for (const file of FILES) {
    const path = fileURLToPath(new URL(file, dir));
    if (existsSync(path)) out[file] = new Uint8Array(readFileSync(path));
  }
  return out;
}

/** The mono samples of a 16-bit PCM WAV file (the clip). */
function pcm16(bytes: Uint8Array): { samples: Float32Array; rate: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 12;
  let rate = 0;
  while (at + 8 <= bytes.length) {
    const id = String.fromCharCode(...bytes.subarray(at, at + 4));
    const size = view.getUint32(at + 4, true);
    if (id === "fmt ") rate = view.getUint32(at + 12, true);
    if (id === "data") {
      const samples = new Float32Array(size / 2);
      for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(at + 8 + 2 * i, true) / 32768;
      return { samples, rate };
    }
    at += 8 + size + (size % 2);
  }
  throw new Error("no data chunk");
}

const checkpoint = files(golden.repo);
const english = golden.cases.find((c) => c.name === "en_transcribe")!;
const detect = golden.cases.find((c) => c.name === "detect_language")!;

describe.skipIf(flavour === undefined || checkpoint === undefined)("whisper in wasm", () => {
  it(
    "transcribes like transformers",
    async () => {
      const { loadModel, WebslmError } = await import("../src/index.js");
      const model = await loadModel(
        { files: checkpoint! },
        { worker: false, backend: "wasm", wasmFlavour: flavour as WasmFlavour, device: "cpu" },
      );
      try {
        const info = model.info();
        expect(info.quant).toBe("f32");
        expect(info.speech).toMatchObject({ sampleRate: 16000, melBins: 80, windowSeconds: 30, multilingual: true });
        expect(info.speech!.languages).toContain("fr");

        // A WAV file, the language given, the text streamed.
        let streamed = "";
        const result = await model.transcribe(wav, {
          language: "en",
          onToken: (text) => {
            streamed += text;
          },
        });
        expect(result.text).toBe(english.text!.trim());
        expect(result.segments.length).toBe(1);
        expect(result.segments[0]!.tokens).toEqual(english.sequence);
        expect(result.language).toBe("en");
        expect(streamed.trim()).toBe(result.text);
        expect(result.duration).toBeGreaterThan(5);

        // PCM samples (an ArrayBuffer view of Float32), the language detected.
        const { samples, rate } = pcm16(wav);
        const detected = await model.transcribe(samples, { sampleRate: rate });
        expect(`<|${detected.language}|>`).toBe(detect.detected_language);
        expect(detected.segments[0]!.tokens).toEqual(detect.sequence);

        // The signal stops it (ABORTED).
        const controller = new AbortController();
        const stopped = model.transcribe(wav, {
          onToken: () => controller.abort(),
          signal: controller.signal,
        });
        await expect(stopped).rejects.toMatchObject({ code: "ABORTED" });

        // Not a WAV file, and no Web Audio in Node.
        await expect(model.transcribe(new Uint8Array([1, 2, 3]))).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
        // Other calls are refused.
        await expect(model.generate("x", { maxTokens: 1 })).rejects.toBeInstanceOf(WebslmError);
        await expect(model.embed("x")).rejects.toMatchObject({ code: "UNSUPPORTED_TASK" });
      } finally {
        await model.unload();
      }
    },
    180_000,
  );

  it(
    "answers the AI SDK transcribe",
    async () => {
      const { createWebslm } = await import("../src/ai-sdk/index.js");
      const { experimental_transcribe: transcribe } = await import("ai");
      const provider = createWebslm({
        engine: {
          loadModel: async (_id, options) => {
            const { loadModel } = await import("../src/index.js");
            return loadModel({ files: checkpoint! }, options);
          },
        },
        loadOptions: { worker: false, backend: "wasm", wasmFlavour: flavour as WasmFlavour, device: "cpu" },
      });
      try {
        const result = await transcribe({
          model: provider.transcriptionModel(golden.repo, { language: "en" }),
          audio: wav,
        });
        expect(result.text).toBe(english.text!.trim());
        expect(result.language).toBe("en");
        expect(result.segments.length).toBe(1);
        expect(result.segments[0]!.startSecond).toBe(0);
        expect(result.durationInSeconds).toBeGreaterThan(5);
      } finally {
        await provider.unloadAll();
      }
    },
    180_000,
  );
});
