/** The AI SDK transcription model (specification v4) over a webslm speech recognition model (Whisper). */

import type {
  SharedV4Warning,
  TranscriptionModelV4,
  TranscriptionModelV4CallOptions,
  TranscriptionModelV4Result,
} from "@ai-sdk/provider";

import { WebslmError, toWebslmError } from "../errors.js";
import type { LoadModelOptions, ModelInfo } from "../types.js";
import { abortReason, raceAbort, type ModelSlot } from "./loader.js";
import type { WebslmPreloadOptions } from "./language-model.js";

const PROVIDER = "webslm";

/** Defaults of every `transcribe` call; a call's `providerOptions.webslm` takes precedence. */
export interface WebslmTranscriptionCallSettings {
  /** The spoken language: a code (`"en"`) or an English name (default: detected). */
  readonly language?: string;
  /** `"transcribe"` (default), or `"translate"` into English. */
  readonly task?: "transcribe" | "translate";
  /** Largest number of tokens per 30 s window. */
  readonly maxNewTokens?: number;
}

/** Settings of `webslm.transcriptionModel(modelId, settings)`: how to load the model, and call defaults. */
export interface WebslmTranscriptionSettings
  extends Omit<LoadModelOptions, "signal">,
    WebslmTranscriptionCallSettings {}

/** The fields of {@link WebslmTranscriptionSettings} that are not load options. */
export const TRANSCRIPTION_SETTING_KEYS = ["language", "task", "maxNewTokens"] as const satisfies readonly (
  | keyof WebslmTranscriptionSettings
)[];

/** `providerOptions.webslm` of a call, read leniently (unknown keys and wrong types are ignored). */
function callSettings(options: TranscriptionModelV4CallOptions): WebslmTranscriptionCallSettings {
  const raw = options.providerOptions?.[PROVIDER];
  if (raw === undefined) return {};
  const out: { -readonly [K in keyof WebslmTranscriptionCallSettings]: WebslmTranscriptionCallSettings[K] } = {};
  if (typeof raw.language === "string") out.language = raw.language;
  if (raw.task === "transcribe" || raw.task === "translate") out.task = raw.task;
  if (typeof raw.maxNewTokens === "number") out.maxNewTokens = raw.maxNewTokens;
  return out;
}

/** The bytes of a base64 string. */
function fromBase64(data: string): Uint8Array {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/**
 * An AI SDK transcription model backed by a webslm speech recognition model
 * (Whisper), loaded on the first call and shared by every model of the
 * provider with the same id and load options. Calls run one at a time.
 * WAV audio is decoded everywhere; other formats need Web Audio (browsers).
 *
 * ```ts
 * import { webslm } from "webslm/ai-sdk";
 * import { experimental_transcribe as transcribe } from "ai";
 *
 * const { text, language, segments } = await transcribe({
 *   model: webslm.transcriptionModel("openai/whisper-tiny"),
 *   audio: await readFile("speech.wav"),
 * });
 * ```
 */
export class WebslmTranscriptionModel implements TranscriptionModelV4 {
  readonly specificationVersion = "v4" as const;
  readonly provider = PROVIDER;
  readonly modelId: string;
  readonly #slot: ModelSlot;
  readonly #settings: WebslmTranscriptionSettings;

  /** @internal Built by the provider (`webslm.transcriptionModel(id)`). */
  constructor(modelId: string, slot: ModelSlot, settings: WebslmTranscriptionSettings = {}) {
    this.modelId = modelId;
    this.#slot = slot;
    this.#settings = settings;
  }

  /** Downloads and loads the model now instead of at the first call; resolves to its description. */
  async load(options: WebslmPreloadOptions = {}): Promise<ModelInfo> {
    const loaded = await this.#slot.acquire(options.signal, [this.#settings.onProgress, options.onProgress]);
    return loaded.model.info();
  }

  /** Frees the model (once the call in progress ends); the next call loads it again. */
  unload(): Promise<void> {
    return this.#slot.unload();
  }

  async doGenerate(options: TranscriptionModelV4CallOptions): Promise<TranscriptionModelV4Result> {
    const signal = options.abortSignal;
    try {
      const loaded = await this.#slot.acquire(signal, [this.#settings.onProgress]);
      if (loaded.model.info().speech === undefined) {
        throw new WebslmError(
          "UNSUPPORTED_TASK",
          `${this.modelId} is not a speech recognition model; transcription needs one (Whisper)`,
        );
      }
      const warnings: SharedV4Warning[] = [];
      if (options.timestampGranularities?.includes("word") === true) {
        warnings.push({
          type: "unsupported",
          feature: "timestampGranularities",
          details: "webslm returns one segment per 30 s window, without word timings",
        });
      }
      const audio = typeof options.audio === "string" ? fromBase64(options.audio) : options.audio;
      const call = { ...pickCallSettings(this.#settings), ...callSettings(options) };
      const result = await raceAbort(
        loaded.lock.run(async () => {
          if (signal?.aborted === true) throw abortReason(signal);
          return loaded.model.transcribe(audio, { ...call, ...(signal === undefined ? {} : { signal }) });
        }),
        signal,
      );
      return {
        text: result.text,
        segments: result.segments
          .filter((s) => s.text.trim() !== "")
          .map((s) => ({ text: s.text.trim(), startSecond: s.start, endSecond: s.end })),
        language: result.language,
        durationInSeconds: result.duration,
        warnings,
        usage: { tokens: result.tokens, seconds: result.duration },
        response: { timestamp: new Date(), modelId: this.modelId },
      };
    } catch (error) {
      if (signal?.aborted === true) throw abortReason(signal);
      if (error instanceof DOMException) throw error;
      throw toWebslmError(error);
    }
  }
}

function pickCallSettings(settings: WebslmTranscriptionSettings): WebslmTranscriptionCallSettings {
  return {
    ...(settings.language === undefined ? {} : { language: settings.language }),
    ...(settings.task === undefined ? {} : { task: settings.task }),
    ...(settings.maxNewTokens === undefined ? {} : { maxNewTokens: settings.maxNewTokens }),
  };
}
