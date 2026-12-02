import { useCallback } from "react";
import {
  loadModel,
  WebslmError,
  type AudioInput,
  type LoadProgress,
  type Model,
  type ModelSource,
  type TranscribeOptions,
  type Transcription,
} from "webslm";

import { useLoad, type ModelStatus, type UseModelOptions } from "./use-load.js";

export interface UseTranscriptionResult {
  /** The loaded speech recognition model, once `status` is `"ready"`. */
  readonly model: Model | undefined;
  readonly status: ModelStatus;
  /** Latest progress event of the current load. */
  readonly progress: LoadProgress | undefined;
  readonly error: WebslmError | undefined;
  /** Transcribes audio (see `Model.transcribe`). Callable during the load: it waits for the model. */
  readonly transcribe: (audio: AudioInput, options?: TranscribeOptions) => Promise<Transcription>;
}

/**
 * Loads a speech recognition model (Whisper) and gives a `transcribe`
 * function that can be called right away: it waits for the load. Pass
 * `null` to load nothing. The model is unloaded when the source or a load
 * option changes and on unmount.
 *
 * ```tsx
 * const { transcribe, status } = useTranscription("openai/whisper-tiny");
 * const { text } = await transcribe(recordedBlob, { onToken: (t) => setDraft((d) => d + t) });
 * ```
 */
export function useTranscription(
  source: string | ModelSource | null | undefined,
  options: UseModelOptions = {},
): UseTranscriptionResult {
  const { value, status, progress, error, pending } = useLoad(source, options, loadModel);
  const transcribe = useCallback(
    (audio: AudioInput, transcribeOptions?: TranscribeOptions): Promise<Transcription> => {
      const current = pending.current;
      if (current === undefined) {
        return Promise.reject(new WebslmError("INVALID_STATE", "no model is loaded or loading"));
      }
      return current.then((model) => model.transcribe(audio, transcribeOptions));
    },
    [pending],
  );
  return { model: value, status, progress, error, transcribe };
}
