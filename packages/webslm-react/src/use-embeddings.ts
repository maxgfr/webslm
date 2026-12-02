import { useCallback } from "react";
import {
  loadModel,
  WebslmError,
  type EmbedOptions,
  type Embeddings,
  type LoadProgress,
  type Model,
  type ModelSource,
} from "webslm";

import { useLoad, type ModelStatus, type UseModelOptions } from "./use-load.js";

export interface UseEmbeddingsResult {
  /** The loaded encoder, once `status` is `"ready"`. */
  readonly model: Model | undefined;
  readonly status: ModelStatus;
  /** Latest progress event of the current load. */
  readonly progress: LoadProgress | undefined;
  readonly error: WebslmError | undefined;
  /** Embeds texts (see `Model.embed`). Callable during the load: it waits for the model. */
  readonly embed: (texts: string | readonly string[], options?: EmbedOptions) => Promise<Embeddings>;
}

/**
 * Loads an encoder (an embedding model: BERT, ModernBERT, model2vec) and
 * gives an `embed` function that can be called right away: it waits for the
 * load. Pass `null` to load nothing. The model is unloaded when the source
 * or a load option changes and on unmount.
 *
 * ```tsx
 * const { embed, status } = useEmbeddings("sentence-transformers/all-MiniLM-L6-v2");
 * const { vectors } = await embed(["A cat sleeps.", "A kitten naps."]);
 * ```
 */
export function useEmbeddings(
  source: string | ModelSource | null | undefined,
  options: UseModelOptions = {},
): UseEmbeddingsResult {
  const { value, status, progress, error, pending } = useLoad(source, options, loadModel);
  const embed = useCallback(
    (texts: string | readonly string[], embedOptions?: EmbedOptions): Promise<Embeddings> => {
      const current = pending.current;
      if (current === undefined) {
        return Promise.reject(new WebslmError("INVALID_STATE", "no model is loaded or loading"));
      }
      return current.then((model) => model.embed(texts, embedOptions));
    },
    [pending],
  );
  return { model: value, status, progress, error, embed };
}
