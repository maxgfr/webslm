import { loadModel, type LoadProgress, type Model, type ModelSource, type WebslmError } from "webslm";

import { useLoad, type ModelStatus, type UseModelOptions } from "./use-load.js";

export type { ModelStatus, UseModelOptions } from "./use-load.js";

export interface UseModelResult {
  /** The loaded model, once `status` is `"ready"`. */
  readonly model: Model | undefined;
  readonly status: ModelStatus;
  /** Latest progress event of the current load. */
  readonly progress: LoadProgress | undefined;
  readonly error: WebslmError | undefined;
}

/**
 * Loads a model and unloads it when the source changes or the component
 * unmounts. Pass `null` to load nothing. Changing `quant`, `device`,
 * `revision`, `contextLength`, `kvCache`, `kvResidual`, `kvBudget` or
 * `worker` reloads; `onProgress` may change
 * freely. For simple `ask`/`stream`/`chat` calls, see `useLLM`.
 *
 * ```tsx
 * const { model, status, progress, error } = useModel("HuggingFaceTB/SmolLM2-135M-Instruct");
 * ```
 */
export function useModel(
  source: string | ModelSource | null | undefined,
  options: UseModelOptions = {},
): UseModelResult {
  const { value, status, progress, error } = useLoad(source, options, loadModel);
  return { model: value, status, progress, error };
}
