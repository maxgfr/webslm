import { useEffect, useRef, useState } from "react";
import {
  loadModel,
  WebslmError,
  type LoadModelOptions,
  type LoadProgress,
  type Model,
  type ModelSource,
} from "webslm";

/** Lifecycle of a model load. */
export type ModelStatus = "idle" | "loading" | "ready" | "error";

export interface UseModelResult {
  /** The loaded model, once `status` is `"ready"`. */
  readonly model: Model | undefined;
  readonly status: ModelStatus;
  /** Latest progress event of the current load. */
  readonly progress: LoadProgress | undefined;
  readonly error: WebslmError | undefined;
}

/** Options of {@link useModel}: those of `loadModel`, minus the signal (the hook owns it). */
export type UseModelOptions = Omit<LoadModelOptions, "signal">;

/** Gives every `files` or `fetch` source object a stable id. */
const objectIds = new WeakMap<object, number>();
let nextObjectId = 1;

/** Identifies a source: a new key means a new load. Objects are keyed by identity. */
function sourceKey(source: string | ModelSource | null | undefined): string {
  if (source === null || source === undefined) return "";
  if (typeof source === "string") return `hub:${source}`;
  if ("hub" in source) return `hub:${source.hub}@${source.revision ?? ""}@${source.hubUrl ?? ""}`;
  let id = objectIds.get(source);
  if (id === undefined) {
    id = nextObjectId++;
    objectIds.set(source, id);
  }
  return `object:${id}`;
}

/**
 * Loads a model and unloads it when the source changes or the component
 * unmounts. Pass `null` to load nothing. Changing `quant`, `device`,
 * `revision`, `contextLength` or `worker` reloads; `onProgress` may change
 * freely.
 *
 * ```tsx
 * const { model, status, progress, error } = useModel("HuggingFaceTB/SmolLM2-135M-Instruct");
 * ```
 */
export function useModel(
  source: string | ModelSource | null | undefined,
  options: UseModelOptions = {},
): UseModelResult {
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const [state, setState] = useState<UseModelResult>({
    model: undefined,
    status: "idle",
    progress: undefined,
    error: undefined,
  });

  const key = [
    sourceKey(source),
    options.quant ?? "",
    options.device ?? "",
    options.revision ?? "",
    options.contextLength ?? "",
    options.worker ?? "",
    options.token ?? "",
  ].join("|");

  useEffect(() => {
    if (source === null || source === undefined) {
      setState({ model: undefined, status: "idle", progress: undefined, error: undefined });
      return;
    }
    const controller = new AbortController();
    let loaded: Model | undefined;
    let active = true;
    setState({ model: undefined, status: "loading", progress: undefined, error: undefined });
    // The latest `onProgress` is read through the ref on every event.
    const { onProgress: _initial, ...rest } = optionsRef.current;
    void _initial;
    loadModel(source, {
      ...rest,
      signal: controller.signal,
      onProgress: (progress) => {
        if (active) setState((s) => ({ ...s, progress }));
        optionsRef.current.onProgress?.(progress);
      },
    }).then(
      (model) => {
        if (!active) {
          void model.unload();
          return;
        }
        loaded = model;
        setState((s) => ({ model, status: "ready", progress: s.progress, error: undefined }));
      },
      (error: unknown) => {
        if (!active) return;
        const typed =
          error instanceof WebslmError ? error : new WebslmError("ENGINE", String(error), { cause: error });
        setState((s) => ({ model: undefined, status: "error", progress: s.progress, error: typed }));
      },
    );
    return () => {
      active = false;
      controller.abort();
      if (loaded !== undefined) void loaded.unload();
    };
    // `key` captures everything that requires a reload.
  }, [key]);

  return state;
}
