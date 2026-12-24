import { useEffect, useRef, useState, type MutableRefObject } from "react";
import { WebslmError, type LoadModelOptions, type LoadProgress, type ModelSource } from "webslm";

/** Lifecycle of a model load. */
export type ModelStatus = "idle" | "loading" | "ready" | "error";

/** Options of the loading hooks: those of `loadModel`, minus the signal (the hook owns it). */
export type UseModelOptions = Omit<LoadModelOptions, "signal">;

interface LoadState<T> {
  /** Increases with every load the hook starts (0 before the first). */
  readonly loadId: number;
  readonly value: T | undefined;
  readonly status: ModelStatus;
  readonly progress: LoadProgress | undefined;
  readonly error: WebslmError | undefined;
}

/** Gives every `files` or `fetch` source object a stable id. */
const objectIds = new WeakMap<object, number>();
let nextObjectId = 1;

/** Identifies a source: a new key means a new load. Objects are keyed by identity. */
function sourceKey(source: string | ModelSource | null | undefined): string {
  if (source === null || source === undefined) return "";
  if (typeof source === "string") return `hub:${source}`;
  if ("hub" in source) {
    const { hub, revision, hubUrl, file } = source;
    return `hub:${[hub, revision, hubUrl, file].map((part) => part ?? "").join("@")}`;
  }
  let id = objectIds.get(source);
  if (id === undefined) {
    id = nextObjectId++;
    objectIds.set(source, id);
  }
  return `object:${id}`;
}

function toError(error: unknown): WebslmError {
  return error instanceof WebslmError ? error : new WebslmError("ENGINE", String(error), { cause: error });
}

/**
 * Shared engine of `useModel` and `useLLM`: loads with `loader` when the
 * source or a load option changes, and unloads the previous value and on
 * unmount. `pending` holds the current load, for calls made before it ends.
 */
export function useLoad<T extends { unload(): Promise<void> }>(
  source: string | ModelSource | null | undefined,
  options: UseModelOptions,
  loader: (source: string | ModelSource, options: LoadModelOptions) => Promise<T>,
): LoadState<T> & { readonly pending: MutableRefObject<Promise<T> | undefined> } {
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const pending = useRef<Promise<T> | undefined>(undefined);
  const loads = useRef(0);
  const [state, setState] = useState<LoadState<T>>({
    loadId: 0,
    value: undefined,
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
    options.kvCache ?? "",
    options.kvResidual ?? "",
    options.kvBudget ?? "",
    options.worker ?? "",
    options.token ?? "",
    options.cacheDir ?? "",
  ].join("|");

  useEffect(() => {
    if (source === null || source === undefined) {
      pending.current = undefined;
      setState({ loadId: loads.current, value: undefined, status: "idle", progress: undefined, error: undefined });
      return;
    }
    const controller = new AbortController();
    let loaded: T | undefined;
    let active = true;
    const loadId = ++loads.current;
    setState({ loadId, value: undefined, status: "loading", progress: undefined, error: undefined });
    // The latest `onProgress` is read through the ref on every event.
    const { onProgress: _initial, ...rest } = optionsRef.current;
    void _initial;
    const promise = loader(source, {
      ...rest,
      signal: controller.signal,
      onProgress: (progress) => {
        if (active) setState((s) => ({ ...s, progress }));
        optionsRef.current.onProgress?.(progress);
      },
    }).then(
      (value) => {
        if (!active) {
          void value.unload();
          throw new WebslmError("DISPOSED", "the model was unloaded");
        }
        loaded = value;
        setState((s) => ({ loadId, value, status: "ready", progress: s.progress, error: undefined }));
        return value;
      },
      (error: unknown) => {
        const typed = toError(error);
        if (active) {
          setState((s) => ({ loadId, value: undefined, status: "error", progress: s.progress, error: typed }));
        }
        throw typed;
      },
    );
    // Callers waiting on `pending` see the error; nobody else has to.
    promise.catch(() => {});
    pending.current = promise;
    return () => {
      active = false;
      controller.abort();
      if (pending.current === promise) pending.current = undefined;
      if (loaded !== undefined) void loaded.unload();
    };
    // `key` captures everything that requires a reload.
  }, [key]);

  return { ...state, pending };
}
