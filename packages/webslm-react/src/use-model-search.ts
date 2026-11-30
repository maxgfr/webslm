import { useEffect, useRef, useState } from "react";
import { searchModels, WebslmError, type HubModel, type SearchModelsOptions } from "webslm";

export interface UseModelSearchOptions extends Omit<SearchModelsOptions, "signal"> {
  /** Milliseconds to wait after the last keystroke (default 300). */
  readonly debounceMs?: number;
  /** Shortest query that triggers a search (default 2 characters). */
  readonly minLength?: number;
}

export interface UseModelSearchResult {
  readonly results: readonly HubModel[];
  readonly status: "idle" | "searching" | "done" | "error";
  readonly error: WebslmError | undefined;
}

/**
 * Searches the Hugging Face Hub as the query changes (debounced), marking
 * which repositories webslm can run. Stale requests are cancelled.
 *
 * ```tsx
 * const { results, status } = useModelSearch(query, { maxParams: 2e9 });
 * ```
 */
export function useModelSearch(
  query: string,
  options: UseModelSearchOptions = {},
): UseModelSearchResult {
  const [state, setState] = useState<UseModelSearchResult>({
    results: [],
    status: "idle",
    error: undefined,
  });
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const trimmed = query.trim();
  const key = [trimmed, options.maxParams ?? "", options.limit ?? "", options.supportedOnly ?? "", options.hubUrl ?? ""].join("|");

  useEffect(() => {
    const { debounceMs = 300, minLength = 2, ...search } = optionsRef.current;
    if (trimmed.length < minLength) {
      setState({ results: [], status: "idle", error: undefined });
      return;
    }
    const controller = new AbortController();
    setState((s) => ({ ...s, status: "searching", error: undefined }));
    const timer = setTimeout(() => {
      searchModels(trimmed, { ...search, signal: controller.signal }).then(
        (results) => {
          if (!controller.signal.aborted) setState({ results, status: "done", error: undefined });
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          const typed =
            error instanceof WebslmError ? error : new WebslmError("NETWORK", String(error));
          setState({ results: [], status: "error", error: typed });
        },
      );
    }, debounceMs);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key, trimmed]);

  return state;
}
