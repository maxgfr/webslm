import { useEffect, useId, useRef, useState } from "react";
import {
  fitParams,
  formatParams,
  getBrowserResources,
  type BrowserResources,
  type HubModel,
} from "webslm";
import { useModelSearch } from "webslm-react";

import { formatBytes } from "./catalog";
import { CloseIcon, ExternalIcon, LockIcon, SearchIcon } from "./icons";

/** This browser's memory, storage and WebGPU limits, read once the dialog opens. */
function useBrowserResources(open: boolean): BrowserResources | undefined {
  const [resources, setResources] = useState<BrowserResources>();
  useEffect(() => {
    if (!open || resources !== undefined) return;
    let live = true;
    getBrowserResources().then(
      (r) => live && setResources(r),
      () => live && setResources({}),
    );
    return () => {
      live = false;
    };
  }, [open, resources]);
  return resources;
}

/** Whether a model fits this browser: fits, tight or too big (from its parameter count). */
function FitBadge({ params, resources }: { readonly params: number; readonly resources: BrowserResources }) {
  const fit = fitParams(params, resources);
  const label = {
    fits: "Fits",
    tight: "Tight",
    "too-big": "Too big",
    unknown: "Fit unknown",
  }[fit.level];
  const tone = {
    fits: "badge-ok",
    tight: "badge-gated",
    "too-big": "badge-no",
    unknown: "badge-quiet",
  }[fit.level];
  const usable =
    fit.usableBytes === undefined
      ? "this browser does not report its memory"
      : `this browser can use about ${formatBytes(fit.usableBytes)}`;
  return (
    <span
      className={`badge ${tone}`}
      title={`About ${formatBytes(fit.neededBytes)} in ${fit.quant}; ${usable}`}
      data-fit={fit.level}
    >
      {label}
      {fit.quant === "q4" && fit.level !== "too-big" ? " in q4" : ""}
    </span>
  );
}

/** Search the Hub and pick any compatible model. */
export function BrowseDialog({
  open,
  onClose,
  onPick,
}: {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly onPick: (model: HubModel) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState("");
  const [supportedOnly, setSupportedOnly] = useState(false);
  const { results, status, error } = useModelSearch(open ? query : "", {
    maxParams: 2e9,
    limit: 30,
    supportedOnly,
  });
  const titleId = useId();
  const resources = useBrowserResources(open);

  useEffect(() => {
    const element = dialog.current;
    if (element === null) return;
    if (open && !element.open) element.showModal();
    if (!open && element.open) element.close();
  }, [open]);

  return (
    <dialog
      ref={dialog}
      className="browse"
      aria-labelledby={titleId}
      onClose={onClose}
      onClick={(event) => {
        // A click on the backdrop closes the dialog.
        if (event.target === dialog.current) onClose();
      }}
    >
      <div className="browse-inner">
        <header className="browse-head">
          <h2 id={titleId}>Browse Hugging Face</h2>
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close">
            <CloseIcon />
          </button>
        </header>
        <div className="browse-search">
          <label className="search-field">
            <SearchIcon />
            <span className="visually-hidden">Search models</span>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search models, e.g. qwen, smollm, lfm"
              autoComplete="off"
              spellCheck={false}
            />
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={supportedOnly}
              onChange={(e) => setSupportedOnly(e.target.checked)}
            />
            Only models webslm can run
          </label>
        </div>
        <p className="browse-hint">
          webslm runs Llama, Mistral, Qwen2, Qwen3, Qwen3.5, LFM2 and LFM3 checkpoints in
          safetensors or GGUF, up to 2B parameters. Sorted by downloads.
        </p>
        <div className="browse-results" aria-live="polite" aria-busy={status === "searching"}>
          {status === "idle" && <p className="muted">Type at least two characters to search.</p>}
          {status === "searching" && results.length === 0 && <p className="muted">Searching…</p>}
          {status === "error" && (
            <p className="error-text">Search failed: {error?.message ?? "unknown error"}</p>
          )}
          {status === "done" && results.length === 0 && (
            <p className="muted">No models match “{query.trim()}”.</p>
          )}
          {results.length > 0 && (
            <ul className="result-list">
              {results.map((model) => (
                <li key={model.repo} className="result">
                  <div className="result-main">
                    <a
                      className="result-name"
                      href={`https://huggingface.co/${model.repo}`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      {model.repo}
                      <ExternalIcon />
                    </a>
                    <div className="badges">
                      {model.supported ? (
                        <span className="badge badge-ok">Supported</span>
                      ) : (
                        <span className="badge badge-no" title={model.reason}>
                          Not supported
                        </span>
                      )}
                      {model.gated !== false && (
                        <span className="badge badge-gated">
                          <LockIcon />
                          Gated
                        </span>
                      )}
                      {model.params !== undefined && (
                        <span className="badge">{formatParams(model.params)} params</span>
                      )}
                      {model.sizeBytes !== undefined && (
                        <span className="badge">{formatBytes(model.sizeBytes)}</span>
                      )}
                      {model.supported && model.params !== undefined && resources !== undefined && (
                        <FitBadge params={model.params} resources={resources} />
                      )}
                      {model.modelType !== undefined && (
                        <span className="badge badge-quiet">{model.modelType}</span>
                      )}
                    </div>
                    {!model.supported && model.reason !== undefined && (
                      <p className="result-reason">{model.reason}</p>
                    )}
                    {model.supported && model.gated !== false && (
                      <p className="result-reason">
                        Needs an access token: accept its terms on Hugging Face first.
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    className="button"
                    disabled={!model.supported || model.gated !== false}
                    onClick={() => onPick(model)}
                  >
                    Use
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </dialog>
  );
}
