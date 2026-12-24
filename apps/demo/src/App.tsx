import { useEffect, useId, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import {
  getWebGpuAdapterSummary,
  recommendedSampling,
  splitReasoning,
  type MediaPart,
  type GenerationResult,
  type HubModel,
  type LoadProgress,
  type Model,
  type ModelInfo,
  type WasmFlavour,
} from "webslm";
import { useChat, useModel } from "webslm-react";

import { BrowseDialog } from "./BrowseDialog";
import { CachePanel } from "./CachePanel";
import { CATALOG, formatBytes, formatMs, type CatalogModel } from "./catalog";
import { AttachIcon, ChipIcon, DownloadIcon, PlusIcon, SearchIcon, SendIcon, StopIcon } from "./icons";

type Quant = "q8" | "q4";

interface Choice {
  readonly repo: string;
  readonly name: string;
  readonly thinking: boolean;
  readonly sizeBytes?: number;
}

function fromCatalog(model: CatalogModel): Choice {
  return {
    repo: model.repo,
    name: model.name,
    thinking: model.thinking === true,
    sizeBytes: model.sizeBytes,
  };
}

/**
 * The model selected on arrival: LFM2.5 350M on the CPU (small, and it
 * follows a conversation), Qwen3.5 0.8B where WebGPU runs it fast.
 */
const CPU_DEFAULT = "LiquidAI/LFM2.5-350M";
const GPU_DEFAULT = "Qwen/Qwen3.5-0.8B";

function catalogChoice(repo: string): Choice {
  return fromCatalog(CATALOG.find((m) => m.repo === repo) ?? CATALOG[0]!);
}

const SUGGESTIONS = [
  "What is the capital of France? Answer in one sentence.",
  "Write a haiku about the sea.",
  "Explain what WebAssembly is to a ten-year-old.",
];

/**
 * Advanced engine options from the page URL, to compare WebAssembly builds:
 * `?wasm=simd|relaxed|threads` and `?threads=N`.
 */
function engineOptionsFromUrl(): { wasmFlavour?: WasmFlavour; threads?: number } {
  const params = new URLSearchParams(globalThis.location?.search ?? "");
  const wasm = params.get("wasm");
  const threads = Number.parseInt(params.get("threads") ?? "", 10);
  return {
    ...(wasm === "simd" || wasm === "relaxed" || wasm === "threads" ? { wasmFlavour: wasm } : {}),
    ...(threads > 0 ? { threads } : {}),
  };
}

const ENGINE_OPTIONS = engineOptionsFromUrl();

export function App() {
  const [choice, setChoice] = useState<Choice>(() => catalogChoice(CPU_DEFAULT));
  const picked = useRef(false);
  const choose = (next: Choice) => {
    picked.current = true;
    setChoice(next);
  };
  const [quant, setQuant] = useState<Quant>("q8");
  const [request, setRequest] = useState<{ choice: Choice; quant: Quant } | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const [cacheVersion, setCacheVersion] = useState(0);
  const [thinking, setThinking] = useState(false);

  const { model, status, progress, error } = useModel(request?.choice.repo ?? null, {
    quant: request?.quant ?? "q8",
    ...ENGINE_OPTIONS,
  });

  // With a WebGPU adapter, start from the larger default, unless the
  // visitor already picked a model.
  useEffect(() => {
    let live = true;
    void getWebGpuAdapterSummary().then((adapter) => {
      if (live && adapter !== null && !picked.current) setChoice(catalogChoice(GPU_DEFAULT));
    });
    return () => {
      live = false;
    };
  }, []);

  // Refresh the storage panel once a load finishes (it may have downloaded).
  useEffect(() => {
    if (status === "ready" || status === "error") setCacheVersion((v) => v + 1);
  }, [status]);

  const loadedChoice = status === "ready" ? request?.choice : undefined;
  const isCurrent =
    request !== null && request.choice.repo === choice.repo && request.quant === quant;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="wordmark">webslm</span>
          <span className="tagline">
            Small language models running in this tab, from their original Hugging Face weights.
          </span>
        </div>
        <nav className="topbar-links">
          <a className="topbar-link" href="./images.html">
            Image generation
          </a>
          <a className="topbar-link" href="/about/">
            About
          </a>
          <a className="topbar-link" href="https://github.com/maxgfr/webslm">
            Source on GitHub
          </a>
        </nav>
      </header>

      <div className="layout">
        <aside className="sidebar" aria-label="Model">
          <ModelPicker
            choice={choice}
            onChoose={choose}
            onBrowse={() => setBrowsing(true)}
            quant={quant}
            onQuant={setQuant}
          />
          <div className="load-row">
            <button
              type="button"
              className="button button-primary button-wide"
              disabled={isCurrent && status !== "error"}
              onClick={() => setRequest({ choice, quant })}
            >
              <DownloadIcon />
              {isCurrent && status === "loading"
                ? "Loading…"
                : isCurrent && status === "ready"
                  ? "Loaded"
                  : isCurrent && status === "error"
                    ? "Try again"
                    : `Load ${choice.name}`}
            </button>
          </div>
          {status === "loading" && <LoadProgressView progress={progress} />}
          {status === "error" && error !== undefined && (
            <p className="error-text" role="alert">
              {describeError(error.code, error.message)}
            </p>
          )}
          {model !== undefined && <ModelDetails info={model.info()} />}
          <CachePanel refreshKey={cacheVersion} />
        </aside>

        <main className="main">
          <Chat
            key={model === undefined ? "none" : `${request?.choice.repo}:${request?.quant}`}
            model={model}
            name={loadedChoice?.name}
            thinkingAvailable={loadedChoice?.thinking === true}
            thinking={thinking}
            onThinking={setThinking}
            loading={status === "loading"}
          />
        </main>
      </div>

      <BrowseDialog
        open={browsing}
        onClose={() => setBrowsing(false)}
        onPick={(hub: HubModel) => {
          choose({
            repo: hub.repo,
            name: hub.repo.split("/").pop() ?? hub.repo,
            thinking: THINKING_MODEL_TYPES.includes(hub.modelType ?? ""),
            ...(hub.sizeBytes === undefined ? {} : { sizeBytes: hub.sizeBytes }),
          });
          setBrowsing(false);
        }}
      />
    </div>
  );
}

/** Architectures whose chat templates read `enable_thinking`. */
const THINKING_MODEL_TYPES: readonly string[] = ["qwen3", "qwen3_5", "qwen3_5_text", "lfm3"];

function describeError(code: string, message: string): string {
  switch (code) {
    case "UNAUTHORIZED":
      return "This repository is gated or private. Accept its terms on Hugging Face, or pick another model.";
    case "UNSUPPORTED_MODEL":
      return `This model cannot run in webslm yet: ${message}`;
    case "NETWORK":
      return `The download failed: ${message}. Check your connection and try again; it resumes where it stopped.`;
    case "CACHE":
      return `The browser refused to store the model: ${message}. Free some space and try again.`;
    default:
      return message;
  }
}

function ModelPicker({
  choice,
  onChoose,
  onBrowse,
  quant,
  onQuant,
}: {
  readonly choice: Choice;
  readonly onChoose: (choice: Choice) => void;
  readonly onBrowse: () => void;
  readonly quant: Quant;
  readonly onQuant: (quant: Quant) => void;
}) {
  const custom = !CATALOG.some((m) => m.repo === choice.repo);
  return (
    <section className="panel" aria-labelledby="picker-heading">
      <div className="panel-head">
        <h2 id="picker-heading">Model</h2>
        <button type="button" className="link-button" onClick={onBrowse}>
          <SearchIcon />
          Browse Hugging Face
        </button>
      </div>
      <fieldset className="model-list">
        <legend className="visually-hidden">Choose a model</legend>
        {CATALOG.map((model) => (
          <label key={model.repo} className="model-option">
            <input
              type="radio"
              name="model"
              value={model.repo}
              checked={choice.repo === model.repo}
              onChange={() => onChoose(fromCatalog(model))}
            />
            <span className="model-text">
              <span className="model-name">
                {model.name}
                {model.thinking === true && <span className="tag">Thinking</span>}
              </span>
              <span className="model-meta tabular">
                {formatBytes(model.sizeBytes)} download · {model.note}
              </span>
            </span>
          </label>
        ))}
        {custom && (
          <label className="model-option">
            <input type="radio" name="model" value={choice.repo} checked readOnly />
            <span className="model-text">
              <span className="model-name">{choice.name}</span>
              <span className="model-meta tabular">
                {choice.repo}
                {choice.sizeBytes === undefined ? "" : ` · ${formatBytes(choice.sizeBytes)} download`}
              </span>
            </span>
          </label>
        )}
      </fieldset>
      <p className="muted small">
        Bigger models answer better. The smallest lose track of a conversation after a turn or
        two; LFM2.5 and the Qwen models remember what was said.
      </p>

      <fieldset className="segmented">
        <legend>Weights</legend>
        <label>
          <input
            type="radio"
            name="quant"
            value="q8"
            checked={quant === "q8"}
            onChange={() => onQuant("q8")}
          />
          <span>8-bit</span>
        </label>
        <label>
          <input
            type="radio"
            name="quant"
            value="q4"
            checked={quant === "q4"}
            onChange={() => onQuant("q4")}
          />
          <span>
            4-bit <span className="tag tag-warn">Experimental</span>
          </span>
        </label>
      </fieldset>
      <p className="muted small">
        {quant === "q8"
          ? "8-bit keeps answers close to the original model."
          : "4-bit uses about half the memory of 8-bit; answers drift more from the original."}
      </p>
    </section>
  );
}

function LoadProgressView({ progress }: { readonly progress: LoadProgress | undefined }) {
  const phase = progress?.phase ?? "resolve";
  const total = progress?.overallTotalBytes ?? 0;
  const done = progress?.overallLoadedBytes ?? 0;
  const ratio = total > 0 ? Math.min(1, done / total) : undefined;
  const label =
    phase === "resolve"
      ? "Looking up the model on Hugging Face"
      : phase === "download"
        ? progress?.cached === true
          ? "Reading from browser storage"
          : "Downloading"
        : phase === "load"
          ? "Preparing weights"
          : "Ready";
  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="progress-line">
        <span>{label}</span>
        {ratio !== undefined && <span className="tabular">{Math.round(ratio * 100)}%</span>}
      </div>
      <div
        className={ratio === undefined ? "meter meter-indeterminate" : "meter"}
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={ratio === undefined ? undefined : Math.round(ratio * 100)}
      >
        <span style={ratio === undefined ? undefined : { width: `${ratio * 100}%` }} />
      </div>
      {phase === "download" && total > 0 && (
        <p className="muted small tabular">
          {formatBytes(done)} of {formatBytes(total)}
          {progress?.file === undefined ? "" : ` · ${progress.file}`}
        </p>
      )}
    </div>
  );
}

function ModelDetails({ info }: { readonly info: ModelInfo }) {
  const weights = info.files.find((f) => f.file.endsWith(".safetensors"));
  const rows: [string, string][] = [
    ["Backend", info.backend],
    ...(info.cpu === undefined
      ? []
      : ([["CPU kernels", `${info.cpu.kernels} (${info.cpu.flavour} build)`]] as [string, string][])),
    ["Weights", `${info.quant.replace("_0", "").toUpperCase()} · ${info.numLayers} layers`],
    ["Source", info.fromCache ? "Browser storage (no download)" : "Downloaded from Hugging Face"],
    ...(info.weightCache.status === "off"
      ? []
      : ([
          [
            "Conversion",
            info.weightCache.status === "hit"
              ? "Read from browser storage"
              : info.weightCache.status === "written"
                ? "Converted, stored for next time"
                : "Converted (could not be stored)",
          ],
        ] as [string, string][])),
    ["Load time", formatMs(info.loadTimeMs)],
    ["Context", `${info.contextLength.toLocaleString()} tokens`],
  ];
  return (
    <section className="panel" aria-labelledby="details-heading">
      <div className="panel-head">
        <h2 id="details-heading">Loaded</h2>
        <span className="backend">
          <ChipIcon />
          {info.backend}
        </span>
      </div>
      <dl className="facts">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {weights?.sha256 !== undefined && (
        <p className="hash muted small" title={weights.sha256}>
          SHA-256 <code>{weights.sha256.slice(0, 16)}…</code>
        </p>
      )}
      <p className="muted small">
        {info.device === "webgpu"
          ? "Runs on this device's GPU through WebGPU."
          : info.cpu === undefined || info.cpu.threads === 1
            ? "Runs on one CPU thread through WebAssembly."
            : `Runs on ${info.cpu.threads} CPU threads through WebAssembly.`}
        {info.deviceNote === undefined ? "" : ` ${info.deviceNote}.`}
      </p>
    </section>
  );
}

/** Time to first token and approximate decode speed while an answer streams. */
function useLiveMetrics(streamingText: string, isGenerating: boolean) {
  const started = useRef<number | undefined>(undefined);
  const first = useRef<number | undefined>(undefined);
  const deltas = useRef(0);
  const [, tick] = useState(0);

  useEffect(() => {
    if (isGenerating) {
      started.current = performance.now();
      first.current = undefined;
      deltas.current = 0;
    }
  }, [isGenerating]);

  useEffect(() => {
    if (!isGenerating || streamingText === "") return;
    // Each delta carries about one token.
    deltas.current++;
    first.current ??= performance.now();
  }, [streamingText, isGenerating]);

  useEffect(() => {
    if (!isGenerating) return;
    const timer = setInterval(() => tick((t) => t + 1), 250);
    return () => clearInterval(timer);
  }, [isGenerating]);

  if (!isGenerating || started.current === undefined) return undefined;
  const nowMs = performance.now();
  const ttft = first.current === undefined ? undefined : first.current - started.current;
  const decodeSeconds = first.current === undefined ? 0 : (nowMs - first.current) / 1000;
  const rate = decodeSeconds > 0.25 && deltas.current > 1 ? (deltas.current - 1) / decodeSeconds : undefined;
  return { ttft, rate, elapsed: nowMs - started.current };
}

interface Turn {
  readonly role: string;
  readonly content: string;
  readonly media?: readonly MediaPart[];
  readonly result?: GenerationResult;
  /** The prompt opened the reasoning block: an answer stopped before its end is all reasoning. */
  readonly opened?: boolean;
}

function Chat({
  model,
  name,
  thinkingAvailable,
  thinking,
  onThinking,
  loading,
}: {
  readonly model: Model | undefined;
  readonly name: string | undefined;
  readonly thinkingAvailable: boolean;
  readonly thinking: boolean;
  readonly onThinking: (on: boolean) => void;
  readonly loading: boolean;
}) {
  const [results, setResults] = useState<readonly (GenerationResult & { readonly opened: boolean })[]>([]);
  // `undefined`: the model's recommended sampling.
  const [temperature, setTemperature] = useState<number | undefined>();
  const defaultTemperature =
    model === undefined ? undefined : modelTemperature(model.info(), thinkingAvailable && thinking);
  const chat = useChat(model, {
    maxTokens: 1024,
    // Long conversations drop their oldest turns (the system prompt stays)
    // instead of stopping when the context is full.
    contextShift: true,
    ...(temperature === undefined ? {} : { temperature }),
    ...(thinkingAvailable ? { templateKwargs: { enable_thinking: thinking } } : {}),
    onFinish: (_message, result) => setResults((r) => [...r, { ...result, opened: opensReasoning }]),
  });
  const live = useLiveMetrics(chat.streamingText, chat.isGenerating);
  const [draft, setDraft] = useState("");
  // Images (and videos) attached to the next message, for vision-language
  // models.
  const [attachments, setAttachments] = useState<readonly File[]>([]);
  const vision = model?.info().vision;
  const attachInput = useRef<HTMLInputElement>(null);
  const log = useRef<HTMLDivElement>(null);
  const thinkingId = useId();
  const temperatureId = useId();
  // Whether the prompt opens the reasoning block itself (Qwen3.5 and LFM3
  // with thinking on): the answer then streams from inside it.
  const [opensReasoning, setOpensReasoning] = useState(false);
  useEffect(() => {
    setOpensReasoning(false);
    if (model === undefined || !thinkingAvailable) return;
    let live = true;
    model
      .renderChat([{ role: "user", content: "Hi" }], { enable_thinking: thinking })
      .then((prompt) => live && setOpensReasoning(prompt.trimEnd().endsWith("<think>")))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [model, thinking, thinkingAvailable]);

  const turns: Turn[] = useMemo(() => {
    let answer = 0;
    return chat.messages.map((m) => {
      if (m.role !== "assistant") return m;
      const result = results[answer++];
      if (result === undefined) return m;
      // Left out, it is inferred from the answer.
      return { ...m, result, ...(result.opened ? { opened: true } : {}) };
    });
  }, [chat.messages, results]);

  // Follow the answer while it streams, unless the reader scrolled up.
  useEffect(() => {
    const element = log.current;
    if (element === null) return;
    const nearBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 120;
    if (nearBottom) element.scrollTop = element.scrollHeight;
  }, [chat.streamingText, turns.length]);

  // A model without vision drops what was attached for another one.
  useEffect(() => {
    if (vision === undefined) setAttachments([]);
  }, [vision]);

  function submit(event?: FormEvent) {
    event?.preventDefault();
    const text = draft.trim();
    if ((text === "" && attachments.length === 0) || model === undefined || chat.isGenerating) return;
    if (attachments.length === 0) {
      chat.send(text);
    } else {
      const media: MediaPart[] = attachments.map((file) =>
        file.type.startsWith("video/") ? { type: "video", video: file } : { type: "image", image: file },
      );
      chat.send(text === "" ? "Describe this." : text, media);
      setAttachments([]);
    }
    setDraft("");
  }

  function attach(files: FileList | null) {
    if (files === null) return;
    const accepted = [...files].filter(
      (f) => f.type.startsWith("image/") || (vision?.videos === true && f.type.startsWith("video/")),
    );
    setAttachments((current) => [...current, ...accepted]);
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) submit(event);
  }

  const last = results.at(-1);

  // The last question, answered or not: asked again in place of what followed it.
  const asked = chat.messages.map((m) => m.role).lastIndexOf("user");
  const canRetry = model !== undefined && !chat.isGenerating && asked >= 0;
  function retry() {
    const question = chat.messages[asked];
    if (!canRetry || question === undefined) return;
    const before = chat.messages.slice(0, asked);
    setResults((r) => r.slice(0, before.filter((m) => m.role === "assistant").length));
    chat.setMessages(before);
    chat.send(question.content, question.media);
  }

  return (
    <section className="chat" aria-label="Conversation">
      <div className="chat-head">
        <div className="chat-title">
          <h1>{name ?? "No model loaded"}</h1>
          <Metrics live={live} last={chat.isGenerating ? undefined : last} />
        </div>
        <button
          type="button"
          className="button"
          disabled={chat.messages.length === 0 && !chat.isGenerating}
          onClick={() => {
            chat.clear();
            setResults([]);
          }}
        >
          <PlusIcon />
          New conversation
        </button>
      </div>

      <div className="log" ref={log} aria-live="polite" aria-busy={chat.isGenerating}>
        {turns.length === 0 && !chat.isGenerating ? (
          <div className="empty">
            {model === undefined ? (
              <>
                <h2>{loading ? "Getting the model ready" : "Pick a model, then load it"}</h2>
                <p>
                  The weights download once from Hugging Face and stay in this browser, so the next
                  visit loads offline. Nothing you type leaves your device.
                </p>
              </>
            ) : (
              <>
                <h2>Ask anything</h2>
                <ul className="suggestions">
                  {SUGGESTIONS.map((s) => (
                    <li key={s}>
                      <button type="button" className="suggestion" onClick={() => chat.send(s)}>
                        {s}
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        ) : (
          <ol className="turns">
            {turns.map((turn, i) => (
              <Message
                key={i}
                role={turn.role}
                content={turn.content}
                media={turn.media}
                result={turn.result}
                opened={turn.opened}
                onRetry={canRetry && i === turns.length - 1 ? retry : undefined}
              />
            ))}
            {chat.isGenerating && (
              <Message role="assistant" content={chat.streamingText} opened={opensReasoning} streaming />
            )}
          </ol>
        )}
        {chat.error !== undefined && (
          <p className="error-text" role="alert">
            {chat.error.message}{" "}
            {canRetry && turns.at(-1)?.role === "user" && (
              <button type="button" className="link-button" onClick={retry}>
                Try again
              </button>
            )}
          </p>
        )}
      </div>

      <form className="composer" onSubmit={submit}>
        <label className="visually-hidden" htmlFor="prompt">
          Message
        </label>
        {attachments.length > 0 && (
          <ul className="attachments" aria-label="Attachments">
            {attachments.map((file, i) => (
              <li key={`${file.name}-${i}`} className="attachment">
                <Thumbnail file={file} />
                <span className="attachment-name">{file.name}</span>
                <button
                  type="button"
                  className="link-button"
                  aria-label={`Remove ${file.name}`}
                  onClick={() => setAttachments((current) => current.filter((_, j) => j !== i))}
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        )}
        <textarea
          id="prompt"
          rows={2}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder={model === undefined ? "Load a model to start" : "Message the model"}
          disabled={model === undefined}
        />
        <div className="composer-bar">
          <div className="composer-controls">
            {vision !== undefined && (
              <>
                <input
                  ref={attachInput}
                  type="file"
                  className="visually-hidden"
                  tabIndex={-1}
                  aria-hidden="true"
                  accept={vision.videos ? "image/*,video/*" : "image/*"}
                  multiple
                  onChange={(e) => {
                    attach(e.target.files);
                    e.target.value = "";
                  }}
                />
                <button
                  type="button"
                  className="button"
                  onClick={() => attachInput.current?.click()}
                  disabled={chat.isGenerating}
                >
                  <AttachIcon />
                  {vision.videos ? "Attach image or video" : "Attach image"}
                </button>
              </>
            )}
            {thinkingAvailable ? (
              <label className="switch" htmlFor={thinkingId}>
                <input
                  id={thinkingId}
                  type="checkbox"
                  role="switch"
                  checked={thinking}
                  onChange={(e) => onThinking(e.target.checked)}
                  disabled={chat.isGenerating}
                />
                <span className="switch-track" aria-hidden="true" />
                Think before answering
              </label>
            ) : (
              <span className="muted small">Enter to send, Shift+Enter for a new line</span>
            )}
            {defaultTemperature !== undefined && (
              <span className="temperature">
                <label htmlFor={temperatureId}>Temperature</label>
                <input
                  id={temperatureId}
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={temperature ?? defaultTemperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  disabled={chat.isGenerating}
                />
                <output className="tabular" htmlFor={temperatureId}>
                  {(temperature ?? defaultTemperature).toFixed(2)}
                  {temperature === undefined ? " recommended" : ""}
                </output>
                {temperature !== undefined && (
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => setTemperature(undefined)}
                    disabled={chat.isGenerating}
                  >
                    Reset
                  </button>
                )}
              </span>
            )}
          </div>
          {chat.isGenerating ? (
            <button type="button" className="button button-primary" onClick={chat.stop}>
              <StopIcon />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              className="button button-primary"
              disabled={model === undefined || (draft.trim() === "" && attachments.length === 0)}
            >
              <SendIcon />
              Send
            </button>
          )}
        </div>
      </form>
    </section>
  );
}

/**
 * The temperature a generation of `info` uses when the call sets none: its
 * model card's (curated models and their families), else its
 * `generation_config.json`'s, else 0 (greedy decoding).
 */
function modelTemperature(info: ModelInfo, thinking: boolean): number {
  const recommended = recommendedSampling(
    { repo: info.repo, modelType: info.modelType, doSample: info.generationConfig.doSample },
    thinking,
  );
  if (recommended !== undefined) return recommended.temperature;
  const config = info.generationConfig;
  return config.doSample === true ? (config.temperature ?? 1) : 0;
}

function Metrics({
  live,
  last,
}: {
  readonly live: ReturnType<typeof useLiveMetrics>;
  readonly last: GenerationResult | undefined;
}) {
  if (live !== undefined) {
    return (
      <p className="metrics tabular" aria-label="Live metrics">
        <span>
          First token{" "}
          <strong>{live.ttft === undefined ? formatMs(live.elapsed) + "…" : formatMs(live.ttft)}</strong>
        </span>
        <span>
          Speed <strong>{live.rate === undefined ? "…" : `${live.rate.toFixed(1)} tokens/s`}</strong>
        </span>
      </p>
    );
  }
  if (last === undefined) return null;
  return (
    <p className="metrics tabular" aria-label="Last answer metrics">
      <span>
        First token <strong>{formatMs(last.timeToFirstTokenMs)}</strong>
      </span>
      <span>
        Speed <strong data-testid="tokens-per-second">{last.tokensPerSecond.toFixed(1)} tokens/s</strong>
      </span>
      <span>
        <strong>{last.generatedTokens}</strong> tokens
        {last.reusedTokens > 0 ? `, ${last.reusedTokens} reused from cache` : ""}
      </span>
    </p>
  );
}

/** A small preview of an attached image or video. */
function Thumbnail({ file }: { readonly file: Blob }) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);
  if (url === undefined) return null;
  return file.type.startsWith("video/") ? (
    <video className="thumbnail" src={url} muted aria-label="Attached video" />
  ) : (
    <img className="thumbnail" src={url} alt="Attached image" />
  );
}

function Message({
  role,
  content,
  media,
  result,
  opened,
  streaming = false,
  onRetry,
}: {
  readonly role: string;
  readonly content: string;
  readonly media?: readonly MediaPart[] | undefined;
  readonly result?: GenerationResult | undefined;
  /** The prompt opened the reasoning block (inferred when left out). */
  readonly opened?: boolean | undefined;
  readonly streaming?: boolean;
  /** Asks for another answer to the same question. */
  readonly onRetry?: (() => void) | undefined;
}) {
  const [copied, setCopied] = useState<"yes" | "failed" | undefined>();
  useEffect(() => {
    if (copied === undefined) return;
    const timer = setTimeout(() => setCopied(undefined), 2000);
    return () => clearTimeout(timer);
  }, [copied]);
  if (role === "user") {
    return (
      <li className="turn turn-user">
        {media !== undefined && media.length > 0 && (
          <div className="turn-media">
            {media.map((part, i) =>
              part.type === "image" && part.image instanceof Blob ? (
                <Thumbnail key={i} file={part.image} />
              ) : part.type === "video" && part.video instanceof Blob ? (
                <Thumbnail key={i} file={part.video} />
              ) : null,
            )}
          </div>
        )}
        <p>{content}</p>
      </li>
    );
  }
  const { text, reasoning, open } = splitReasoning(content, opened);
  return (
    <li className="turn turn-assistant">
      {(reasoning !== "" || open) && (
        <details className="reasoning" open={open}>
          <summary>{open && streaming ? "Thinking…" : "Reasoning"}</summary>
          <p>{reasoning}</p>
        </details>
      )}
      <p className={streaming ? "answer streaming" : "answer"}>
        {text}
        {streaming && <span className="caret" aria-hidden="true" />}
      </p>
      {result !== undefined && (
        <p className="turn-meta tabular">
          {result.tokensPerSecond.toFixed(1)} tokens/s · first token {formatMs(result.timeToFirstTokenMs)}
          {result.finishReason === "aborted" ? " · stopped" : ""}
          {result.finishReason === "length" ? " · hit the length limit" : ""}
        </p>
      )}
      {!streaming && (
        <div className="turn-actions">
          <button
            type="button"
            className="link-button"
            disabled={text.trim() === ""}
            onClick={() => {
              navigator.clipboard.writeText(text.trim()).then(
                () => setCopied("yes"),
                () => setCopied("failed"),
              );
            }}
          >
            {copied === undefined ? "Copy" : copied === "yes" ? "Copied" : "Could not copy"}
          </button>
          {onRetry !== undefined && (
            <button type="button" className="link-button" onClick={onRetry}>
              Try again
            </button>
          )}
        </div>
      )}
    </li>
  );
}
