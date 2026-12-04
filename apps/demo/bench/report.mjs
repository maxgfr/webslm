// The benchmark matrix and its Markdown report (see run.mjs).
//
//   node bench/report.mjs a.json [b.json...]   merges runs into one report
//
// (e.g. a WebGPU run and a WebAssembly run made at different times).

import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

/** Models of the benchmark, by short name. */
export const MODELS = {
  "smollm2-135m": { repo: "HuggingFaceTB/SmolLM2-135M-Instruct", name: "SmolLM2-135M" },
  "smollm2-360m": { repo: "HuggingFaceTB/SmolLM2-360M-Instruct", name: "SmolLM2-360M" },
  "qwen3-0.6b": { repo: "Qwen/Qwen3-0.6B", name: "Qwen3-0.6B" },
  "lfm2.5-350m": { repo: "LiquidAI/LFM2.5-350M", name: "LFM2.5-350M" },
  "qwen3.5-0.8b": { repo: "Qwen/Qwen3.5-0.8B", name: "Qwen3.5-0.8B", mtp: true },
};

/**
 * Where a model runs: WebGPU or the CPU, on a page that is cross-origin
 * isolated (the `threads` WebAssembly build) or not (`relaxed`, one thread).
 */
export const CONFIGS = {
  webgpu: { label: "WebGPU", device: "gpu", isolated: true },
  "wasm-threads": { label: "WebAssembly, threads", device: "cpu", isolated: true },
  wasm: { label: "WebAssembly, 1 thread", device: "cpu", isolated: false },
};

/** The prompt whose `off` run gives the speed table (the longest prompt). */
export const SPEED_PROMPT = "extract";

export function median(values) {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** A number for a table: integers from 100 on, one decimal below. */
export function fmt(value) {
  if (value === undefined || value === null || Number.isNaN(value)) return "–";
  return value >= 100 ? Math.round(value).toLocaleString("en-US") : value.toFixed(1);
}

function modelName(entry) {
  return MODELS[entry.model]?.name ?? entry.repo ?? entry.model;
}

/** What the model ran on: the engine's own description, else the config. */
function runsOn(entry) {
  return entry.result?.info?.backend ?? CONFIGS[entry.config]?.label ?? entry.config;
}

function row(cells) {
  return `| ${cells.join(" | ")} |`;
}

function speedTable(entries) {
  const lines = [
    row(["Model", "Weights", "Runs on", "Prompt tokens", "Prefill tok/s", "TTFT ms", "Decode tok/s", "Dispatches / token"]),
    row(["---", "---", "---", "---:", "---:", "---:", "---:", "---:"]),
  ];
  for (const entry of entries) {
    if (entry.kind !== "speed" || entry.result === undefined) continue;
    const speed = entry.result.speed;
    const off = speed.find((s) => s.prompt === SPEED_PROMPT && s.mode === "off") ?? speed.find((s) => s.mode === "off");
    if (off === undefined) continue;
    const m = off.median;
    lines.push(
      row([
        modelName(entry),
        entry.quant,
        runsOn(entry),
        String(m.promptTokens),
        fmt(m.prefillTokS),
        fmt(m.ttftMs),
        fmt(m.decodeTokS),
        m.dispatchesPerToken === undefined ? "–" : fmt(m.dispatchesPerToken),
      ]),
    );
  }
  return lines.length > 2 ? lines.join("\n") : undefined;
}

function speculativeTable(entries) {
  const prompts = [];
  for (const entry of entries) {
    for (const s of entry.result?.speed ?? []) if (!prompts.includes(s.prompt)) prompts.push(s.prompt);
  }
  const lines = [
    row(["Model", "Weights", "Runs on", "Mode", ...prompts]),
    row(["---", "---", "---", "---", ...prompts.map(() => "---:")]),
  ];
  let mismatch = false;
  for (const entry of entries) {
    if ((entry.kind !== "speed" && entry.kind !== "mtp") || entry.result === undefined) continue;
    // `off` comes from the plain load of the same model, weights and config.
    const plain =
      entry.kind === "speed"
        ? entry
        : entries.find(
            (e) => e.kind === "speed" && e.model === entry.model && e.quant === entry.quant && e.config === entry.config,
          );
    const offOf = (prompt) => plain?.result?.speed.find((s) => s.prompt === prompt && s.mode === "off");
    const modes = [...new Set(entry.result.speed.map((s) => s.mode))].filter((m) => m !== "off");
    for (const mode of modes) {
      const cells = prompts.map((prompt) => {
        const s = entry.result.speed.find((x) => x.prompt === prompt && x.mode === mode);
        const off = offOf(prompt);
        if (s === undefined) return "–";
        const m = s.median;
        const ratio = off === undefined ? "" : ` (${(m.decodeTokS / off.median.decodeTokS).toFixed(2)}x)`;
        const base = off === undefined ? "" : `${fmt(off.median.decodeTokS)} → `;
        // Tokens differing from `off` (greedy) would be a bug: marked.
        const same = s.sameTokensAsOff && (entry.kind === "speed" || sameAsPlain(s, off));
        if (!same) mismatch = true;
        return `${base}${fmt(m.decodeTokS)}${ratio}, ${m.accepted}/${m.drafted}${same ? "" : " †"}`;
      });
      lines.push(row([modelName(entry), entry.quant, runsOn(entry), `\`${mode}\``, ...cells]));
    }
  }
  if (lines.length <= 2) return undefined;
  const notes = ["Decode tok/s with `off` → with the mode (speed-up), then accepted / drafted tokens (medians)."];
  if (mismatch) notes.push("† the greedy tokens differ from those of `off`.");
  return `${lines.join("\n")}\n\n${notes.join(" ")}`;
}

/** Whether a run of an MTP load gave the tokens of `off` on the plain load. */
function sameAsPlain(s, off) {
  if (off === undefined || s.tokens === undefined || off.tokens === undefined) return true;
  return s.tokens.length === off.tokens.length && s.tokens.every((t, i) => t === off.tokens[i]);
}

function prefixTable(entries) {
  const lines = [
    row(["Model", "Weights", "Runs on", "Prompt tokens", "Restored", "Cold TTFT ms", "Warm TTFT ms", "Speed-up"]),
    row(["---", "---", "---", "---:", "---:", "---:", "---:", "---:"]),
  ];
  let mismatch = false;
  for (const entry of entries) {
    const prefix = entry.result?.prefix;
    if (entry.kind !== "prefix" || prefix === undefined) continue;
    const cold = prefix.coldMedian;
    const warm = prefix.warmMedian;
    if (!prefix.sameTokens) mismatch = true;
    lines.push(
      row([
        modelName(entry),
        entry.quant,
        runsOn(entry),
        String(cold.promptTokens),
        String(warm.restored),
        fmt(cold.ttftMs),
        fmt(warm.ttftMs),
        `${(cold.ttftMs / warm.ttftMs).toFixed(2)}x${prefix.sameTokens ? "" : " †"}`,
      ]),
    );
  }
  if (lines.length <= 2) return undefined;
  return lines.join("\n") + (mismatch ? "\n\n† the warm answer differs from the cold one." : "");
}

/** The Markdown report of a run (`{ meta, entries }`, as run.mjs writes it). */
export function renderMarkdown({ meta, entries }) {
  const out = [];
  out.push(
    `${meta.machine}; ${meta.browser}; ${meta.date}. Greedy answers of ${meta.tokens} tokens ` +
      `(${meta.prefixTokens} for the prefix cache), median of ${meta.runs} runs after a warm-up.`,
  );
  if (meta.gpu !== undefined) out.push(`WebGPU adapter: ${meta.gpu}.`);
  const speed = speedTable(entries);
  if (speed !== undefined) {
    out.push(
      "",
      "#### Speed",
      "",
      speed,
      "",
      `The \`${SPEED_PROMPT}\` prompt with \`speculative: "off"\`. Prefill is the prompt over the time to the first token (TTFT); ` +
        "decode counts the tokens after the first. Dispatches per decoded token on WebGPU (`decodeDispatches`).",
    );
  }
  const speculative = speculativeTable(entries);
  if (speculative !== undefined) out.push("", "#### Speculative decoding", "", speculative);
  const prefix = prefixTable(entries);
  if (prefix !== undefined) {
    out.push(
      "",
      "#### Prefix cache (OPFS)",
      "",
      prefix,
      "",
      "A long system prompt and a question: cold after `clearPrefixCache()` (computes the prompt and stores its blocks in OPFS), " +
        "warm from an empty session (reads the longest stored prefix back).",
    );
  }
  const busy = entries.map((e) => e.gpuBusyBefore).filter((b) => b !== undefined);
  if (busy.length > 0) {
    const [low, high] = [Math.min(...busy), Math.max(...busy)];
    out.push(
      "",
      `GPU utilization by other work before the WebGPU loads (\`ioreg\`): ${low === high ? low : `${low}–${high}`}%.`,
    );
  }
  const errors = entries.filter((e) => e.error !== undefined);
  if (errors.length > 0) {
    out.push("", "#### Failures", "");
    for (const e of errors) out.push(`- ${modelName(e)} ${e.quant} ${CONFIGS[e.config]?.label ?? e.config} (${e.kind}): ${e.error}`);
  }
  return out.join("\n") + "\n";
}

/** Merges reports: the entries of all, the settings of the first, every browser and date. */
export function mergeReports(reports) {
  const [first] = reports;
  const join = (key) => [...new Set(reports.map((r) => r.meta[key]).filter((v) => v !== undefined))].join(" / ");
  // Grouped by model, then by config, in the order of MODELS and CONFIGS.
  const rank = (keys, key) => (keys.includes(key) ? keys.indexOf(key) : keys.length);
  const entries = reports
    .flatMap((r) => r.entries)
    .map((entry, i) => ({ entry, i }))
    .sort(
      (a, b) =>
        rank(Object.keys(MODELS), a.entry.model) - rank(Object.keys(MODELS), b.entry.model) ||
        rank(Object.keys(CONFIGS), a.entry.config) - rank(Object.keys(CONFIGS), b.entry.config) ||
        a.i - b.i,
    )
    .map(({ entry }) => entry);
  return { meta: { ...first.meta, browser: join("browser"), date: join("date") }, entries };
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const files = process.argv.slice(2);
  if (files.length === 0) {
    console.error("usage: node bench/report.mjs a.json [b.json...]");
    process.exit(2);
  }
  process.stdout.write(renderMarkdown(mergeReports(files.map((f) => JSON.parse(readFileSync(f, "utf8"))))));
}
