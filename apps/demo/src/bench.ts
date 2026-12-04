/**
 * The browser benchmark page (`bench.html`): loads a model through the
 * public `webslm` API and measures prefill and decode speed, the time to
 * the first token, WebGPU dispatches per decoded token, speculative
 * decoding and the persistent prefix KV cache (cold and warm, on OPFS).
 *
 * `bench/run.mjs` drives it in headless Chromium through
 * `window.webslmBench.run(spec)`; the form runs one spec by hand. Every
 * generation is greedy with a fixed number of tokens (stop tokens
 * ignored), each measurement is the median of `runs` generations after an
 * untimed warm-up, and the default session is reset before each one so
 * that the whole prompt is computed again.
 */

import {
  clearPrefixCache,
  deleteCachedModel,
  loadModel,
  type GenerationResult,
  type Model,
  type ModelInfo,
  type SpeculativeMode,
} from "webslm";

// Shared with `bench chat` (crates/webslm-models/examples/bench.rs), so that
// browser and native numbers compare: `code`, `extract` and `free` are the
// prompts of the speculative decoding measurements (an answer that copies its
// context, one that extracts from it, free-form text); `prefix_system` is a
// long system prompt (about 600 tokens) for the prefix cache.
import PROMPT_FILE from "../../../fixtures/bench/prompts.json";
import "./styles.css";
import "./ai-sdk.css";

/** What one call of {@link run} measures, for one loaded model. */
export interface BenchSpec {
  /** Hugging Face repository id. */
  readonly repo: string;
  readonly quant: "q8" | "q4";
  /** `"gpu"` (WebGPU) or `"cpu"` (WebAssembly; the `threads` build when the page is cross-origin isolated). */
  readonly device: "gpu" | "cpu";
  /** Hub endpoint (the runner serves the local checkpoints). */
  readonly hubUrl?: string;
  readonly revision?: string;
  /** Load the multi-token prediction head (Qwen3.5). */
  readonly mtp?: boolean;
  /** Speculative modes of the speed runs, `"off"` first. Empty: no speed runs. */
  readonly modes: readonly SpeculativeMode[];
  readonly prompts: readonly PromptName[];
  /** Tokens generated per answer. */
  readonly tokens: number;
  /** Timed runs per measurement (the median is reported). */
  readonly runs: number;
  /** Measure the persistent prefix cache instead (loads with `prefixCache: true`). */
  readonly prefix?: { readonly tokens: number };
}

/** One generation, as measured. */
export interface Sample {
  readonly promptTokens: number;
  readonly generatedTokens: number;
  readonly ttftMs: number;
  readonly prefillTokS: number;
  readonly decodeTokS: number;
  readonly dispatchesPerToken?: number;
  readonly drafted: number;
  readonly accepted: number;
  readonly restored: number;
}

export interface SpeedResult {
  readonly prompt: PromptName;
  readonly mode: string;
  readonly samples: readonly Sample[];
  readonly median: Sample;
  /** Whether the greedy tokens equal those of `off` (always true for `off`). */
  readonly sameTokensAsOff: boolean;
  /** The tokens of the last run. */
  readonly tokens: readonly number[];
}

export interface PrefixResult {
  readonly cold: readonly Sample[];
  readonly warm: readonly Sample[];
  readonly coldMedian: Sample;
  readonly warmMedian: Sample;
  /** Whether warm answers equal cold ones. */
  readonly sameTokens: boolean;
}

export interface BenchResult {
  readonly spec: BenchSpec;
  readonly env: {
    readonly userAgent: string;
    readonly crossOriginIsolated: boolean;
    readonly hardwareConcurrency: number;
    readonly gpu?: string;
  };
  readonly info: Pick<ModelInfo, "backend" | "device" | "quant" | "cpu" | "deviceNote" | "loadTimeMs">;
  readonly speed: readonly SpeedResult[];
  readonly prefix?: PrefixResult;
}

export type PromptName = "code" | "extract" | "free";

const PROMPTS: Readonly<Record<PromptName, string>> = PROMPT_FILE;

/** Thinking off for Qwen3 and Qwen3.5 (other templates ignore it). */
const TEMPLATE_KWARGS = { enable_thinking: false } as const;

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function medianSample(samples: readonly Sample[]): Sample {
  const pick = (key: keyof Sample) => median(samples.map((s) => s[key] ?? 0));
  const dispatches = samples.every((s) => s.dispatchesPerToken !== undefined)
    ? { dispatchesPerToken: pick("dispatchesPerToken") }
    : {};
  return {
    promptTokens: pick("promptTokens"),
    generatedTokens: pick("generatedTokens"),
    ttftMs: pick("ttftMs"),
    prefillTokS: pick("prefillTokS"),
    decodeTokS: pick("decodeTokS"),
    drafted: pick("drafted"),
    accepted: pick("accepted"),
    restored: pick("restored"),
    ...dispatches,
  };
}

function sample(result: GenerationResult): Sample {
  const decoded = result.generatedTokens - 1;
  return {
    promptTokens: result.promptTokens,
    generatedTokens: result.generatedTokens,
    ttftMs: result.timeToFirstTokenMs,
    // The prompt over the time to the first token (the tokens restored from
    // the prefix cache were not computed, but count: this is what a user sees).
    prefillTokS: result.promptTokens / (result.timeToFirstTokenMs / 1000),
    decodeTokS: result.tokensPerSecond,
    ...(result.decodeDispatches === undefined || decoded <= 0
      ? {}
      : { dispatchesPerToken: result.decodeDispatches / decoded }),
    drafted: result.draftedTokens,
    accepted: result.acceptedTokens,
    restored: result.restoredTokens ?? 0,
  };
}

/** One greedy answer of `tokens` tokens from an empty session. */
async function answer(
  model: Model,
  messages: { role: "system" | "user"; content: string }[],
  tokens: number,
  speculative: SpeculativeMode,
): Promise<GenerationResult> {
  await model.reset();
  const stream = model.chat(messages, {
    maxTokens: tokens,
    temperature: 0,
    ignoreStopTokens: true,
    speculative,
    templateKwargs: TEMPLATE_KWARGS,
  });
  for await (const _ of stream) {
    // Drain the deltas; the summary has the numbers.
  }
  return stream.result;
}

const sameTokens = (a: readonly number[], b: readonly number[]) =>
  a.length === b.length && a.every((t, i) => t === b[i]);

async function gpuName(): Promise<string | undefined> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  if (gpu === undefined) return undefined;
  const adapter = await gpu.requestAdapter();
  if (adapter === null) return undefined;
  const { vendor, architecture, description } = adapter.info;
  return [vendor, architecture, description].filter((s) => s !== "").join(" ") || "unknown adapter";
}

function log(line: string) {
  console.log(`[bench] ${line}`);
  const output = document.getElementById("log");
  if (output !== null) output.textContent += `${line}\n`;
}

/** Loads the model of `spec`, measures it and unloads it. */
export async function run(spec: BenchSpec): Promise<BenchResult> {
  const env = {
    userAgent: navigator.userAgent,
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
    hardwareConcurrency: navigator.hardwareConcurrency,
    ...(await gpuName().then((gpu) => (gpu === undefined ? {} : { gpu }))),
  };
  if (spec.prefix !== undefined) await clearPrefixCache();
  log(`load ${spec.repo} ${spec.quant} on ${spec.device}${spec.mtp === true ? " with the MTP head" : ""}`);
  const model = await loadModel(
    { hub: spec.repo, ...(spec.hubUrl === undefined ? {} : { hubUrl: spec.hubUrl }) },
    {
      device: spec.device,
      quant: spec.quant,
      // Text only: Qwen3.5's vision encoder is not measured.
      vision: false,
      ...(spec.revision === undefined ? {} : { revision: spec.revision }),
      ...(spec.mtp === true ? { mtp: true } : {}),
      ...(spec.prefix === undefined ? {} : { prefixCache: true }),
    },
  );
  try {
    const modelInfo = model.info();
    const info = {
      backend: modelInfo.backend,
      device: modelInfo.device,
      quant: modelInfo.quant,
      ...(modelInfo.cpu === undefined ? {} : { cpu: modelInfo.cpu }),
      ...(modelInfo.deviceNote === undefined ? {} : { deviceNote: modelInfo.deviceNote }),
      loadTimeMs: modelInfo.loadTimeMs,
    };
    log(`loaded: ${info.backend}`);
    if (spec.device === "gpu" && info.device !== "webgpu") {
      throw new Error(`WebGPU was requested but the model runs on ${info.backend} (${info.deviceNote ?? "no note"})`);
    }
    const speed: SpeedResult[] = [];
    if (spec.modes.length > 0 && spec.prompts.length > 0) {
      // Warm-up: compiles the kernels (and pipelines of every pass width).
      for (const mode of spec.modes) {
        await answer(model, [{ role: "user", content: PROMPTS[spec.prompts[0]!] }], spec.tokens, mode);
      }
      for (const prompt of spec.prompts) {
        let reference: readonly number[] | undefined;
        for (const mode of spec.modes) {
          const samples: Sample[] = [];
          let tokens: readonly number[] = [];
          for (let i = 0; i < spec.runs; i++) {
            const result = await answer(model, [{ role: "user", content: PROMPTS[prompt] }], spec.tokens, mode);
            samples.push(sample(result));
            tokens = result.tokens;
          }
          reference ??= tokens;
          const entry: SpeedResult = {
            prompt,
            mode: String(mode),
            samples,
            median: medianSample(samples),
            sameTokensAsOff: sameTokens(tokens, reference),
            tokens,
          };
          const m = entry.median;
          log(
            `${prompt} ${entry.mode}: prefill ${m.prefillTokS.toFixed(1)} tok/s, decode ${m.decodeTokS.toFixed(1)} tok/s, ` +
              `TTFT ${m.ttftMs.toFixed(0)} ms${m.dispatchesPerToken === undefined ? "" : `, ${m.dispatchesPerToken.toFixed(1)} dispatches/token`}` +
              `${m.drafted > 0 ? `, accepted ${m.accepted}/${m.drafted}` : ""}${entry.sameTokensAsOff ? "" : " (tokens differ from off)"}`,
          );
          speed.push(entry);
        }
      }
    }
    let prefix: PrefixResult | undefined;
    if (spec.prefix !== undefined) {
      const messages: { role: "system" | "user"; content: string }[] = [
        { role: "system", content: PROMPT_FILE.prefix_system },
        { role: "user", content: PROMPT_FILE.prefix_question },
      ];
      const cold: Sample[] = [];
      const warm: Sample[] = [];
      let same = true;
      // One untimed round first, then `runs` rounds: each clears the
      // stored prefixes, answers (cold: computes and stores them), then
      // answers again from an empty session (warm: reads them from OPFS).
      for (let i = 0; i <= spec.runs; i++) {
        await clearPrefixCache();
        const first = await answer(model, messages, spec.prefix.tokens, "off");
        const second = await answer(model, messages, spec.prefix.tokens, "off");
        if (i === 0) continue;
        cold.push(sample(first));
        warm.push(sample(second));
        same &&= sameTokens(first.tokens, second.tokens);
      }
      prefix = { cold, warm, coldMedian: medianSample(cold), warmMedian: medianSample(warm), sameTokens: same };
      log(
        `prefix cache: cold TTFT ${prefix.coldMedian.ttftMs.toFixed(0)} ms, warm ${prefix.warmMedian.ttftMs.toFixed(0)} ms ` +
          `(${prefix.warmMedian.restored} of ${prefix.warmMedian.promptTokens} tokens restored)${same ? "" : " (tokens differ)"}`,
      );
      await clearPrefixCache();
    }
    return { spec, env, info, speed, ...(prefix === undefined ? {} : { prefix }) };
  } finally {
    await model.unload();
  }
}

/** Removes a model (checkpoint and converted weights) from this origin's cache. */
export async function removeModel(repo: string): Promise<void> {
  await deleteCachedModel(repo);
}

declare global {
  interface Window {
    webslmBench?: { run: typeof run; removeModel: typeof removeModel };
  }
}

window.webslmBench = { run, removeModel };

// The form: one spec by hand.
const form = document.getElementById("form") as HTMLFormElement | null;
form?.addEventListener("submit", (event) => {
  event.preventDefault();
  const data = new FormData(form);
  const button = form.querySelector("button");
  if (button !== null) button.disabled = true;
  const modes = String(data.get("modes"))
    .split(",")
    .map((m) => m.trim())
    .filter((m) => m !== "")
    .map((m): SpeculativeMode => (/^\d+$/.test(m) ? Number(m) : (m as SpeculativeMode)));
  const prefix = data.get("prefix") === "on";
  const spec: BenchSpec = {
    repo: String(data.get("repo")),
    quant: data.get("quant") === "q4" ? "q4" : "q8",
    device: data.get("device") === "cpu" ? "cpu" : "gpu",
    mtp: modes.some((m) => typeof m === "string" && m.startsWith("mtp")),
    modes: prefix ? [] : modes,
    prompts: ["code", "extract", "free"],
    tokens: Number(data.get("tokens")),
    runs: Number(data.get("runs")),
    ...(prefix ? { prefix: { tokens: 32 } } : {}),
  };
  run(spec)
    .then((result) => log(JSON.stringify(result, null, 2)))
    .catch((error: unknown) => log(`error: ${error instanceof Error ? error.message : String(error)}`))
    .finally(() => {
      if (button !== null) button.disabled = false;
    });
});
