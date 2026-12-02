/**
 * Sampling settings that model cards recommend: the table of the Rust
 * engine (`crates/webslm-core/src/recommended_sampling.json`, used by the
 * `webslm` command-line tool and server), copied here so that the package
 * needs no file of the repository; `test/sampling.test.ts` checks that both
 * stay identical. See `recommendedSampling` for how a checkpoint gets a set.
 */

/**
 * Sampling settings a model card recommends. Fields left out keep the
 * engine's defaults (no top-k, top-p 1, min-p 0, no penalty).
 */
export interface SamplingDefaults {
  readonly temperature: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly minP?: number;
  readonly repetitionPenalty?: number;
  readonly presencePenalty?: number;
}

/** The settings of one model family. */
export interface SamplingSet {
  /** Whether the family reasons when `enable_thinking` is not set (Qwen3, LFM3). */
  readonly thinksByDefault?: boolean;
  /** When the model answers directly. */
  readonly answer: SamplingDefaults;
  /** When it reasons first (`answer` when absent). */
  readonly thinking?: SamplingDefaults;
}

/** The table: sets by name, and which repositories and `model_type`s use them. */
export interface SamplingTable {
  readonly sets: Readonly<Record<string, SamplingSet>>;
  readonly repos: Readonly<Record<string, string>>;
  readonly modelTypes: Readonly<Record<string, string>>;
}

// Each model card: SmolLM2 (its usage example), LFM2.5 and LFM3
// ("generation parameters", LFM3's "general" set), Qwen3 (best practices,
// thinking and non-thinking), Qwen3.5 (the settings its benchmarks used in
// each mode), LFM2.5-VL (its text generation parameters).
export const RECOMMENDED_SAMPLING: SamplingTable = {
  sets: {
    smollm2: {
      answer: { temperature: 0.2, topP: 0.9 },
    },
    lfm2: {
      answer: { temperature: 0.1, topK: 50, repetitionPenalty: 1.05 },
    },
    lfm3: {
      thinksByDefault: true,
      answer: { temperature: 0.1, topK: 50, repetitionPenalty: 1.1 },
    },
    qwen3: {
      thinksByDefault: true,
      answer: { temperature: 0.7, topK: 20, topP: 0.8, minP: 0 },
      thinking: { temperature: 0.6, topK: 20, topP: 0.95, minP: 0 },
    },
    qwen3_5: {
      answer: { temperature: 0.7, topK: 20, topP: 0.8, minP: 0, presencePenalty: 1.5 },
      thinking: { temperature: 0.6, topK: 20, topP: 0.95, minP: 0, presencePenalty: 1.5 },
    },
    lfm2_vl: {
      answer: { temperature: 0.1, minP: 0.15, repetitionPenalty: 1.05 },
    },
  },
  repos: {
    "HuggingFaceTB/SmolLM2-135M-Instruct": "smollm2",
    "HuggingFaceTB/SmolLM2-360M-Instruct": "smollm2",
    "LiquidAI/LFM2.5-350M": "lfm2",
    "Qwen/Qwen3-0.6B": "qwen3",
    "Qwen/Qwen3.5-0.8B": "qwen3_5",
    "LiquidAI/LFM3-1.7B": "lfm3",
    "LiquidAI/LFM2.5-VL-450M": "lfm2_vl",
  },
  modelTypes: {
    lfm2: "lfm2",
    lfm3: "lfm3",
    qwen3: "qwen3",
    qwen3_5: "qwen3_5",
    qwen3_5_text: "qwen3_5",
    lfm2_vl: "lfm2_vl",
  },
};

/** What identifies a checkpoint for {@link samplingSet}. */
export interface CheckpointTraits {
  /** Hub repository id (a `@revision` suffix is ignored). */
  readonly repo?: string | undefined;
  /** `model_type` of its `config.json`. */
  readonly modelType?: string | undefined;
  /** Whether its `generation_config.json` asks for sampling (`do_sample`). */
  readonly doSample?: boolean | undefined;
}

/**
 * The set of a checkpoint, the way the Rust engine picks it: a listed
 * repository (case-insensitive) uses its set whatever its
 * `generation_config.json` says; otherwise a checkpoint whose
 * `generation_config.json` does not ask for sampling uses the set of its
 * `model_type`, when listed; otherwise none.
 */
export function samplingSet(checkpoint: CheckpointTraits): SamplingSet | undefined {
  const table = RECOMMENDED_SAMPLING;
  const repo = checkpoint.repo?.split("@")[0]?.toLowerCase();
  const byRepo =
    repo === undefined
      ? undefined
      : Object.entries(table.repos).find(([id]) => id.toLowerCase() === repo)?.[1];
  const name =
    byRepo ??
    (checkpoint.doSample !== true && checkpoint.modelType !== undefined
      ? table.modelTypes[checkpoint.modelType]
      : undefined);
  return name === undefined ? undefined : table.sets[name];
}

/** The settings of `set` with or without reasoning (`think` unset: the family's default). */
export function settingsFor(set: SamplingSet, think?: boolean): SamplingDefaults {
  const thinking = think ?? set.thinksByDefault === true;
  return (thinking ? set.thinking : undefined) ?? set.answer;
}
