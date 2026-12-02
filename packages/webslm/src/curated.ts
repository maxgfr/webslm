/** A short list of checkpoints known to run well, for model pickers. */

import {
  RECOMMENDED_SAMPLING,
  samplingSet,
  settingsFor,
  type CheckpointTraits,
  type SamplingDefaults,
  type SamplingSet,
} from "./recommended-sampling.js";

export type { CheckpointTraits, SamplingDefaults, SamplingSet } from "./recommended-sampling.js";
export { RECOMMENDED_SAMPLING } from "./recommended-sampling.js";

/** A checkpoint of {@link CURATED_MODELS}. */
export interface CuratedModel {
  /** Hugging Face repository id, to pass to `load`, `loadModel` or `webslm()`. */
  readonly repo: string;
  /** Display name. */
  readonly name: string;
  /** Parameter count, formatted (`"360M"`). */
  readonly params: string;
  /** Download size of the weights, in bytes (approximate). */
  readonly sizeBytes: number;
  /** One line on what it is good for. */
  readonly note: string;
  /** Whether it can reason before answering (`think`, the AI SDK's `reasoning`). */
  readonly thinking?: boolean;
  /** Whether it reasons when `think` (the template's `enable_thinking`) is not set. */
  readonly thinksByDefault?: boolean;
  /**
   * The sampling its model card recommends, applied by default to every
   * generation of this repository (see {@link recommendedSampling}):
   * `answer` when it answers directly, `thinking` when it reasons first.
   */
  readonly sampling: SamplingSet;
}

const SETS = RECOMMENDED_SAMPLING.sets;
const SMOLLM2 = SETS["smollm2"]!;
const LFM2 = SETS["lfm2"]!;
const LFM3 = SETS["lfm3"]!;
const QWEN3 = SETS["qwen3"]!;
const QWEN3_5 = SETS["qwen3_5"]!;
const LFM2_VL = SETS["lfm2_vl"]!;

/**
 * Checkpoints validated against `transformers`, smallest first: the first
 * ones are quick on a laptop CPU, the largest (LFM3 1.7B) wants WebGPU. Any supported repository works too: see
 * `searchModels` and `checkModel` for the others. Larger models answer
 * better: the 135M and 360M SmolLM2 checkpoints lose track of a
 * conversation after a turn or two, while LFM2.5 350M and the Qwen
 * checkpoints recall what was said earlier.
 */
export const CURATED_MODELS: readonly CuratedModel[] = [
  {
    repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
    name: "SmolLM2 135M",
    params: "135M",
    sizeBytes: 269_060_552,
    note: "Fastest, but loses track of a conversation quickly.",
    sampling: SMOLLM2,
  },
  {
    repo: "HuggingFaceTB/SmolLM2-360M-Instruct",
    name: "SmolLM2 360M",
    params: "360M",
    sizeBytes: 723_674_912,
    note: "Quick, short answers.",
    sampling: SMOLLM2,
  },
  {
    repo: "LiquidAI/LFM2.5-350M",
    name: "LFM2.5 350M",
    params: "350M",
    sizeBytes: 708_984_464,
    note: "Best small model here; follows a conversation well.",
    sampling: LFM2,
  },
  {
    repo: "LiquidAI/LFM2.5-VL-450M",
    name: "LFM2.5-VL 450M",
    params: "450M",
    sizeBytes: 897_484_568,
    note: "Sees images: attach a picture and ask about it.",
    sampling: LFM2_VL,
  },
  {
    repo: "Qwen/Qwen3-0.6B",
    name: "Qwen3 0.6B",
    params: "0.6B",
    sizeBytes: 1_503_300_328,
    note: "Can think step by step.",
    thinking: true,
    thinksByDefault: true,
    sampling: QWEN3,
  },
  {
    repo: "Qwen/Qwen3.5-0.8B",
    name: "Qwen3.5 0.8B",
    params: "0.8B",
    sizeBytes: 1_746_942_600,
    note: "Strong answers for its size, best on WebGPU. Thinks when asked.",
    thinking: true,
    sampling: QWEN3_5,
  },
  {
    repo: "LiquidAI/LFM3-1.7B",
    name: "LFM3 1.7B",
    params: "1.7B",
    sizeBytes: 3_457_635_448,
    note: "Strongest here, best on WebGPU. Thinks by default.",
    thinking: true,
    thinksByDefault: true,
    sampling: LFM3,
  },
];

/** The entry of {@link CURATED_MODELS} for a repository id (case-insensitive), if any. */
export function curatedModel(repo: string | undefined): CuratedModel | undefined {
  if (repo === undefined) return undefined;
  const id = repo.toLowerCase();
  return CURATED_MODELS.find((m) => m.repo.toLowerCase() === id);
}

/**
 * The sampling a model card recommends for a checkpoint, with or without
 * reasoning (`think` unset: the model's default), or `undefined` when there
 * is none (its `generation_config.json` then applies). `checkpoint` is a
 * repository id, or what identifies a checkpoint: the curated repositories
 * use their card's settings whatever their `generation_config.json` says;
 * other checkpoints of the same families (`model_type` `qwen3`, `qwen3_5`,
 * `lfm2`, `lfm3`) use their family's when their `generation_config.json`
 * does not ask for sampling. The table is the Rust engine's, so the
 * command-line tool and the server pick the same settings. Generations
 * start from it: options a call sets override the matching fields, and
 * `temperature: 0` (greedy decoding) turns it off.
 */
export function recommendedSampling(
  checkpoint: string | CheckpointTraits | undefined,
  think?: boolean,
): SamplingDefaults | undefined {
  const traits = typeof checkpoint === "string" || checkpoint === undefined ? { repo: checkpoint } : checkpoint;
  const set = samplingSet(traits);
  return set === undefined ? undefined : settingsFor(set, think);
}
