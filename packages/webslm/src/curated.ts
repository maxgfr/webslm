/** A short list of checkpoints known to run well, for model pickers. */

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
}

/**
 * Checkpoints validated against `transformers` and quick enough on a laptop
 * CPU, smallest first. Any supported repository works too: see
 * `searchModels` and `checkModel` for the others.
 */
export const CURATED_MODELS: readonly CuratedModel[] = [
  {
    repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
    name: "SmolLM2 135M",
    params: "135M",
    sizeBytes: 269_060_552,
    note: "Fastest. Good for trying things out.",
  },
  {
    repo: "HuggingFaceTB/SmolLM2-360M-Instruct",
    name: "SmolLM2 360M",
    params: "360M",
    sizeBytes: 723_674_912,
    note: "Better answers, still quick.",
  },
  {
    repo: "LiquidAI/LFM2.5-350M",
    name: "LFM2.5 350M",
    params: "350M",
    sizeBytes: 708_984_464,
    note: "Convolution and attention hybrid.",
  },
  {
    repo: "Qwen/Qwen3-0.6B",
    name: "Qwen3 0.6B",
    params: "0.6B",
    sizeBytes: 1_503_300_328,
    note: "Strongest of the four. Can think step by step.",
    thinking: true,
  },
];
