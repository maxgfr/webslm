/**
 * On-device training ({@link Model.train}): options, data and results, and
 * their translation into the `train` request the engine runs.
 */

import { WebslmError } from "./errors.js";

/** Which weights are trained; the rest of the model stays frozen. */
export interface TrainParams {
  /** `"lora"` (default): LoRA factors of each chosen matrix; `"full"`: a dense delta of the whole matrix. */
  readonly method?: "lora" | "full";
  /** LoRA rank (default 8). */
  readonly rank?: number;
  /** LoRA alpha (default twice the rank): the update is scaled by `alpha / rank`. */
  readonly alpha?: number;
  /**
   * Projections to train (default `["all"]`): `"q_proj"`, `"k_proj"`,
   * `"v_proj"`, `"o_proj"`, `"gate_proj"`, `"up_proj"`, `"down_proj"`, or
   * the groups `"attention"`, `"mlp"`, `"all"`.
   */
  readonly targets?: readonly string[];
  /** Layer indices to train (default: every layer). */
  readonly layers?: readonly number[];
}

/** The loss of a group of examples: `ce · CE + kl · KL(teacher ‖ model)`. */
export interface TrainLoss {
  /** Weight of the next-token cross-entropy (default 1). */
  readonly ce?: number;
  /** Weight of the KL divergence from the examples' teachers (default 0). */
  readonly kl?: number;
  /**
   * `"token"` (default): mean over the predictions drawn, weighted by
   * their weights; `"sequence"`: sum over each sequence, mean over the
   * sequences.
   */
  readonly reduction?: "token" | "sequence";
}

/** AdamW and its learning-rate schedule. */
export interface TrainOptimizer {
  /** Peak learning rate (default 5e-4). */
  readonly lr?: number;
  readonly beta1?: number;
  readonly beta2?: number;
  readonly eps?: number;
  /** Decoupled weight decay (default 0). */
  readonly weightDecay?: number;
  /** Linear warmup steps (default 0). */
  readonly warmupSteps?: number;
  /** Decay after warmup (default `"cosine"`, to 0 at the last step). */
  readonly schedule?: "cosine" | "linear" | "constant";
  /**
   * After each step, scales back every trained matrix whose
   * `‖W + Δ‖ / ‖W‖` exceeds `1 + maxNormRatio`.
   */
  readonly maxNormRatio?: number;
}

/**
 * The distribution an example's KL term pulls the model towards:
 * `"base"` (the model without what is being trained), the `k` most
 * probable tokens of each prediction (the remaining mass forms one tail
 * bucket), or full logits.
 */
export type TrainTeacher =
  | "base"
  | {
      readonly k: number;
      /** `(length - 1) · k` token ids, prediction by prediction. */
      readonly ids: Uint32Array | readonly number[];
      /** Their probabilities. */
      readonly probs: Float32Array | readonly number[];
    }
  | {
      /** `(length - 1) · vocabSize` logits, prediction by prediction. */
      readonly logits: Float32Array | readonly number[];
    };

/** One training sequence: position `t` predicts token `t + 1`. */
export interface TrainExample {
  /** Token ids (at least two). */
  readonly ids?: Uint32Array | readonly number[];
  /** Text, tokenized with the model's tokenizer (special tokens added) when `ids` is absent. */
  readonly text?: string;
  /** Weight of each prediction (`length - 1` values; 0 leaves one out of the loss). */
  readonly weights?: Float32Array | readonly number[];
  /** Teacher of the KL term (none by default). */
  readonly teacher?: TrainTeacher;
}

/** A group of examples with its own batch size and loss; a step draws from every group. */
export interface TrainGroup {
  readonly examples: readonly TrainExample[];
  /** Sequences drawn per step (default 8). */
  readonly batchSize?: number;
  /** Weight of the group's loss in the step's total (default 1). */
  readonly weight?: number;
  readonly loss?: TrainLoss;
  /**
   * `"random"` (default): with replacement, seeded; `"sequential"`: in
   * order, wrapping around; or one sampling weight per example.
   */
  readonly sampling?: "random" | "sequential" | readonly number[];
}

/** Options of {@link Model.train}. */
export interface TrainOptions {
  /** Optimizer steps. */
  readonly steps: number;
  readonly params?: TrainParams;
  readonly optimizer?: TrainOptimizer;
  /** The examples, as one group (with `batchSize` and `loss`); or give `groups`. */
  readonly dataset?: readonly TrainExample[];
  /** Sequences per step drawn from `dataset` (default 8). */
  readonly batchSize?: number;
  /** Loss of `dataset` (default: cross-entropy). */
  readonly loss?: TrainLoss;
  /** Several groups of examples, each with its batch size and loss. */
  readonly groups?: readonly TrainGroup[];
  /**
   * Rows (tokens) per micro-batch: a step accumulates the gradients of its
   * micro-batches (default about 4096).
   */
  readonly microBatch?: number;
  /** Recompute activations in the backward pass instead of keeping them (default `true`). */
  readonly checkpointing?: boolean;
  /** Seed of the LoRA initialization and of the sampling (default 0). */
  readonly seed?: number;
  /**
   * Where training runs: `"auto"` (default: the GPU whenever there is
   * one), `"webgpu"` / `"gpu"`, or `"cpu"`.
   */
  readonly device?: "auto" | "webgpu" | "gpu" | "cpu";
  /**
   * Files of the result: `"peft"` (default: `adapter_config.json` and
   * `adapter_model.safetensors`, which {@link Model.applyAdapter} and PEFT
   * load) or `"dense"` (`delta.safetensors`, one full delta per matrix).
   */
  readonly format?: "peft" | "dense";
  /** `base_model_name_or_path` of the adapter (default: the model's repository). */
  readonly baseModel?: string;
  /** Called after each step. */
  readonly onStep?: (step: TrainStep) => void;
  /** Stops training before the next step: the promise rejects with an `ABORTED` error. */
  readonly signal?: AbortSignal;
}

/** What a step reports. */
export interface TrainStep {
  /** Index of the step, from 0. */
  readonly step: number;
  /** Learning rate of the step. */
  readonly lr: number;
  /** Total loss (weighted over the groups). */
  readonly loss: number;
  /** Loss of each group. */
  readonly groupLosses: readonly number[];
  /** Predictions in the step. */
  readonly tokens: number;
  /** Matrices that `maxNormRatio` scaled back. */
  readonly clamped: number;
  readonly timeMs: number;
}

/** What {@link Model.train} resolves to. */
export interface TrainResult {
  /**
   * The trained delta as files: `{ files }` loads them back with
   * {@link Model.applyAdapter} (`scale` multiplies the delta).
   */
  readonly files: Readonly<Record<string, Uint8Array>>;
  readonly steps: readonly TrainStep[];
  readonly method: "lora" | "full";
  /** Trained values. */
  readonly trainableParameters: number;
  /** Trained matrices, e.g. `"model.layers.4.mlp.gate_proj"`. */
  readonly modules: readonly string[];
  /** Where training ran: `"webgpu"`, `"gpu"` (native) or `"cpu"`. */
  readonly device: string;
  readonly deviceNote?: string;
}

/** An example as the engine takes it. */
export interface WireTrainExample {
  readonly ids: Uint32Array;
  readonly weights?: Float32Array;
  readonly teacher: "none" | "base" | "topk" | "logits";
  readonly k: number;
  readonly teacherIds?: Uint32Array;
  readonly teacherValues?: Float32Array;
}

/** A group as the engine takes it: options as JSON for `TrainGroupJs`. */
export interface WireTrainGroup {
  readonly options: string;
  readonly examples: readonly WireTrainExample[];
}

/** Value of a `train` result. */
export interface WireTrainResult {
  readonly files: Record<string, Uint8Array>;
  readonly steps: readonly TrainStep[];
  readonly info: {
    readonly method: "lora" | "full";
    readonly trainableParameters: number;
    readonly modules: readonly string[];
    readonly device: string;
    readonly deviceNote?: string;
  };
}

const invalid = (message: string) => new WebslmError("INVALID_ARGUMENT", message);

const u32 = (values: Uint32Array | readonly number[]) =>
  values instanceof Uint32Array ? values : Uint32Array.from(values);
const f32 = (values: Float32Array | readonly number[]) =>
  values instanceof Float32Array ? values : Float32Array.from(values);

/** The options JSON of `Trainer.load` (`TrainOptionsJs`). */
export function wireTrainOptions(options: TrainOptions): string {
  if (!Number.isInteger(options.steps) || options.steps < 1) {
    throw invalid("train: `steps` must be a positive integer");
  }
  const { params = {}, optimizer = {} } = options;
  const device = options.device === "gpu" ? "webgpu" : options.device;
  return JSON.stringify({
    steps: options.steps,
    method: params.method,
    rank: params.rank,
    alpha: params.alpha,
    targets: params.targets,
    layers: params.layers,
    lr: optimizer.lr,
    beta1: optimizer.beta1,
    beta2: optimizer.beta2,
    eps: optimizer.eps,
    weightDecay: optimizer.weightDecay,
    warmupSteps: optimizer.warmupSteps,
    schedule: optimizer.schedule,
    maxNormRatio: optimizer.maxNormRatio,
    microBatch: options.microBatch,
    checkpointing: options.checkpointing,
    seed: options.seed,
    device,
  });
}

/**
 * The groups of `options` as the engine takes them, texts tokenized with
 * `tokenize`.
 */
export async function wireTrainGroups(
  options: TrainOptions,
  tokenize: (text: string) => Promise<Uint32Array>,
): Promise<WireTrainGroup[]> {
  const groups: TrainGroup[] = [];
  if (options.dataset !== undefined) {
    groups.push({
      examples: options.dataset,
      ...(options.batchSize === undefined ? {} : { batchSize: options.batchSize }),
      ...(options.loss === undefined ? {} : { loss: options.loss }),
    });
  }
  groups.push(...(options.groups ?? []));
  if (groups.length === 0 || groups.every((g) => g.examples.length === 0)) {
    throw invalid("train: give examples in `dataset` or `groups`");
  }
  const wire: WireTrainGroup[] = [];
  for (const group of groups) {
    const sampling = group.sampling;
    const groupOptions = JSON.stringify({
      batchSize: group.batchSize,
      weight: group.weight,
      ce: group.loss?.ce,
      kl: group.loss?.kl,
      reduction: group.loss?.reduction,
      ...(Array.isArray(sampling) ? { sampleWeights: sampling } : { sampling }),
    });
    const examples: WireTrainExample[] = [];
    for (const example of group.examples) {
      let ids: Uint32Array;
      if (example.ids !== undefined) ids = u32(example.ids);
      else if (example.text !== undefined) ids = await tokenize(example.text);
      else throw invalid("train: every example needs `ids` or `text`");
      const teacher = example.teacher;
      const weights = example.weights === undefined ? {} : { weights: f32(example.weights) };
      if (teacher === undefined) {
        examples.push({ ids, ...weights, teacher: "none", k: 0 });
      } else if (teacher === "base") {
        examples.push({ ids, ...weights, teacher: "base", k: 0 });
      } else if ("logits" in teacher) {
        examples.push({ ids, ...weights, teacher: "logits", k: 0, teacherValues: f32(teacher.logits) });
      } else {
        examples.push({
          ids,
          ...weights,
          teacher: "topk",
          k: teacher.k,
          teacherIds: u32(teacher.ids),
          teacherValues: f32(teacher.probs),
        });
      }
    }
    wire.push({ options: groupOptions, examples });
  }
  return wire;
}
