/**
 * Memory a model needs, estimated from its `config.json` and safetensors
 * headers before downloading it: a port of the Rust estimate
 * (`crates/webslm-models/src/memory.rs`). Weights in the load format, the
 * KV cache layer by layer (full attention grows with the context, in f32,
 * int8 or int4, up to the KV eviction budget; sliding-window layers keep a ring
 * of `2 × window - 1` positions, convolution and linear-attention layers a
 * fixed state) and the activations of a 512-token prefill. Both
 * implementations are checked against the same cases
 * (`fixtures/memory/estimates.json`).
 */

import { WebslmError } from "./errors.js";
import type { HeaderTensors } from "./hub.js";
import type { Quant } from "./types.js";

/** Formats an estimate can be made for. */
export type EstimateFormat = Quant | "f16" | "bf16";

/** Layers of one kind and the cache they hold. */
export interface KvLayers {
  readonly layers: number;
  readonly bytes: number;
}

/** Memory a model needs in one weight format, in bytes. */
export interface MemoryEstimate {
  readonly quant: EstimateFormat;
  /** Weights in their stored formats. */
  readonly weights: number;
  /** KV caches and recurrent states of one sequence at `contextLength`. */
  readonly kvCache: number;
  /** What one more position adds to the KV cache (0 once KV eviction caps it below the context). */
  readonly kvPerToken: number;
  /** Activations of a prefill batch. */
  readonly activations: number;
  /** The largest single buffer: the widest activation (KV caches are paged below the device's limit). */
  readonly largestBuffer: number;
  /** Positions the estimate assumes. */
  readonly contextLength: number;
  /**
   * Bytes read per decoded token, on average over a context filled from
   * empty: decoding is bound by memory bandwidth.
   */
  readonly decodeBytes: number;
  /** Weights, caches and activations. */
  readonly total: number;
  /** The KV cache by kind of layer. */
  readonly kvLayers: {
    readonly fullAttention: KvLayers;
    readonly slidingAttention: KvLayers;
    readonly conv: KvLayers;
    readonly linearAttention: KvLayers;
  };
}

/** How full-attention layers store keys and values (`kvCache` load option). */
export type KvCacheType = "f32" | "int8" | "int4";

export interface EstimateOptions {
  /** Weight format (default `"q8"`). */
  readonly quant?: EstimateFormat;
  /** Positions of one sequence (default: min(4096, the model's maximum)). */
  readonly contextLength?: number;
  /**
   * Count the vision encoder and projector of a vision-language checkpoint
   * (default `true`, as the load option `vision`).
   */
  readonly vision?: boolean;
  /** KV cache storage of full-attention layers (default `"f32"`). */
  readonly kvCache?: KvCacheType;
  /** Int8 or int4 KV cache: the most recent positions kept in f32 (default 128). */
  readonly kvResidual?: number;
  /** KV eviction: most positions a full-attention layer holds. */
  readonly kvBudget?: number;
  /**
   * Count the multi-token prediction head of checkpoints that have one
   * (Qwen3.5's `mtp.*` tensors) and its KV cache (default `false`, as the
   * load option `mtp`).
   */
  readonly mtp?: boolean;
}

/** Tokens the MTP head drafts from (`webslm_models::mtp::DRAFT_VOCAB`). */
const MTP_DRAFT_VOCAB = 32768;

/** Positions an int8 or int4 KV cache quantizes together. */
const KV_GROUP = 32;
/** Most recent positions an int8 or int4 KV cache keeps in f32 by default. */
const DEFAULT_KV_RESIDUAL = 128;

/**
 * Bytes of one full-attention cache holding `positions` positions: f32;
 * int8 in the KIVI layout (8-bit codes, a minimum and scale per channel
 * and group of 32 positions for keys, per position and head for values);
 * or int4 (4-bit codes, an f16 minimum and step per channel and group of
 * 32 positions for keys, per position and group of channels for rotated
 * values); each
 * quantized type with an f32 ring of `residual + 32` positions.
 * `KvCacheOptions::bytes` in Rust.
 */
export function kvCacheBytes(
  kvHeads: number,
  headDim: number,
  positions: number,
  type: KvCacheType = "f32",
  residual: number = DEFAULT_KV_RESIDUAL,
): number {
  const f32Position = 2 * kvHeads * headDim * 4;
  if (type === "f32") return positions * f32Position;
  const residualPositions = Math.ceil(residual / KV_GROUP) * KV_GROUP;
  const quantized = Math.floor(Math.max(positions - residualPositions, 0) / KV_GROUP) * KV_GROUP;
  const ring = Math.min(residualPositions + KV_GROUP, positions);
  return Math.ceil(quantizedBytesPerPosition(type, kvHeads, headDim) * quantized) + ring * f32Position;
}

/** Bytes of one quantized position of an int8 or int4 KV cache. */
function quantizedBytesPerPosition(type: KvCacheType, kvHeads: number, headDim: number): number {
  const width = kvHeads * headDim;
  if (type === "int4") {
    // Channels per scale: the largest power of two dividing the head, at most 64.
    let group = 1;
    while (group < 64 && headDim % (group * 2) === 0) group *= 2;
    return width + (width * 4) / KV_GROUP + kvHeads * (headDim / group) * 4;
  }
  return 2 * width + (width * 8) / KV_GROUP + kvHeads * 8;
}

/** Rows of the prefill batch the activation estimate assumes. */
const PREFILL_ROWS = 512;
/** Context length when none is given, capped by the model. */
const DEFAULT_CONTEXT = 4096;

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** First present, non-null value among `keys`. */
function lookup(map: Json, keys: readonly string[]): [string, unknown] | undefined {
  for (const key of keys) {
    const value = map[key];
    if (value !== undefined && value !== null) return [key, value];
  }
  return undefined;
}

function configError(field: string, reason: string): WebslmError {
  return new WebslmError("INVALID_CHECKPOINT", `invalid model config field \`${field}\`: ${reason}`);
}

function optInt(map: Json, keys: readonly string[]): number | undefined {
  const found = lookup(map, keys);
  if (found === undefined) return undefined;
  const [key, value] = found;
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
    throw configError(key, `expected a non-negative integer, got ${JSON.stringify(value)}`);
  }
  return value;
}

function reqInt(map: Json, keys: readonly string[]): number {
  const value = optInt(map, keys);
  if (value === undefined) throw configError(keys[0] ?? "?", "missing");
  return value;
}

function optBool(map: Json, keys: readonly string[]): boolean | undefined {
  const found = lookup(map, keys);
  if (found === undefined) return undefined;
  const [key, value] = found;
  if (typeof value !== "boolean") throw configError(key, `expected a boolean, got ${JSON.stringify(value)}`);
  return value;
}

export type LayerType = "full" | "sliding" | "conv" | "linear";

/** The text decoder hyperparameters the estimate reads (see `TextConfig` in Rust). */
export interface TextConfig {
  readonly hiddenSize: number;
  readonly numKeyValueHeads: number;
  readonly headDim: number;
  readonly intermediateSize: number | undefined;
  readonly vocabSize: number | undefined;
  readonly maxPositionEmbeddings: number | undefined;
  readonly tieWordEmbeddings: boolean | undefined;
  readonly layerTypes: readonly LayerType[];
  readonly convKernel: number | undefined;
  readonly slidingWindow: number | undefined;
  readonly linearKeyHeadDim: number | undefined;
  readonly linearNumKeyHeads: number | undefined;
}

function parseLayerType(name: string): LayerType {
  switch (name) {
    case "sliding_attention":
      return "sliding";
    case "conv":
    case "short_conv":
      return "conv";
    case "linear_attention":
      return "linear";
    default:
      // Full attention, and unknown types (counted like full attention).
      return "full";
  }
}

/** Multimodal configs nest the decoder under `text_config`. */
export function textConfig(config: unknown): TextConfig {
  if (!isObject(config)) throw new WebslmError("INVALID_CHECKPOINT", "config.json is not an object");
  const map: Json = isObject(config.text_config) ? { ...config, ...config.text_config } : config;
  const layers = reqInt(map, ["num_hidden_layers", "n_layer", "num_layers"]);
  const heads = reqInt(map, ["num_attention_heads", "num_heads", "n_head"]);
  const kvHeads = optInt(map, ["num_key_value_heads", "n_kv_heads"]) ?? heads;
  const hidden = reqInt(map, ["hidden_size", "n_embd", "d_model"]);

  let layerTypes: LayerType[];
  const listed = lookup(map, ["layer_types"]);
  if (listed !== undefined) {
    const [, value] = listed;
    if (!Array.isArray(value) || !value.every((v) => typeof v === "string")) {
      throw configError("layer_types", "expected a list of strings");
    }
    if (value.length !== layers) {
      throw configError("layer_types", `${value.length} entries for ${layers} layers`);
    }
    layerTypes = value.map(parseLayerType);
  } else {
    const idxs = lookup(map, ["full_attn_idxs"]);
    if (idxs !== undefined && Array.isArray(idxs[1])) {
      // Early LFM2 configs list their attention layers instead.
      const attention = new Set(idxs[1].filter((i): i is number => typeof i === "number"));
      layerTypes = Array.from({ length: layers }, (_, i) => (attention.has(i) ? "full" : "conv"));
    } else {
      layerTypes = Array.from({ length: layers }, () => "full");
    }
  }
  const slidingWindow =
    optBool(map, ["use_sliding_window"]) === false ? undefined : optInt(map, ["sliding_window"]);
  const headDim = optInt(map, ["head_dim"]) ?? Math.floor(hidden / Math.max(heads, 1));
  return {
    hiddenSize: hidden,
    numKeyValueHeads: kvHeads,
    headDim,
    intermediateSize: optInt(map, ["intermediate_size", "block_ff_dim"]),
    vocabSize: optInt(map, ["vocab_size"]),
    maxPositionEmbeddings: optInt(map, ["max_position_embeddings"]),
    tieWordEmbeddings: optBool(map, ["tie_word_embeddings", "tie_embedding"]),
    layerTypes,
    convKernel: optInt(map, ["conv_L_cache", "conv_l_cache", "conv_kernel_size"]),
    slidingWindow,
    linearKeyHeadDim: optInt(map, ["linear_key_head_dim"]),
    linearNumKeyHeads: optInt(map, ["linear_num_key_heads"]),
  };
}

/** Values per block and bytes per block of a weight format. */
function blockOf(format: EstimateFormat): [number, number] {
  switch (format) {
    case "f32":
      return [1, 4];
    case "f16":
    case "bf16":
      return [1, 2];
    case "q8":
      // Q8_0: 34 bytes per 32 values.
      return [32, 34];
    case "q4":
      // Q4_0_16 (what "q4" loads): 10 bytes per 16 values.
      return [16, 10];
  }
}

/** Bytes of a `[rows, cols]` matrix stored in `format` (block formats need whole blocks per row, else f32). */
export function matrixBytes(rows: number, cols: number, format: EstimateFormat): number {
  const values = rows * cols;
  const [block, bytes] = blockOf(format);
  if (cols % block !== 0) return values * 4;
  return Math.floor(values / block) * bytes;
}

/** Tensors of the vision side of a vision-language checkpoint (encoder, projector, connector). */
function isVision(name: string): boolean {
  return ["vision", "visual", "multi_modal_projector", "connector."].some((part) => name.includes(part));
}

/** Whether the engine loads a vision side for `config` (`webslm_models::vision::has_vision`). */
function hasVision(config: unknown): boolean {
  if (typeof config !== "object" || config === null) return false;
  const c = config as Json;
  switch (c.model_type) {
    case "idefics3":
    case "smolvlm":
    case "lfm2_vl":
      return true;
    case "qwen3_5":
      return c.vision_config !== undefined && c.vision_config !== null;
    default:
      return false;
  }
}

/**
 * Bytes of a vision tensor as the engine stores it: matrices (convolution
 * filters flattened to `[out, in]`) in `format`, position tables, norms and
 * biases in f32.
 */
function visionTensorBytes(name: string, shape: readonly number[], format: EstimateFormat): number {
  const elements = shape.reduce((n, d) => n * d, 1);
  const [rows] = shape;
  if (shape.length >= 2 && rows !== undefined && rows > 1 && !name.includes("norm") && !name.includes("pos")) {
    const cols = elements / rows;
    if (cols >= 16) return matrixBytes(rows, cols, format);
  }
  return elements * 4;
}

const QUANT_NAMES: readonly EstimateFormat[] = ["q8", "q4", "f32", "f16", "bf16"];

/**
 * Estimates the memory of loading a checkpoint, from its `config.json`
 * and the tensor shapes of its safetensors headers (no weights are read).
 * Gives the numbers of the Rust engine's own estimate.
 *
 * @throws WebslmError `INVALID_CHECKPOINT` when the config is malformed.
 */
export function estimateModelMemory(
  config: unknown,
  tensors: HeaderTensors | Iterable<readonly [string, readonly number[]]>,
  options: EstimateOptions = {},
): MemoryEstimate {
  const quant = options.quant ?? "q8";
  if (!QUANT_NAMES.includes(quant)) {
    throw new WebslmError("INVALID_ARGUMENT", `quant must be one of ${QUANT_NAMES.join(", ")}`);
  }
  const text = textConfig(config);
  const embedding: EstimateFormat = quant === "q4" ? "q8" : quant;
  const vision = options.vision !== false && hasVision(config);
  const tied = text.tieWordEmbeddings === true;
  const entries: Iterable<readonly [string, readonly number[]]> =
    Symbol.iterator in tensors
      ? (tensors as Iterable<readonly [string, readonly number[]]>)
      : Object.entries(tensors as HeaderTensors).map(([n, t]) => [n, t.shape] as const);

  let weights = 0;
  let visionWeights = 0;
  let inputEmbedding = 0;
  let widestMatrix = 0;
  let mtp = false;
  for (const [name, shape] of entries) {
    if (isVision(name)) {
      if (vision) visionWeights += visionTensorBytes(name, shape, embedding);
      continue;
    }
    // The multi-token prediction head loads only when asked.
    if (name.includes("mtp.")) {
      if (options.mtp !== true) continue;
      if (name.endsWith("mtp.fc.weight")) mtp = true;
    }
    if (tied && name.startsWith("lm_head")) continue;
    const elements = shape.reduce((n, d) => n * d, 1);
    const [rows, cols] = shape;
    if (shape.length === 2 && rows !== undefined && cols !== undefined) {
      if (name.includes("embed_tokens") || name.startsWith("lm_head")) {
        const bytes = matrixBytes(rows, cols, embedding);
        if (!tied && name.includes("embed_tokens")) inputEmbedding += bytes;
        weights += bytes;
        continue;
      }
      if (rows > 1 && cols >= 16 && !name.includes("norm")) {
        widestMatrix = Math.max(widestMatrix, rows);
        weights += matrixBytes(rows, cols, quant);
        continue;
      }
    }
    weights += elements * 4;
  }

  const context =
    options.contextLength ?? Math.min(text.maxPositionEmbeddings ?? DEFAULT_CONTEXT, DEFAULT_CONTEXT);
  const kvWidth = text.numKeyValueHeads * text.headDim;
  const hidden = text.hiddenSize;
  const f32PerToken = 2 * kvWidth * 4;
  const kvType = options.kvCache ?? "f32";
  if (kvType !== "f32" && kvType !== "int8" && kvType !== "int4") {
    throw new WebslmError("INVALID_ARGUMENT", "kvCache must be f32, int8 or int4");
  }
  const held = options.kvBudget === undefined ? context : Math.min(context, options.kvBudget);
  const fullBytes = kvCacheBytes(
    text.numKeyValueHeads,
    text.headDim,
    held,
    kvType,
    options.kvResidual ?? DEFAULT_KV_RESIDUAL,
  );
  const fullPerToken =
    held < context
      ? 0
      : kvType === "f32"
        ? f32PerToken
        : Math.ceil(quantizedBytesPerPosition(kvType, text.numKeyValueHeads, text.headDim));
  const kv = {
    fullAttention: { layers: 0, bytes: 0 },
    slidingAttention: { layers: 0, bytes: 0 },
    conv: { layers: 0, bytes: 0 },
    linearAttention: { layers: 0, bytes: 0 },
  };
  let kvPerToken = 0;
  for (const layer of text.layerTypes) {
    switch (layer) {
      case "sliding": {
        const window = text.slidingWindow ?? context;
        kv.slidingAttention.layers += 1;
        kv.slidingAttention.bytes += f32PerToken * Math.min(Math.max(2 * window - 1, 0), context);
        break;
      }
      case "conv":
        kv.conv.layers += 1;
        kv.conv.bytes += hidden * 3 * 4 * (text.convKernel ?? 3);
        break;
      case "linear": {
        const heads = text.linearNumKeyHeads ?? 16;
        const dim = text.linearKeyHeadDim ?? 128;
        kv.linearAttention.layers += 1;
        kv.linearAttention.bytes += 2 * heads * dim * dim * 4 + 4 * hidden * 4 * 4;
        break;
      }
      case "full":
        kvPerToken += fullPerToken;
        kv.fullAttention.layers += 1;
        kv.fullAttention.bytes += fullBytes;
        break;
    }
  }
  // The MTP head drafts over a copy of the leading rows of the output
  // projection, and has a cache: one f32 full-attention layer.
  if (mtp && (text.vocabSize ?? 0) > MTP_DRAFT_VOCAB) {
    weights += matrixBytes(MTP_DRAFT_VOCAB, text.hiddenSize, embedding);
  }
  const mtpPerToken = mtp ? f32PerToken : 0;
  const mtpKv = mtpPerToken * context;
  kvPerToken += mtpPerToken;
  const kvCache =
    kv.fullAttention.bytes +
    kv.slidingAttention.bytes +
    kv.conv.bytes +
    kv.linearAttention.bytes +
    mtpKv;
  const intermediate = text.intermediateSize ?? 4 * hidden;
  const vocab = text.vocabSize ?? 0;
  const rows = Math.min(PREFILL_ROWS, Math.max(context, 1));
  const activations = rows * (6 * hidden + 3 * intermediate) * 4 + vocab * 4;
  const largestBuffer = Math.max(rows * 2 * intermediate * 4, rows * Math.max(widestMatrix, hidden) * 4);
  // The full-attention caches at half the context, on average; the vision
  // encoder is not read to decode a token.
  const decodeBytes =
    weights - inputEmbedding + kvCache - Math.floor(kv.fullAttention.bytes / 2) - Math.floor(mtpKv / 2);
  const allWeights = weights + visionWeights;
  return {
    quant,
    weights: allWeights,
    kvCache,
    kvPerToken,
    activations,
    largestBuffer,
    contextLength: context,
    decodeBytes,
    total: allWeights + kvCache + activations,
    kvLayers: kv,
  };
}
