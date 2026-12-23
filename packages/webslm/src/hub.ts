/**
 * Hugging Face Hub client: revision lookup, file URLs, model search and
 * compatibility checks. Everything here is plain `fetch`; no weights are
 * downloaded by the search and check helpers.
 */

import { WebslmError, abortError, isAborted, toWebslmError } from "./errors.js";
import { estimateModelMemory, type MemoryEstimate } from "./memory.js";
import type { Quant } from "./types.js";

/** Default Hub endpoint. */
export const DEFAULT_HUB_URL = "https://huggingface.co";

/**
 * `model_type` values (from `config.json`) of the architectures this release
 * runs. Kept in sync with the engine's `supportedModelTypes()` by a test.
 */
export const SUPPORTED_MODEL_TYPES: readonly string[] = [
  "llama",
  "mistral",
  "qwen2",
  "qwen3",
  "lfm2",
  "lfm3",
  "qwen3_5",
  "qwen3_5_text",
  "idefics3",
  "smolvlm",
  "lfm2_vl",
];

/**
 * `model_type` values of the encoders the engine embeds with (BERT and
 * MiniLM, ModernBERT and its descendants, model2vec static embeddings).
 */
export const ENCODER_MODEL_TYPES: readonly string[] = ["bert", "modernbert", "model2vec"];

/** `model_type` values of the speech recognition models the engine transcribes with (Whisper). */
export const SPEECH_MODEL_TYPES: readonly string[] = ["whisper"];

/** Files read besides the weights, when the repository has them. */
export const CHECKPOINT_SIDE_FILES: readonly string[] = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "chat_template.jinja",
  "chat_template.json",
  // Vision-language models: the image and video processors' settings.
  "preprocessor_config.json",
  "processor_config.json",
  "video_preprocessor_config.json",
  // Encoders: the sentence-transformers pipeline (pooling, normalization,
  // sequence length).
  "modules.json",
  "sentence_bert_config.json",
  "config_sentence_transformers.json",
  "1_Pooling/config.json",
];

const DECISION_FILES = [
  "encoder/config.json", "rl_agent_config.json", "julia_config.json",
  "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json",
];
export function isDecisionListing(names: readonly string[]): boolean {
  return names.includes("encoder/config.json") && (names.includes("rl_agent_config.json") || names.includes("julia_config.json"))
    && names.includes("tokenizer/tokenizer.json") && names.includes("tokenizer/tokenizer_config.json");
}

export const SAFETENSORS_INDEX = "model.safetensors.index.json";
export const SAFETENSORS_SINGLE = "model.safetensors";

/**
 * GGUF architectures the engine runs (`general.architecture`), with the
 * `model_type` each runs as.
 */
export const GGUF_ARCHITECTURES: Readonly<Record<string, string>> = {
  llama: "llama",
  qwen2: "qwen2",
  qwen3: "qwen3",
  lfm2: "lfm2",
  "modern-bert": "modernbert",
};

/** Whether `name` is a GGUF file. */
export function isGgufFile(name: string): boolean {
  return name.toLowerCase().endsWith(".gguf");
}

/**
 * The GGUF file a repository runs when none is named: Q8_0, else Q4_K_M,
 * Q4_0, Q4_K_S, F16, BF16, else the first by name (split files and
 * multimodal projectors left out). The engine's `pick_gguf`.
 */
export function pickGgufFile(names: readonly string[]): string | undefined {
  const candidates = names
    .filter((n) => {
      const lower = n.toLowerCase();
      return isGgufFile(n) && !n.includes("/") && !lower.includes("mmproj") && !lower.includes("-of-0");
    })
    .sort();
  for (const preferred of ["q8_0", "q4_k_m", "q4_0", "q4_k_s", "f16", "bf16"]) {
    const found = candidates.find((n) => n.toLowerCase().includes(preferred));
    if (found !== undefined) return found;
  }
  return candidates[0];
}

/** Configuration of a PEFT LoRA adapter. */
export const ADAPTER_CONFIG = "adapter_config.json";
/** Weights of a PEFT LoRA adapter. */
export const ADAPTER_WEIGHTS = "adapter_model.safetensors";

/**
 * Whether a repository file list is a PEFT LoRA adapter rather than a model:
 * `adapter_config.json` and `adapter_model.safetensors`, no `config.json`.
 */
export function isAdapterListing(names: readonly string[]): boolean {
  const present = new Set(names);
  return present.has(ADAPTER_CONFIG) && present.has(ADAPTER_WEIGHTS) && !present.has("config.json");
}

/** The pipeline description at the root of a `diffusers` repository. */
export const MODEL_INDEX = "model_index.json";

/** Folders of a pipeline's denoising network: a UNet or a transformer (Sana). */
const PIPELINE_DENOISERS = ["unet", "transformer"] as const;

/** Small files of a text-to-image pipeline (`diffusion::PIPELINE_METADATA_FILES` in Rust). */
const PIPELINE_METADATA_FILES: readonly string[] = [
  MODEL_INDEX,
  "scheduler/scheduler_config.json",
  "tokenizer/vocab.json",
  "tokenizer/merges.txt",
  "tokenizer/tokenizer.json",
  "tokenizer/tokenizer_config.json",
  "tokenizer/special_tokens_map.json",
  "text_encoder/config.json",
  "text_encoder/model.safetensors.index.json",
  "unet/config.json",
  "transformer/config.json",
  "vae/config.json",
];

/**
 * Weight files of a pipeline component (`""` for a standalone component at
 * the root, such as an autoencoder), the half-precision variant first.
 */
function componentWeightCandidates(component: string): string[] {
  const stem = component === "text_encoder" ? "model" : "diffusion_pytorch_model";
  const prefix = component === "" ? "" : `${component}/`;
  return [`${prefix}${stem}.fp16.safetensors`, `${prefix}${stem}.safetensors`];
}

/**
 * The weight files of a pipeline component among `present`
 * (`diffusion::component_weight_files` in Rust): its single file, half
 * precision first, else every shard next to its index
 * (`text_encoder/model.safetensors.index.json` and
 * `text_encoder/model-00001-of-00002.safetensors`...).
 */
function componentWeightFiles(component: string, present: ReadonlySet<string>): string[] | undefined {
  const single = componentWeightCandidates(component).find((f) => present.has(f));
  if (single !== undefined) return [single];
  const stem = component === "text_encoder" ? "model" : "diffusion_pytorch_model";
  if (!present.has(`${component}/${stem}.safetensors.index.json`)) return undefined;
  const shard = new RegExp(`^${component}/${stem}-\\d+-of-\\d+\\.safetensors$`);
  const shards = [...present].filter((f) => shard.test(f)).sort();
  return shards.length > 0 ? shards : undefined;
}

/** Whether a repository file list is a `diffusers` text-to-image pipeline. */
export function isImagePipelineListing(names: readonly string[]): boolean {
  return names.includes(MODEL_INDEX);
}

/**
 * The files of a `diffusers` pipeline or standalone component to download
 * (`diffusion::needed_files` in Rust): a pipeline needs its metadata and
 * the weights of its text encoder, its denoiser (`unet/` or `transformer/`)
 * and its autoencoder, preferring half precision; a standalone
 * autoencoder (`madebyollin/taesd`: a `config.json`, no tokenizer, and
 * `diffusion_pytorch_model.safetensors`) its config and weights. `undefined`
 * for other repositories; `weights` is empty when a component has none.
 */
export function selectDiffusionFiles(names: readonly string[]): { side: string[]; weights: string[] } | undefined {
  const present = new Set(names);
  const pick = (component: string) => componentWeightCandidates(component).find((f) => present.has(f));
  if (present.has(MODEL_INDEX)) {
    const side = PIPELINE_METADATA_FILES.filter((f) => present.has(f));
    const text = componentWeightFiles("text_encoder", present);
    const denoiser = PIPELINE_DENOISERS.map((d) => componentWeightFiles(d, present)).find((w) => w !== undefined);
    const vae = componentWeightFiles("vae", present);
    if (text === undefined || denoiser === undefined || vae === undefined) return { side, weights: [] };
    return { side, weights: [...text, ...denoiser, ...vae] };
  }
  if (present.has("config.json") && !present.has("tokenizer.json")) {
    const weights = pick("");
    if (weights !== undefined) return { side: ["config.json"], weights: [weights] };
  }
  return undefined;
}

/** Options shared by the Hub helpers. */
export interface HubOptions {
  /** Hub endpoint (mirrors, self-hosting). Defaults to `https://huggingface.co`. */
  readonly hubUrl?: string;
  /** Access token for gated or private repositories. Only sent to `hubUrl`. */
  readonly token?: string;
  readonly signal?: AbortSignal;
  /** `fetch` implementation (defaults to the global one). */
  readonly fetch?: typeof fetch;
}

/** A file of a repository revision. */
export interface HubFile {
  readonly name: string;
  readonly size?: number;
  /** SHA-256 of LFS files (weights), as published by the Hub. */
  readonly lfsSha256?: string;
}

/** A resolved repository revision. */
export interface RevisionInfo {
  readonly repo: string;
  /** Commit sha. */
  readonly sha: string;
  readonly files: readonly HubFile[];
  readonly gated: false | "auto" | "manual";
}

/**
 * The Hub endpoint: `hubUrl`, else `HF_ENDPOINT` from the environment (Node,
 * Bun, Deno; a mirror or a local stand-in, as for the `webslm` command-line
 * tool and `huggingface_hub`), else {@link DEFAULT_HUB_URL}.
 */
export function hubBase(hubUrl?: string): string {
  return (hubUrl ?? endpointFromEnv() ?? DEFAULT_HUB_URL).replace(/\/+$/, "");
}

function endpointFromEnv(): string | undefined {
  const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env;
  const value = env?.HF_ENDPOINT?.trim();
  return value === undefined || value === "" ? undefined : value;
}

function encodePath(path: string): string {
  return path.split("/").map(encodeURIComponent).join("/");
}

/** URL of a file at a revision. */
export function fileUrl(repo: string, revision: string, file: string, hubUrl?: string): string {
  return `${hubBase(hubUrl)}/${repo}/resolve/${encodeURIComponent(revision)}/${encodePath(file)}`;
}

/** Request headers, with the token only for requests to the Hub itself. */
export function hubHeaders(url: string, options: HubOptions, extra?: Record<string, string>) {
  const headers: Record<string, string> = { ...extra };
  if (options.token !== undefined && options.token !== "") {
    const hub = new URL(hubBase(options.hubUrl));
    if (new URL(url).origin === hub.origin) headers.authorization = `Bearer ${options.token}`;
  }
  return headers;
}

/**
 * Whether network access is forbidden: `WEBSLM_OFFLINE` or `HF_HUB_OFFLINE`
 * set to `1`, `true`, `yes` or `on` in the environment (Node, Bun, Deno), as
 * for the `webslm` command-line tool. Models already in the cache still load.
 */
export function offlineMode(): boolean {
  const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env;
  if (env === undefined) return false;
  return ["WEBSLM_OFFLINE", "HF_HUB_OFFLINE"].some((name) =>
    ["1", "true", "yes", "on"].includes((env[name] ?? "").trim().toLowerCase()),
  );
}

/** Fetches `url`, mapping failures to {@link WebslmError}s; refused in {@link offlineMode}. */
export async function hubFetch(
  url: string,
  options: HubOptions,
  init: { headers?: Record<string, string> } = {},
  what = url,
): Promise<Response> {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (isAborted(options.signal)) throw abortError(options.signal);
  if (offlineMode()) {
    throw new WebslmError(
      "NETWORK",
      `offline mode is on (WEBSLM_OFFLINE / HF_HUB_OFFLINE): cannot fetch ${what}; only cached models load`,
    );
  }
  let response: Response;
  try {
    const requestInit: RequestInit = { headers: hubHeaders(url, options, init.headers) };
    if (options.signal !== undefined) requestInit.signal = options.signal;
    response = await fetchImpl(url, requestInit);
  } catch (error) {
    if (isAborted(options.signal)) throw abortError(options.signal);
    throw toWebslmError(error, "NETWORK");
  }
  if (!response.ok) throw await httpError(response, what);
  return response;
}

async function httpError(response: Response, what: string): Promise<WebslmError> {
  let detail = "";
  try {
    const body = (await response.json()) as { error?: unknown };
    if (typeof body.error === "string") detail = `: ${body.error}`;
  } catch {
    // Not JSON.
  }
  const { status } = response;
  if (status === 401 || status === 403) {
    return new WebslmError(
      "UNAUTHORIZED",
      `${what} needs authorization (HTTP ${status}${detail}); the repository may be gated or private: accept its terms on the Hub and pass a token`,
    );
  }
  if (status === 404) return new WebslmError("NOT_FOUND", `${what} was not found (HTTP 404${detail})`);
  return new WebslmError("NETWORK", `${what} failed with HTTP ${status}${detail}`);
}

interface RevisionResponse {
  sha?: unknown;
  gated?: unknown;
  siblings?: { rfilename?: unknown; size?: unknown; lfs?: { sha256?: unknown } }[];
}

/** Resolves `revision` (branch, tag or sha) of `repo` and lists its files with sizes. */
export async function fetchRevision(
  repo: string,
  revision: string,
  options: HubOptions = {},
): Promise<RevisionInfo> {
  const url = `${hubBase(options.hubUrl)}/api/models/${repo}/revision/${encodeURIComponent(revision)}?blobs=true`;
  const response = await hubFetch(url, options, {}, `${repo}@${revision}`);
  const body = (await response.json()) as RevisionResponse;
  if (typeof body.sha !== "string") {
    throw new WebslmError("NETWORK", `unexpected Hub response for ${repo}@${revision}: no sha`);
  }
  const files: HubFile[] = [];
  for (const sibling of body.siblings ?? []) {
    if (typeof sibling.rfilename !== "string") continue;
    const file: { name: string; size?: number; lfsSha256?: string } = { name: sibling.rfilename };
    if (typeof sibling.size === "number") file.size = sibling.size;
    if (typeof sibling.lfs?.sha256 === "string") file.lfsSha256 = sibling.lfs.sha256;
    files.push(file);
  }
  return { repo, sha: body.sha, files, gated: parseGated(body.gated) };
}

function parseGated(value: unknown): false | "auto" | "manual" {
  return value === "auto" || value === "manual" ? value : false;
}

/**
 * Picks the files to download: the side files the repository has, plus the
 * weights (the shards named by the index, `model.safetensors`, or every
 * top-level `*.safetensors`). `index` is the parsed index when there is one.
 * With `gguf`, or for a repository without safetensors weights, the weights
 * are one GGUF file ({@link pickGgufFile}). A text-to-image pipeline gets
 * the files {@link selectDiffusionFiles} picks.
 */
export function selectCheckpointFiles(
  names: readonly string[],
  index?: { weight_map?: Record<string, string> },
  gguf?: string,
): { side: string[]; weights: string[]; index?: string } {
  // A LoRA adapter needs only its two files.
  if (isAdapterListing(names)) return { side: [ADAPTER_CONFIG], weights: [ADAPTER_WEIGHTS] };
  const present = new Set(names);
  const decision = isDecisionListing(names);
  if (gguf === undefined && !decision) {
    const diffusion = selectDiffusionFiles(names);
    if (diffusion !== undefined) return diffusion;
  }
  const side = [...CHECKPOINT_SIDE_FILES, ...(decision ? DECISION_FILES : [])].filter((f) => present.has(f));
  const hasSafetensors =
    present.has(SAFETENSORS_INDEX) || names.some((n) => !n.includes("/") && n.endsWith(".safetensors"));
  const ggufFile = gguf ?? (hasSafetensors ? undefined : pickGgufFile(names));
  if (ggufFile !== undefined) return { side, weights: present.has(ggufFile) ? [ggufFile] : [] };
  if (present.has(SAFETENSORS_INDEX) && index !== undefined) {
    const weights = [...new Set(Object.values(index.weight_map ?? {}))].sort();
    return { side, weights, index: SAFETENSORS_INDEX };
  }
  if (present.has(SAFETENSORS_SINGLE)) return { side, weights: [SAFETENSORS_SINGLE] };
  const weights = names.filter((n) => !n.includes("/") && n.endsWith(".safetensors")).sort();
  return { side, weights };
}

// ---------------------------------------------------------------------------
// Search

/** A repository returned by {@link searchModels}. */
export interface HubModel {
  readonly repo: string;
  /** `model_type` from the repository's config, when published. */
  readonly modelType?: string;
  readonly architectures?: readonly string[];
  /** Parameter count from the safetensors metadata. */
  readonly params?: number;
  /** Size of the safetensors weights in bytes; absent for a repository of GGUF files. */
  readonly sizeBytes?: number;
  /** Approximate engine memory for the weights, per quant. */
  readonly estimatedMemoryBytes?: { readonly q8: number; readonly q4: number; readonly f32: number };
  /** Whether a token with accepted terms is needed to download it. */
  readonly gated: false | "auto" | "manual";
  /**
   * Whether webslm can run it (architecture supported, safetensors weights
   * or GGUF files, under `maxParams`).
   */
  readonly supported: boolean;
  /** Whether it runs from its GGUF files (their architecture is supported). */
  readonly gguf?: boolean;
  /**
   * Whether it is an embedding model: supported when it is one of
   * {@link ENCODER_MODEL_TYPES} (load it and call `embed`), refused otherwise.
   */
  readonly embedding?: boolean;
  /**
   * Whether it is a speech recognition model (one of
   * {@link SPEECH_MODEL_TYPES}: load it and call `transcribe`).
   */
  readonly speech?: boolean;
  /** Why it is not supported. */
  readonly reason?: string;
  readonly downloads?: number;
  readonly pipelineTag?: string;
}

export interface SearchModelsOptions extends HubOptions {
  /** Largest parameter count considered runnable (default 2e9). */
  readonly maxParams?: number;
  /** Repositories requested from the Hub (default 20). */
  readonly limit?: number;
  /** Drop unsupported repositories from the result (default `false`). */
  readonly supportedOnly?: boolean;
}

interface SearchEntry {
  id?: unknown;
  gated?: unknown;
  downloads?: unknown;
  pipeline_tag?: unknown;
  library_name?: unknown;
  tags?: unknown;
  config?: { model_type?: unknown; architectures?: unknown };
  safetensors?: { total?: unknown; parameters?: Record<string, unknown> };
  gguf?: { total?: unknown; architecture?: unknown };
}

/**
 * Why an embedding, reranker or classifier checkpoint of an architecture
 * other than the supported encoders is refused.
 */
export const EMBEDDING_REASON =
  "embedding model of an unsupported architecture (webslm embeds with BERT, ModernBERT and model2vec)";

const ENCODER_PIPELINES = ["feature-extraction", "sentence-similarity", "text-ranking", "text-classification"];

/**
 * Whether a repository holds an embedding, reranker or classification model
 * rather than one for text generation, even when its architecture is a
 * supported decoder (`Qwen/Qwen3-Embedding-0.6B` is a `qwen3`): an encoder
 * task, the `sentence-transformers` library or its files (`modules.json`,
 * `config_sentence_transformers.json`), and as a last resort a name with
 * `-Embedding` or `-Reranker` in it. The same rules as the CLI.
 */
export function isEmbeddingModel(info: {
  readonly repo: string;
  readonly pipelineTag?: string | undefined;
  readonly libraryName?: string | undefined;
  readonly tags?: readonly string[] | undefined;
  readonly files?: readonly string[] | undefined;
}): boolean {
  const st = "sentence-transformers";
  if (info.pipelineTag !== undefined && ENCODER_PIPELINES.includes(info.pipelineTag)) return true;
  if (info.libraryName === st || info.tags?.includes(st) === true) return true;
  if (info.files?.some((f) => f === "modules.json" || f === "config_sentence_transformers.json") === true) {
    return true;
  }
  const name = (info.repo.split("/").pop() ?? "").toLowerCase();
  return name.includes("-embedding") || name.includes("-reranker");
}

const DTYPE_BYTES: Readonly<Record<string, number>> = {
  F64: 8,
  I64: 8,
  U64: 8,
  F32: 4,
  I32: 4,
  U32: 4,
  F16: 2,
  BF16: 2,
  I16: 2,
  U16: 2,
  F8_E4M3: 1,
  F8_E5M2: 1,
  I8: 1,
  U8: 1,
  BOOL: 1,
};

/** Bytes of a tensor collection given its parameter count per dtype. */
export function bytesForParams(paramsByDtype: Readonly<Record<string, number>>): number {
  let total = 0;
  for (const [dtype, count] of Object.entries(paramsByDtype)) total += count * (DTYPE_BYTES[dtype] ?? 2);
  return total;
}

/** Weight memory once loaded: Q8_0 stores 34 bytes per 32 values, Q4_0 18. */
export function estimateMemory(params: number): { q8: number; q4: number; f32: number } {
  return {
    q8: Math.ceil((params * 34) / 32),
    q4: Math.ceil((params * 18) / 32),
    f32: params * 4,
  };
}

/** Why a model type cannot run, or `undefined` when it can. */
export function unsupportedReason(modelType: string | undefined): string | undefined {
  if (modelType === undefined) return "no config.json model_type published";
  if (
    SUPPORTED_MODEL_TYPES.includes(modelType) ||
    ENCODER_MODEL_TYPES.includes(modelType) ||
    SPEECH_MODEL_TYPES.includes(modelType)
  ) {
    return undefined;
  }
  return `architecture "${modelType}" is not supported yet`;
}

/**
 * Why a checkpoint's dtypes rule it out: pre-quantized weights (MLX, GPTQ,
 * AWQ, bitsandbytes, FP8) packed in integer or 8-bit float tensors, which
 * webslm does not read. A few integer buffers (position ids) are fine.
 */
export function packedWeightsReason(byDtype: Readonly<Record<string, number>>): string | undefined {
  const total = Object.values(byDtype).reduce((a, b) => a + b, 0);
  const packed = Object.entries(byDtype)
    .filter(([dtype, n]) => !["F32", "F16", "BF16", "F64"].includes(dtype) && n * 100 > total)
    .map(([dtype]) => dtype)
    .sort();
  if (packed.length === 0) return undefined;
  return `pre-quantized weights (${packed.join(", ")}); webslm converts F32, F16 and BF16 checkpoints itself`;
}

/**
 * Searches the Hub for models matching `query`, most downloaded first, and
 * tells for each whether webslm can run it. No weights are downloaded.
 */
export async function searchModels(
  query: string,
  options: SearchModelsOptions = {},
): Promise<HubModel[]> {
  const maxParams = options.maxParams ?? 2e9;
  const limit = Math.max(1, Math.min(options.limit ?? 20, 100));
  const params = new URLSearchParams({ search: query.trim(), sort: "downloads", limit: String(limit) });
  for (const field of ["safetensors", "gguf", "config", "gated", "downloads", "pipeline_tag", "library_name", "tags"]) {
    params.append("expand[]", field);
  }
  const url = `${hubBase(options.hubUrl)}/api/models?${params.toString()}`;
  const response = await hubFetch(url, options, {}, `search "${query}"`);
  const body = (await response.json()) as unknown;
  if (!Array.isArray(body)) throw new WebslmError("NETWORK", "unexpected Hub search response");
  const models = (body as SearchEntry[]).flatMap((entry) => {
    const model = toHubModel(entry, maxParams);
    return model === undefined ? [] : [model];
  });
  return options.supportedOnly === true ? models.filter((m) => m.supported) : models;
}

function toHubModel(entry: SearchEntry, maxParams: number): HubModel | undefined {
  if (typeof entry.id !== "string") return undefined;
  const modelType =
    typeof entry.config?.model_type === "string" ? entry.config.model_type : undefined;
  const architectures = Array.isArray(entry.config?.architectures)
    ? entry.config.architectures.filter((a): a is string => typeof a === "string")
    : undefined;
  const byDtype: Record<string, number> = {};
  for (const [dtype, count] of Object.entries(entry.safetensors?.parameters ?? {})) {
    if (typeof count === "number") byDtype[dtype] = count;
  }
  const total = entry.safetensors?.total;
  const ggufArchitecture = typeof entry.gguf?.architecture === "string" ? entry.gguf.architecture : undefined;
  const ggufType = ggufArchitecture === undefined ? undefined : GGUF_ARCHITECTURES[ggufArchitecture];
  const ggufTotal = entry.gguf?.total;
  const params =
    typeof total === "number" ? total : typeof ggufTotal === "number" && ggufType !== undefined ? ggufTotal : undefined;
  const encoder = (modelType !== undefined && ENCODER_MODEL_TYPES.includes(modelType)) || (ggufType !== undefined && ENCODER_MODEL_TYPES.includes(ggufType));
  const embedding = encoder || isEmbeddingModel({
    repo: entry.id,
    pipelineTag: typeof entry.pipeline_tag === "string" ? entry.pipeline_tag : undefined,
    libraryName: typeof entry.library_name === "string" ? entry.library_name : undefined,
    tags: Array.isArray(entry.tags) ? entry.tags.filter((t): t is string => typeof t === "string") : undefined,
  });
  // GGUF files of a supported architecture run whatever else the repository holds.
  const gguf = ggufType !== undefined && (SUPPORTED_MODEL_TYPES.includes(ggufType) || ENCODER_MODEL_TYPES.includes(ggufType));
  let reason = embedding && !encoder ? EMBEDDING_REASON : gguf ? undefined : unsupportedReason(modelType);
  if (reason === undefined && params === undefined) reason = "no safetensors weights";
  if (reason === undefined && !gguf) reason = packedWeightsReason(byDtype);
  if (reason === undefined && params !== undefined && params > maxParams) {
    reason = `${formatParams(params)} parameters exceed the ${formatParams(maxParams)} limit`;
  }
  const model: {
    -readonly [K in keyof HubModel]: HubModel[K];
  } = {
    repo: entry.id,
    gated: parseGated(entry.gated),
    supported: reason === undefined,
  };
  if (modelType !== undefined) model.modelType = modelType;
  else if (gguf) model.modelType = ggufType;
  if (gguf) model.gguf = true;
  if (embedding) model.embedding = true;
  if (modelType !== undefined && SPEECH_MODEL_TYPES.includes(modelType)) model.speech = true;
  if (architectures !== undefined) model.architectures = architectures;
  if (params !== undefined) {
    model.params = params;
    // The search result names no size for GGUF files: unknown, not zero bytes.
    const bytes = bytesForParams(byDtype);
    if (bytes > 0) model.sizeBytes = bytes;
    model.estimatedMemoryBytes = estimateMemory(params);
  }
  if (reason !== undefined) model.reason = reason;
  if (typeof entry.downloads === "number") model.downloads = entry.downloads;
  if (typeof entry.pipeline_tag === "string") model.pipelineTag = entry.pipeline_tag;
  return model;
}

/** `1.5B`, `360M`, `135M`. */
export function formatParams(params: number): string {
  if (params >= 1e9) return `${+(params / 1e9).toFixed(params >= 1e10 ? 0 : 1)}B`;
  if (params >= 1e6) return `${Math.round(params / 1e6)}M`;
  if (params >= 1e3) return `${Math.round(params / 1e3)}K`;
  return String(params);
}

// ---------------------------------------------------------------------------
// Compatibility check

/** Result of {@link checkModel}. */
export interface ModelCheck {
  readonly repo: string;
  readonly revision: string;
  /** Commit sha the revision resolved to. */
  readonly sha: string;
  readonly supported: boolean;
  /** Everything that prevents loading (empty when supported). */
  readonly reasons: readonly string[];
  /**
   * Whether it is an embedding model: supported when its `model_type` is
   * one of {@link ENCODER_MODEL_TYPES} (load it and call `embed`).
   */
  readonly embedding?: boolean;
  /** Whether it is a speech recognition model (load it and call `transcribe`). */
  readonly speech?: boolean;
  readonly modelType?: string;
  readonly gated: false | "auto" | "manual";
  readonly hasTokenizer: boolean;
  readonly hasChatTemplate: boolean;
  /** Safetensors files holding the weights. */
  readonly weightFiles: readonly string[];
  /** Every file a load downloads. */
  readonly files: readonly string[];
  /** Parameter count, from the safetensors headers. */
  readonly params: number;
  /** Parameters per dtype. */
  readonly dtypes: Readonly<Record<string, number>>;
  /** Bytes to download. */
  readonly sizeBytes: number;
  /** Weight memory per quant, from the parameter count (see {@link ModelCheck.memory} for the full estimate). */
  readonly estimatedMemoryBytes: { readonly q8: number; readonly q4: number; readonly f32: number };
  /** The parsed `config.json`, when the repository has one. */
  readonly config?: unknown;
  /** Names and shapes of the tensors of the safetensors headers. */
  readonly tensors?: readonly (readonly [string, readonly number[]])[];
  /**
   * Memory per weight format (weights, KV cache layer by layer and
   * activations at {@link CheckModelOptions.contextLength}), as the engine
   * estimates it before loading. Absent when the config cannot be read.
   * {@link fitModel} compares it with this browser's resources.
   */
  readonly memory?: Readonly<Record<Quant, MemoryEstimate>>;
}

export interface CheckModelOptions extends HubOptions {
  /** Defaults to `"main"`. */
  readonly revision?: string;
  /** Context length the memory estimate assumes (default: min(4096, the model's maximum)). */
  readonly contextLength?: number;
}

/** A parsed safetensors header: tensor name to dtype and shape. */
export type HeaderTensors = Record<string, { dtype: string; shape: number[] }>;

/** Reads a safetensors header with two Range requests. */
export async function fetchSafetensorsHeader(url: string, options: HubOptions): Promise<HeaderTensors> {
  const prefix = new Uint8Array(
    await (await hubFetch(url, options, { headers: { range: "bytes=0-7" } })).arrayBuffer(),
  );
  if (prefix.length < 8) throw new WebslmError("INVALID_CHECKPOINT", `${url}: truncated safetensors header`);
  const length = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true));
  if (length > 100 * 1024 * 1024) {
    throw new WebslmError("INVALID_CHECKPOINT", `${url}: safetensors header of ${length} bytes`);
  }
  const response = await hubFetch(url, options, { headers: { range: `bytes=8-${8 + length - 1}` } });
  const bytes = new Uint8Array(await response.arrayBuffer());
  // A server that ignores Range sends the whole file.
  const json = bytes.length === length ? bytes : bytes.subarray(8, 8 + length);
  const parsed = JSON.parse(new TextDecoder().decode(json)) as Record<string, unknown>;
  const tensors: HeaderTensors = {};
  for (const [name, info] of Object.entries(parsed)) {
    if (name === "__metadata__") continue;
    const { dtype, shape } = info as { dtype?: unknown; shape?: unknown };
    if (typeof dtype === "string" && Array.isArray(shape)) {
      tensors[name] = { dtype, shape: shape.map(Number) };
    }
  }
  return tensors;
}

async function fetchJson(url: string, options: HubOptions): Promise<unknown> {
  return (await hubFetch(url, options)).json();
}

/**
 * Checks that webslm can run `repo` without downloading weights: config,
 * tokenizer and chat template present, safetensors headers read by Range.
 */
export async function checkModel(repo: string, options: CheckModelOptions = {}): Promise<ModelCheck> {
  const revision = options.revision ?? "main";
  const info = await fetchRevision(repo, revision, options);
  const names = info.files.map((f) => f.name);
  const reasons: string[] = [];
  const url = (file: string) => fileUrl(repo, info.sha, file, options.hubUrl);

  let modelType: string | undefined;
  let config: { model_type?: unknown } | undefined;
  const decision = isDecisionListing(names);
  if (decision || names.includes("config.json")) {
    config = (await fetchJson(url(decision ? "encoder/config.json" : "config.json"), options)) as { model_type?: unknown };
    modelType = typeof config.model_type === "string" ? config.model_type : undefined;
    const reason = unsupportedReason(modelType);
    if (reason !== undefined) reasons.push(reason);
  } else {
    reasons.push("no config.json");
  }

  const encoder = modelType !== undefined && ENCODER_MODEL_TYPES.includes(modelType);
  const embedding = encoder || isEmbeddingModel({ repo, files: names });
  if (embedding && !encoder) reasons.unshift(EMBEDDING_REASON);

  const hasTokenizer = names.includes("tokenizer.json") || decision;
  if (!hasTokenizer) reasons.push("no tokenizer.json (only fast tokenizers are supported)");

  let hasChatTemplate = names.includes("chat_template.jinja") || names.includes("chat_template.json");
  if (!hasChatTemplate && names.includes("tokenizer_config.json")) {
    const config = (await fetchJson(url("tokenizer_config.json"), options)) as {
      chat_template?: unknown;
    };
    hasChatTemplate = config.chat_template !== undefined && config.chat_template !== null;
  }

  let index: { weight_map?: Record<string, string> } | undefined;
  if (names.includes(SAFETENSORS_INDEX)) {
    index = (await fetchJson(url(SAFETENSORS_INDEX), options)) as typeof index;
  }
  const selected = selectCheckpointFiles(names, index);
  if (selected.weights.length === 0) reasons.push("no safetensors weights");

  const dtypes: Record<string, number> = {};
  const shapes: (readonly [string, readonly number[]])[] = [];
  let params = 0;
  let hasEmbeddings = false;
  for (const file of selected.weights) {
    const tensors = await fetchSafetensorsHeader(url(file), options);
    for (const [name, tensor] of Object.entries(tensors)) {
      shapes.push([name, tensor.shape]);
      const count = tensor.shape.reduce((n, d) => n * d, 1);
      params += count;
      dtypes[tensor.dtype] = (dtypes[tensor.dtype] ?? 0) + count;
      if (name === "model.embed_tokens.weight") hasEmbeddings = true;
    }
  }
  const speech = modelType !== undefined && SPEECH_MODEL_TYPES.includes(modelType);
  if (selected.weights.length > 0 && !hasEmbeddings && !encoder && !speech) {
    reasons.push("unexpected weight layout (no model.embed_tokens.weight)");
  }
  const packed = packedWeightsReason(dtypes);
  if (packed !== undefined) reasons.push(packed);

  const files = [...selected.side, ...(selected.index ? [selected.index] : []), ...selected.weights];
  const sizes = new Map(info.files.map((f) => [f.name, f.size ?? 0]));
  const check: { -readonly [K in keyof ModelCheck]: ModelCheck[K] } = {
    repo,
    revision,
    sha: info.sha,
    supported: reasons.length === 0,
    reasons,
    gated: info.gated,
    hasTokenizer,
    hasChatTemplate,
    weightFiles: selected.weights,
    files,
    params,
    dtypes,
    sizeBytes: files.reduce((n, f) => n + (sizes.get(f) ?? 0), 0),
    estimatedMemoryBytes: estimateMemory(params),
  };
  if (modelType !== undefined) check.modelType = modelType;
  if (embedding) check.embedding = true;
  if (speech) check.speech = true;
  if (config !== undefined) {
    check.config = config;
    if (shapes.length > 0) {
      check.tensors = shapes;
      try {
        const estimate = (quant: Quant) =>
          estimateModelMemory(config, shapes, {
            quant,
            ...(options.contextLength === undefined ? {} : { contextLength: options.contextLength }),
          });
        check.memory = { q8: estimate("q8"), q4: estimate("q4"), f32: estimate("f32") };
      } catch {
        // A config the estimate cannot read: no memory figures.
      }
    }
  }
  return check;
}
