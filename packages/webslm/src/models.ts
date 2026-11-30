/**
 * Public model API. Placeholder: the types describe the planned surface,
 * the implementation lands with the engine milestones.
 */

/** Where the model runs. `"auto"` prefers WebGPU and falls back to the CPU. */
export type Device = "auto" | "webgpu" | "cpu";

/** Progress reported while weights are streamed. */
export interface LoadProgress {
  /** File being fetched, e.g. `"model.safetensors"`. */
  readonly file: string;
  readonly loadedBytes: number;
  readonly totalBytes: number;
}

export interface LoadModelOptions {
  /** Defaults to `"auto"`. */
  readonly device?: Device;
  /** Git revision on the Hugging Face Hub. Defaults to `"main"`. */
  readonly revision?: string;
  /** Base URL of the Hub, for mirrors and self-hosting. */
  readonly hubUrl?: string;
  readonly signal?: AbortSignal;
  readonly onProgress?: (progress: LoadProgress) => void;
}

export interface ChatMessage {
  readonly role: "system" | "user" | "assistant";
  readonly content: string;
}

export interface GenerateOptions {
  readonly maxNewTokens?: number;
  readonly temperature?: number;
  readonly topP?: number;
  readonly signal?: AbortSignal;
}

/** A loaded model. */
export interface Model {
  /** Hugging Face repository id, e.g. `"HuggingFaceTB/SmolLM2-135M-Instruct"`. */
  readonly repo: string;
  /** Backend the model actually runs on. */
  readonly device: Exclude<Device, "auto">;
  /** Streams generated text, chunk by chunk. */
  generate(messages: readonly ChatMessage[], options?: GenerateOptions): AsyncIterable<string>;
  /** Frees GPU buffers and terminates the worker. */
  dispose(): void;
}

/**
 * Loads a model from its original Hugging Face checkpoint
 * (`config.json`, `*.safetensors`, `tokenizer.json`).
 *
 * Not implemented yet: always rejects.
 */
export async function loadModel(repo: string, options: LoadModelOptions = {}): Promise<Model> {
  void options;
  throw new Error(`loadModel("${repo}") is not implemented yet`);
}

/** A model family on the roadmap. */
export interface ModelFamily {
  readonly name: string;
  /** `model_type` in `config.json`, when known. */
  readonly modelType?: string;
  readonly modality: "text" | "vision-language";
  /** A checkpoint the family will be validated against. */
  readonly exampleRepo?: string;
  readonly status: "planned" | "supported";
}

/** Model families on the roadmap. None is runnable yet. */
export const MODEL_FAMILIES: readonly ModelFamily[] = [
  {
    name: "SmolLM2",
    modelType: "llama",
    modality: "text",
    exampleRepo: "HuggingFaceTB/SmolLM2-135M-Instruct",
    status: "planned",
  },
  {
    name: "Qwen3",
    modelType: "qwen3",
    modality: "text",
    exampleRepo: "Qwen/Qwen3-0.6B",
    status: "planned",
  },
  { name: "Qwen3.5", modality: "text", status: "planned" },
  {
    name: "LFM2 / LFM2.5",
    modelType: "lfm2",
    modality: "text",
    exampleRepo: "LiquidAI/LFM2-350M",
    status: "planned",
  },
  { name: "LFM3", modality: "text", status: "planned" },
  {
    name: "SmolVLM",
    modelType: "idefics3",
    modality: "vision-language",
    exampleRepo: "HuggingFaceTB/SmolVLM-256M-Instruct",
    status: "planned",
  },
];
