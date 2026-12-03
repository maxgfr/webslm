/**
 * React bindings for webslm: load a model, ask it, chat with it, embed texts
 * with an encoder, transcribe speech with Whisper and search the Hugging
 * Face Hub from components.
 *
 * ```tsx
 * const { ask, status } = useLLM();
 * ```
 *
 * @packageDocumentation
 */

export { useCapabilities } from "./use-capabilities.js";
export { useEmbeddings, type UseEmbeddingsResult } from "./use-embeddings.js";
export { useTranscription, type UseTranscriptionResult } from "./use-transcription.js";
export { useChat, type UseChatOptions, type UseChatResult } from "./use-chat.js";
export { useLLM, type UseLLMAsk, type UseLLMResult } from "./use-llm.js";
export {
  useModel,
  type ModelStatus,
  type UseModelOptions,
  type UseModelResult,
} from "./use-model.js";
export {
  useModelSearch,
  type UseModelSearchOptions,
  type UseModelSearchResult,
} from "./use-model-search.js";
export type {
  Answer,
  AskOptions,
  AudioInput,
  Capabilities,
  Chat,
  ChatOptions,
  ChatMessage,
  MediaPart,
  EmbedOptions,
  Embeddings,
  GenerationResult,
  HubModel,
  LLM,
  LoadProgress,
  Model,
  ModelInfo,
  ModelSource,
  PromptOptions,
  TextStream,
  TranscribeOptions,
  Transcription,
  WebslmError,
} from "webslm";
