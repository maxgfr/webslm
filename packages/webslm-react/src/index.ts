/**
 * React bindings for webslm: load a model, ask it, chat with it and search
 * the Hugging Face Hub from components.
 *
 * ```tsx
 * const { ask, status } = useLLM();
 * ```
 *
 * @packageDocumentation
 */

export { useCapabilities } from "./use-capabilities.js";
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
  Capabilities,
  Chat,
  ChatOptions,
  ChatMessage,
  MediaPart,
  GenerationResult,
  HubModel,
  LLM,
  LoadProgress,
  Model,
  ModelInfo,
  ModelSource,
  PromptOptions,
  TextStream,
  WebslmError,
} from "webslm";
