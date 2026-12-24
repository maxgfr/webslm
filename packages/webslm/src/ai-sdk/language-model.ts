/** The AI SDK language model (specification v4) over a webslm model. */

import type {
  JSONObject,
  LanguageModelV4,
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4FinishReason,
  LanguageModelV4GenerateResult,
  LanguageModelV4StreamPart,
  LanguageModelV4StreamResult,
  LanguageModelV4Usage,
  SharedV4ProviderMetadata,
  SharedV4Warning,
} from "@ai-sdk/provider";

import { toWebslmError } from "../errors.js";
import { DEFAULT_TEMPERATURE, effectiveThink, ReasoningSplitter } from "../simple.js";
import type {
  ChatInputMessage,
  CompletionOptions,
  GenerationResult,
  LoadModelOptions,
  LoadProgress,
  ModelInfo,
} from "../types.js";
import { abortReason, type LoadedModel, type ModelSlot, raceAbort } from "./loader.js";
import { type OutputMode, prepareOutput, thinkingBudgetOf, toolCallId } from "./output.js";
import { contentText, convertPrompt, promptText } from "./prompt.js";

/**
 * Defaults of every call of a model. A call's own settings (`temperature`,
 * `maxOutputTokens`...) and its `providerOptions.webslm` take precedence.
 */
export interface WebslmCallSettings {
  /**
   * Whether a model that can reason before answering (Qwen3) does so: sets
   * the chat template's `enable_thinking`. The AI SDK's `reasoning` call
   * setting overrides it (`"none"` turns it off, any level on). Unset, the
   * template decides.
   */
  readonly think?: boolean;
  /** Largest number of new tokens when the call sets no `maxOutputTokens` (engine default 512). */
  readonly maxTokens?: number;
  /** Sampling temperature when the call sets none; else the checkpoint's, else 0.7. */
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  /** Drop tokens less likely than this fraction of the most likely one. */
  readonly minP?: number;
  /** Penalty on tokens already in the context (1 disables). */
  readonly repetitionPenalty?: number;
  /**
   * Most tokens of a reasoning block before the model must answer. Unset,
   * the AI SDK's `reasoning` level sets one (`minimal` 128, `low` 512,
   * `medium` 2048; none above).
   */
  readonly thinkingBudget?: number;
  /** Extra chat template variables. */
  readonly templateKwargs?: Readonly<Record<string, unknown>>;
}

/** Settings of `webslm(modelId, settings)`: how to load the model, and call defaults. */
export interface WebslmModelSettings extends Omit<LoadModelOptions, "signal">, WebslmCallSettings {}

/** Options of {@link WebslmLanguageModel.load}. */
export interface WebslmPreloadOptions {
  /** Download and load progress, besides the model's own `onProgress`. */
  readonly onProgress?: (progress: LoadProgress) => void;
  /** Stops waiting; the load itself stops when nobody else waits for it. */
  readonly signal?: AbortSignal;
}

const PROVIDER = "webslm";

/** The fields of {@link WebslmCallSettings}: the settings that are not load options. */
export const CALL_SETTING_KEYS = [
  "think",
  "maxTokens",
  "temperature",
  "topK",
  "topP",
  "minP",
  "repetitionPenalty",
  "thinkingBudget",
  "templateKwargs",
] as const satisfies readonly (keyof WebslmCallSettings)[];

/** `providerOptions.webslm` of a call, read leniently (unknown keys and wrong types are ignored). */
function callProviderOptions(options: LanguageModelV4CallOptions): WebslmCallSettings {
  const raw = options.providerOptions?.[PROVIDER];
  if (raw === undefined) return {};
  const out: { -readonly [K in keyof WebslmCallSettings]: WebslmCallSettings[K] } = {};
  if (typeof raw.think === "boolean") out.think = raw.think;
  const numbers = [
    "maxTokens",
    "temperature",
    "topK",
    "topP",
    "minP",
    "repetitionPenalty",
    "thinkingBudget",
  ] as const;
  for (const key of numbers) {
    const value = raw[key];
    if (typeof value === "number") out[key] = value;
  }
  const kwargs = raw.templateKwargs;
  if (typeof kwargs === "object" && kwargs !== null && !Array.isArray(kwargs)) {
    out.templateKwargs = kwargs as Record<string, unknown>;
  }
  return out;
}

/** Whether a call asks the model to think: the AI SDK's `reasoning`, then the settings. */
function thinkOf(
  options: LanguageModelV4CallOptions,
  settings: WebslmCallSettings,
): boolean | undefined {
  switch (options.reasoning) {
    case undefined:
    case "provider-default":
      return settings.think;
    case "none":
      return false;
    default:
      return true;
  }
}

/** Prepends `instruction` to the system message, or adds one. */
function withSystem(messages: ChatInputMessage[], instruction: string): ChatInputMessage[] {
  const first = messages[0];
  if (first?.role === "system") {
    return [{ role: "system", content: `${contentText(first.content)}\n\n${instruction}` }, ...messages.slice(1)];
  }
  return [{ role: "system", content: instruction }, ...messages];
}

/** What a call sends to the engine, and what it could not honour. */
interface PreparedCall {
  readonly messages: ChatInputMessage[];
  readonly warnings: SharedV4Warning[];
  readonly settings: WebslmCallSettings;
  readonly think: boolean | undefined;
  readonly output: OutputMode;
}

function prepare(options: LanguageModelV4CallOptions, defaults: WebslmCallSettings): PreparedCall {
  const converted = convertPrompt(options.prompt);
  let messages = converted.messages;
  const warnings = [...converted.warnings];
  const settings = { ...defaults, ...callProviderOptions(options) };
  const output = prepareOutput(options);
  warnings.push(...output.warnings);
  if (output.instruction !== undefined) messages = withSystem(messages, output.instruction);
  return { messages, warnings, settings, think: thinkOf(options, settings), output: output.mode };
}

/** Engine generation options of a call. */
function generationOptions(
  options: LanguageModelV4CallOptions,
  prepared: PreparedCall,
  info: ModelInfo,
  thinkingSwitch: boolean,
): CompletionOptions {
  const { settings, think, output } = prepared;
  const maxTokens = options.maxOutputTokens ?? settings.maxTokens;
  const thinkingBudget =
    think === false ? undefined : (settings.thinkingBudget ?? thinkingBudgetOf(options.reasoning));
  const schema = output.kind === "text" ? undefined : output.schema;
  const topK = options.topK ?? settings.topK;
  const topP = options.topP ?? settings.topP;
  const kwargs = {
    ...settings.templateKwargs,
    ...(think !== undefined && thinkingSwitch ? { enable_thinking: think } : {}),
  };
  return {
    temperature:
      options.temperature ??
      settings.temperature ??
      info.generationConfig.temperature ??
      DEFAULT_TEMPERATURE,
    ...(maxTokens === undefined ? {} : { maxTokens }),
    ...(topK === undefined ? {} : { topK }),
    ...(topP === undefined ? {} : { topP }),
    ...(settings.minP === undefined ? {} : { minP: settings.minP }),
    ...(settings.repetitionPenalty === undefined
      ? {}
      : { repetitionPenalty: settings.repetitionPenalty }),
    ...(options.presencePenalty === undefined ? {} : { presencePenalty: options.presencePenalty }),
    ...(options.frequencyPenalty === undefined ? {} : { frequencyPenalty: options.frequencyPenalty }),
    ...(thinkingBudget === undefined ? {} : { thinkingBudget }),
    ...(output.kind === "text" ? {} : schema === undefined ? { json: true } : { schema }),
    ...(options.seed === undefined ? {} : { seed: options.seed }),
    ...(options.stopSequences === undefined || options.stopSequences.length === 0
      ? {}
      : { stop: options.stopSequences }),
    ...(Object.keys(kwargs).length === 0 ? {} : { templateKwargs: kwargs }),
  };
}

function finishReasonOf(result: GenerationResult | undefined): LanguageModelV4FinishReason {
  if (result === undefined) return { unified: "other", raw: undefined };
  const raw: string = result.finishReason;
  switch (raw) {
    case "stop":
    case "stop_string":
      return { unified: "stop", raw };
    case "length":
    case "context_full":
      return { unified: "length", raw };
    default:
      return { unified: "other", raw };
  }
}

/** The input of a forced tool call, when the model wrote valid JSON. */
function toolInputOf(output: OutputMode, text: string): string | undefined {
  if (output.kind !== "tool") return undefined;
  const input = text.trim();
  try {
    JSON.parse(input);
    return input;
  } catch {
    // Cut by `maxTokens`, say: left as text.
    return undefined;
  }
}

function usageOf(result: GenerationResult | undefined, reasoned: boolean): LanguageModelV4Usage {
  if (result === undefined) {
    return {
      inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
      outputTokens: { total: undefined, text: undefined, reasoning: undefined },
    };
  }
  return {
    inputTokens: {
      total: result.promptTokens,
      noCache: result.promptTokens - result.reusedTokens,
      cacheRead: result.reusedTokens,
      cacheWrite: undefined,
    },
    outputTokens: {
      total: result.generatedTokens,
      // The split between reasoning and answer is not counted.
      text: reasoned ? undefined : result.generatedTokens,
      reasoning: reasoned ? undefined : 0,
    },
    raw: {
      promptTokens: result.promptTokens,
      reusedTokens: result.reusedTokens,
      generatedTokens: result.generatedTokens,
    },
  };
}

function metadataOf(result: GenerationResult | undefined, info: ModelInfo): SharedV4ProviderMetadata {
  const webslm: JSONObject = { backend: info.backend };
  if (result !== undefined) {
    webslm.finishReason = result.finishReason;
    webslm.timeToFirstTokenMs = result.timeToFirstTokenMs;
    webslm.tokensPerSecond = result.tokensPerSecond;
  }
  return { webslm };
}

/** Receives a generation as it runs. */
interface RunSink {
  text(piece: string): void;
  reasoning(piece: string): void;
}

/** A finished generation. */
interface RunOutcome {
  readonly result: GenerationResult | undefined;
  readonly info: ModelInfo;
}

/**
 * A webslm model as an AI SDK `LanguageModelV4`. The checkpoint is
 * downloaded and loaded on the first call (or by {@link load}), then kept
 * for later calls; calls run one after the other.
 */
export class WebslmLanguageModel implements LanguageModelV4 {
  readonly specificationVersion = "v4";
  readonly provider = PROVIDER;
  readonly modelId: string;
  /**
   * No URL is read by the model itself: the AI SDK downloads image and
   * video URLs and passes their bytes (vision-language models).
   */
  readonly supportedUrls: Record<string, RegExp[]> = {};
  readonly #slot: ModelSlot;
  readonly #settings: WebslmModelSettings;

  /** @internal Created by a provider: `webslm(modelId)` or `createWebslm(...)(modelId)`. */
  constructor(modelId: string, slot: ModelSlot, settings: WebslmModelSettings) {
    this.modelId = modelId;
    this.#slot = slot;
    this.#settings = settings;
  }

  /** Description of the model once loaded (architecture, backend, files...). */
  get info(): ModelInfo | undefined {
    return this.#slot.loaded?.model.info();
  }

  /**
   * Downloads (once, into the cache) and loads the model now rather than on
   * the first call, reporting progress. Resolves to its description.
   */
  async load(options: WebslmPreloadOptions = {}): Promise<ModelInfo> {
    const loaded = await this.#acquire(options.signal, options.onProgress);
    return loaded.model.info();
  }

  /**
   * Frees the model (once the generation in progress ends). Every language
   * model of the provider with the same id and load options shares it; the
   * next call loads it again.
   */
  unload(): Promise<void> {
    return this.#slot.unload();
  }

  #acquire(
    signal: AbortSignal | undefined,
    onProgress?: (progress: LoadProgress) => void,
  ): Promise<LoadedModel> {
    return this.#slot.acquire(signal, [this.#settings.onProgress, onProgress]);
  }

  /** Runs a generation: loads the model if needed, then waits for its turn. */
  async #run(
    options: LanguageModelV4CallOptions,
    prepared: PreparedCall,
    sink: RunSink,
    signal: AbortSignal,
  ): Promise<RunOutcome> {
    const loaded = await this.#acquire(signal);
    return raceAbort(
      loaded.lock.run(async () => {
        if (signal.aborted) throw abortReason(signal);
        const { model } = loaded;
        const info = model.info();
        const traits = await loaded.traits;
        const generation = generationOptions(options, prepared, info, traits.thinkingSwitch);
        const splitter = new ReasoningSplitter(
          sink,
          traits.opensReasoning(effectiveThink(prepared.think, prepared.settings.templateKwargs)),
        );
        let result: GenerationResult | undefined;
        if (info.hasChatTemplate) {
          const stream = model.chat(prepared.messages, { ...generation, signal });
          for await (const delta of stream) splitter.push(delta);
          result = await stream.result;
        } else {
          await model.generate(promptText(prepared.messages), {
            ...generation,
            raw: true,
            signal,
            onDelta: (delta) => splitter.push(delta),
          });
        }
        if (signal.aborted) throw abortReason(signal);
        splitter.end();
        return { result, info };
      }),
      signal,
    );
  }

  async doGenerate(options: LanguageModelV4CallOptions): Promise<LanguageModelV4GenerateResult> {
    const prepared = prepare(options, this.#settings);
    const call = callSignal(options.abortSignal);
    const timestamp = new Date();
    let text = "";
    let reasoning = "";
    try {
      const { result, info } = await this.#run(
        options,
        prepared,
        {
          text: (piece) => (text += piece),
          reasoning: (piece) => (reasoning += piece),
        },
        call.signal,
      );
      const content: LanguageModelV4Content[] = [];
      if (reasoning !== "") content.push({ type: "reasoning", text: reasoning });
      const input = toolInputOf(prepared.output, text);
      if (input !== undefined && prepared.output.kind === "tool") {
        const toolName = prepared.output.tool.name;
        content.push({ type: "tool-call", toolCallId: toolCallId(), toolName, input });
      } else if (text !== "") {
        content.push({ type: "text", text });
      }
      const finishReason = finishReasonOf(result);
      return {
        content,
        finishReason: input === undefined ? finishReason : { unified: "tool-calls", raw: finishReason.raw },
        usage: usageOf(result, reasoning !== ""),
        providerMetadata: metadataOf(result, info),
        response: { modelId: this.modelId, timestamp },
        warnings: prepared.warnings,
      };
    } catch (error) {
      throw publicError(error, options.abortSignal);
    } finally {
      call.release();
    }
  }

  async doStream(options: LanguageModelV4CallOptions): Promise<LanguageModelV4StreamResult> {
    const prepared = prepare(options, this.#settings);
    const call = callSignal(options.abortSignal);
    // Load before answering, so that a failed download rejects the call.
    try {
      await this.#acquire(call.signal);
    } catch (error) {
      call.release();
      throw publicError(error, options.abortSignal);
    }
    const modelId = this.modelId;
    const timestamp = new Date();
    // Cancelled by the reader, closed or errored: nothing more is enqueued.
    let ended = false;
    const stream = new ReadableStream<LanguageModelV4StreamPart>({
      start: (out) => {
        const enqueue = (part: LanguageModelV4StreamPart) => {
          if (!ended) out.enqueue(part);
        };
        const end = (error?: unknown) => {
          if (ended) return;
          ended = true;
          if (error === undefined) out.close();
          else out.error(error);
        };
        enqueue({ type: "stream-start", warnings: prepared.warnings });
        enqueue({ type: "response-metadata", modelId, timestamp });
        let open: "text" | "reasoning" | undefined;
        let reasoned = false;
        let toolText = "";
        const close = () => {
          if (open === "text") enqueue({ type: "text-end", id: "text-0" });
          if (open === "reasoning") enqueue({ type: "reasoning-end", id: "reasoning-0" });
          open = undefined;
        };
        const sink: RunSink = {
          reasoning: (delta) => {
            if (open !== "reasoning") {
              close();
              open = "reasoning";
              reasoned = true;
              enqueue({ type: "reasoning-start", id: "reasoning-0" });
            }
            enqueue({ type: "reasoning-delta", id: "reasoning-0", delta });
          },
          text: (delta) => {
            // A tool call is sent whole once its JSON is complete.
            if (prepared.output.kind === "tool") {
              toolText += delta;
              return;
            }
            if (open !== "text") {
              close();
              open = "text";
              enqueue({ type: "text-start", id: "text-0" });
            }
            enqueue({ type: "text-delta", id: "text-0", delta });
          },
        };
        this.#run(options, prepared, sink, call.signal)
          .then(
            ({ result, info }) => {
              close();
              let finishReason = finishReasonOf(result);
              const input = toolInputOf(prepared.output, toolText);
              if (input !== undefined && prepared.output.kind === "tool") {
                const id = toolCallId();
                const toolName = prepared.output.tool.name;
                enqueue({ type: "tool-input-start", id, toolName });
                enqueue({ type: "tool-input-delta", id, delta: input });
                enqueue({ type: "tool-input-end", id });
                enqueue({ type: "tool-call", toolCallId: id, toolName, input });
                finishReason = { unified: "tool-calls", raw: finishReason.raw };
              } else if (toolText !== "") {
                enqueue({ type: "text-start", id: "text-0" });
                enqueue({ type: "text-delta", id: "text-0", delta: toolText });
                enqueue({ type: "text-end", id: "text-0" });
              }
              enqueue({
                type: "finish",
                finishReason,
                usage: usageOf(result, reasoned),
                providerMetadata: metadataOf(result, info),
              });
              end();
            },
            (error: unknown) => {
              if (options.abortSignal?.aborted === true) {
                end(abortReason(options.abortSignal));
                return;
              }
              enqueue({ type: "error", error: toWebslmError(error) });
              end();
            },
          )
          .finally(() => call.release());
      },
      cancel: () => {
        ended = true;
        call.abort();
      },
    });
    return { stream };
  }
}

/** A signal that aborts with the caller's, or when the call stops it itself. */
interface CallSignal {
  readonly signal: AbortSignal;
  abort(): void;
  /** Stops following the caller's signal. */
  release(): void;
}

function callSignal(caller: AbortSignal | undefined): CallSignal {
  const controller = new AbortController();
  const follow = () => controller.abort(caller?.reason);
  if (caller?.aborted === true) follow();
  else caller?.addEventListener("abort", follow, { once: true });
  return {
    signal: controller.signal,
    abort: () => controller.abort(),
    release: () => caller?.removeEventListener("abort", follow),
  };
}

/** The caller's abort reason when it aborted, else a typed webslm error. */
function publicError(error: unknown, signal: AbortSignal | undefined): unknown {
  if (signal?.aborted === true) return abortReason(signal);
  if (error instanceof DOMException) return error;
  return toWebslmError(error);
}
