/**
 * The simple API: {@link load}, {@link ask}, {@link stream} and
 * {@link LLM.chat}, built on {@link loadModel}, {@link Model} and
 * {@link Session}.
 */

import { AsyncQueue } from "./async-queue.js";
import { recommendedSampling } from "./curated.js";
import { WebslmError, abortError, isAborted, toWebslmError } from "./errors.js";
import { unloadImageModels } from "./image.js";
import { loadModel, type Model, type Session } from "./models.js";
import type {
  ChatMessage,
  CompletionOptions,
  MediaPart,
  ImageInput,
  LoadModelOptions,
  MediaOptions,
  ModelInfo,
  ModelSource,
  SpeculativeMode,
  VideoInput,
} from "./types.js";

/**
 * The model {@link load}, {@link ask} and {@link stream} use when none is
 * given: LFM2.5 350M, small (about 710 MB to download once), ungated, quick
 * on the CPU, and able to follow a conversation (the SmolLM2 checkpoints of
 * the same size lose track of it after a turn or two).
 */
export const DEFAULT_MODEL = "LiquidAI/LFM2.5-350M";

/**
 * Sampling temperature used when neither the call, the model card of a
 * curated model (`recommendedSampling`) nor the checkpoint's
 * `generation_config.json` sets one.
 */
export const DEFAULT_TEMPERATURE = 0.7;

/** Largest number of new tokens of an answer, unless `maxTokens` says otherwise. */
export const DEFAULT_MAX_TOKENS = 512;

// ---------------------------------------------------------------------------
// Public types

/** Options of every generation of the simple API. All are optional. */
export interface PromptOptions {
  /** Largest number of new tokens (default 512). Reasoning counts towards it. */
  readonly maxTokens?: number;
  /**
   * Sampling temperature; `0` is greedy (deterministic) decoding. Defaults to
   * the model card's recommended sampling for the curated models
   * (`recommendedSampling`), else the checkpoint's `generation_config.json`
   * value, else 0.7.
   */
  readonly temperature?: number;
  /** System prompt sent before the user message. */
  readonly system?: string;
  /**
   * Whether a model that can reason before answering (Qwen3, for example)
   * should do so: sets the chat template's `enable_thinking`. Ignored by
   * models whose template has no such switch. Unset, the template decides
   * (Qwen3 thinks by default).
   */
  readonly think?: boolean;
  /** Strings that end the answer (not included in it). */
  readonly stop?: readonly string[];
  /** Seed of the sampler, for reproducible sampling at a temperature above 0. */
  readonly seed?: number;
  /** Sampling: keep the k most likely tokens (0 disables). */
  readonly topK?: number;
  /** Sampling: nucleus threshold (1 disables). */
  readonly topP?: number;
  /** Sampling: drop tokens less likely than this fraction of the best one. */
  readonly minP?: number;
  /** Penalty on tokens already in the context (1 disables). */
  readonly repetitionPenalty?: number;
  /** Penalty on tokens already generated, once each (0 disables). */
  readonly presencePenalty?: number;
  /** Penalty on tokens already generated, per occurrence (0 disables). */
  readonly frequencyPenalty?: number;
  /**
   * Answer with a JSON object (constrained decoding); parse it with
   * `JSON.parse`. See also `schema`.
   */
  readonly json?: boolean;
  /** Answer with JSON following this JSON schema (supported subset: see `GenerateOptions.schema`). */
  readonly schema?: Readonly<Record<string, unknown>> | boolean;
  /** Most tokens of reasoning before the model must answer (models that think, like Qwen3). */
  readonly thinkingBudget?: number;
  /** Stop when the answer starts repeating itself. */
  readonly loopDetection?: boolean;
  /**
   * When the context is full, drop the oldest turns (keeping the system
   * prompt) instead of stopping: long chats keep going.
   */
  readonly contextShift?: boolean;
  /**
   * Speculative decoding: `"off"` (the default), `"auto"`, a number of
   * drafted tokens per pass, or `"mtp"` / `"mtp:k"` (the checkpoint's
   * multi-token prediction head, loaded with the `mtp` load option). Same
   * answer, faster when the drafts hold (see `GenerateOptions.speculative`).
   */
  readonly speculative?: SpeculativeMode;
  /** Extra chat template variables, passed as is (`think` sets `enable_thinking`). */
  readonly templateKwargs?: Readonly<Record<string, unknown>>;
  /** Aborts the generation: `ask` then rejects with a `WebslmError` whose code is `"ABORTED"`. */
  readonly signal?: AbortSignal;
  /** Called with each piece of the answer as it is generated (reasoning excluded). */
  readonly onToken?: (text: string) => void;
  /** Called with each piece of the reasoning, for models that think before answering. */
  readonly onReasoning?: (text: string) => void;
  /**
   * Images sent with the prompt, before its text (vision-language models,
   * see `ModelInfo.vision`).
   */
  readonly images?: readonly ImageInput[];
  /** A video sent with the prompt, before its text (models with `vision.videos`). */
  readonly video?: VideoInput;
  /** How images and videos are read: video sampling, processor settings. */
  readonly media?: MediaOptions;
}

/** Options of {@link LLM.ask} and {@link Chat.send}. */
export interface AskOptions extends PromptOptions {
  /**
   * Resolve to `{ text, reasoning }` instead of the answer alone, to read
   * what a reasoning model thought before answering.
   */
  readonly withReasoning?: boolean;
}

/** An answer with the reasoning that preceded it (`""` when the model did not reason). */
export interface Answer {
  /** The answer, without the reasoning block. */
  readonly text: string;
  /** The content of the `<think>…</think>` block, trimmed. */
  readonly reasoning: string;
}

/**
 * A streamed answer: iterate it with `for await` for pieces of text as they
 * are generated (reasoning excluded).
 *
 * ```ts
 * const answer = stream("Tell me a story");
 * for await (const text of answer) process.stdout.write(text);
 * console.log(await answer.reasoning);
 * ```
 */
export interface TextStream extends AsyncIterable<string> {
  /** The whole answer, once generated. Rejects with the generation's error. */
  readonly text: Promise<string>;
  /** The whole reasoning (`""` when the model did not reason), once generated. */
  readonly reasoning: Promise<string>;
  /**
   * Stops the generation. The stream then ends normally and `text` resolves
   * to what was generated so far. Leaving a `for await` loop early stops it too.
   */
  stop(): void;
}

/** Options of {@link LLM.chat}. */
export interface ChatOptions {
  /** System prompt of the conversation. */
  readonly system?: string;
  /** Turns to start from (user and assistant messages). */
  readonly messages?: readonly ChatMessage[];
  /** Default options of every turn; those given to `send` or `stream` take precedence. */
  readonly defaults?: Omit<
    AskOptions,
    "system" | "signal" | "onToken" | "onReasoning" | "withReasoning" | "images" | "video"
  >;
}

/** Options of {@link Chat.send} and {@link Chat.stream}: the conversation sets the system prompt. */
export type ChatTurnOptions = Omit<AskOptions, "system">;

/**
 * A conversation that remembers its turns. Each conversation keeps its own
 * cache in the engine, so a turn only processes the new message.
 *
 * ```ts
 * const chat = llm.chat({ system: "You are concise." });
 * await chat.send("My name is Ana.");
 * for await (const text of chat.stream("What is my name?")) process.stdout.write(text);
 * ```
 */
export interface Chat {
  /** The system prompt, if any. */
  readonly system: string | undefined;
  /**
   * The conversation so far: user messages and the answers (without their
   * reasoning). A turn is added once its answer is complete or stopped.
   */
  readonly history: readonly ChatMessage[];
  /** Sends a user message and resolves to the answer. Turns run one after the other. */
  send(content: string, options: ChatTurnOptions & { readonly withReasoning: true }): Promise<Answer>;
  send(content: string, options?: ChatTurnOptions & { readonly withReasoning?: false }): Promise<string>;
  send(content: string, options?: ChatTurnOptions): Promise<string | Answer>;
  /** Sends a user message and streams the answer. */
  stream(content: string, options?: Omit<ChatTurnOptions, "withReasoning">): TextStream;
  /** Forgets every turn (the system prompt stays). A turn in progress is not recorded. */
  reset(): void;
  /** Frees the conversation's cache in the engine. Later turns reject with `DISPOSED`. */
  dispose(): Promise<void>;
}

/**
 * A loaded model with simple methods. `ask` and `stream` are single-turn
 * (nothing is remembered between calls); `chat` starts a conversation.
 * Calls on one model run one after the other.
 *
 * ```ts
 * const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct");
 * console.log(await llm.ask("Write a haiku about the sea"));
 * await llm.unload();
 * ```
 */
export interface LLM {
  /** Architecture, sizes, quant, backend and the files loaded. */
  readonly info: ModelInfo;
  /** The underlying {@link Model}, for the advanced API (sessions, scoring, raw options). */
  readonly model: Model;
  /** Answers a single prompt. */
  ask(prompt: string, options: AskOptions & { readonly withReasoning: true }): Promise<Answer>;
  ask(prompt: string, options?: AskOptions & { readonly withReasoning?: false }): Promise<string>;
  ask(prompt: string, options?: AskOptions): Promise<string | Answer>;
  /** Streams the answer to a single prompt. */
  stream(prompt: string, options?: PromptOptions): TextStream;
  /** Starts a conversation that remembers its turns. */
  chat(options?: ChatOptions): Chat;
  /** Frees the model and stops its worker. Every later call rejects with `DISPOSED`. */
  unload(): Promise<void>;
}

/** Options of the module-level {@link ask}: {@link AskOptions} plus the model to use. */
export interface SharedAskOptions extends AskOptions {
  /**
   * Hugging Face repository id or {@link ModelSource} (default
   * {@link DEFAULT_MODEL}). Loaded on first use, then shared by every
   * module-level call with the same model until {@link unloadAll}.
   */
  readonly model?: string | ModelSource;
}

/** Options of the module-level {@link stream}. */
export type SharedStreamOptions = Omit<SharedAskOptions, "withReasoning">;

// ---------------------------------------------------------------------------
// Reasoning blocks

const OPEN = "<think>";
const CLOSE = "</think>";

/** @internal Receives the answer and the reasoning of a {@link ReasoningSplitter}. */
export interface Sink {
  text(text: string): void;
  reasoning(text: string): void;
}

/** Length of the longest proper prefix of `tag` that ends `text`. */
function partialTagLength(text: string, tag: string): number {
  for (let n = Math.min(tag.length - 1, text.length); n > 0; n--) {
    if (text.endsWith(tag.slice(0, n))) return n;
  }
  return 0;
}

/**
 * Separates a leading `<think>…</think>` block from the answer, on a stream
 * of text pieces. Tags split across pieces are handled; the whitespace
 * around the reasoning and at the start of the answer is dropped.
 */
export class ReasoningSplitter {
  readonly #sink: Sink;
  #mode: "start" | "reasoning" | "answer-start" | "answer";
  #buffer = "";
  #reasoningStarted = false;

  /** @param opened The prompt already opened the block (the template ends with `<think>`). */
  constructor(sink: Sink, opened: boolean) {
    this.#sink = sink;
    this.#mode = opened ? "reasoning" : "start";
  }

  /** Whether the text so far ends inside an unclosed reasoning block. */
  get inReasoning(): boolean {
    return this.#mode === "reasoning";
  }

  push(text: string): void {
    this.#buffer += text;
    this.#drain(false);
  }

  /** Flushes what is held back, at the end of the generation. */
  end(): void {
    this.#drain(true);
  }

  #drain(final: boolean): void {
    for (;;) {
      switch (this.#mode) {
        case "start": {
          const head = this.#buffer.trimStart();
          if (head.startsWith(OPEN)) {
            this.#buffer = head.slice(OPEN.length);
            this.#mode = "reasoning";
            continue;
          }
          // Whitespace or the beginning of `<think>`: wait for more.
          if (!final && OPEN.startsWith(head)) return;
          this.#mode = "answer";
          continue;
        }
        case "reasoning": {
          const close = this.#buffer.indexOf(CLOSE);
          if (close !== -1) {
            this.#reasoning(this.#buffer.slice(0, close), true);
            this.#buffer = this.#buffer.slice(close + CLOSE.length);
            this.#mode = "answer-start";
            continue;
          }
          if (final) {
            this.#reasoning(this.#buffer, true);
            this.#buffer = "";
            return;
          }
          // Hold back a possible partial `</think>` and trailing whitespace.
          const safe = this.#buffer
            .slice(0, this.#buffer.length - partialTagLength(this.#buffer, CLOSE))
            .trimEnd();
          this.#reasoning(safe, false);
          this.#buffer = this.#buffer.slice(safe.length);
          return;
        }
        case "answer-start": {
          const head = this.#buffer.trimStart();
          this.#buffer = head;
          if (head === "") return;
          this.#mode = "answer";
          continue;
        }
        case "answer":
          if (this.#buffer !== "") this.#sink.text(this.#buffer);
          this.#buffer = "";
          return;
      }
    }
  }

  #reasoning(text: string, closing: boolean): void {
    let piece = text;
    if (!this.#reasoningStarted) {
      piece = piece.trimStart();
      if (piece === "") return;
      this.#reasoningStarted = true;
    }
    if (closing) piece = piece.trimEnd();
    if (piece !== "") this.#sink.reasoning(piece);
  }
}

/**
 * Splits a model's output into its answer and the `<think>…</think>` block
 * that reasoning models (Qwen3, LFM thinking checkpoints...) write first.
 * Text without such a block is all answer. `open` is `true` while the block
 * is not closed yet (a stream still thinking, or an answer cut by `maxTokens`).
 *
 * `opened` says that the prompt already opened the block (templates such as
 * Qwen3.5's and LFM3's end with `<think>` when thinking is on), so the output
 * starts inside it. Left out, it is inferred: an output that closes a block
 * it never opened started inside one.
 *
 * ```ts
 * splitReasoning("<think>\nThe user greets me.\n</think>\n\nHello!");
 * // { text: "Hello!", reasoning: "The user greets me.", open: false }
 * splitReasoning("The user greets me.\n</think>\n\nHello!");
 * // the same
 * ```
 */
export function splitReasoning(output: string, opened?: boolean): Answer & { readonly open: boolean } {
  let text = "";
  let reasoning = "";
  const close = output.indexOf(CLOSE);
  const startsInside = opened ?? (close !== -1 && !output.slice(0, close).includes(OPEN));
  const splitter = new ReasoningSplitter(
    {
      text: (t) => (text += t),
      reasoning: (t) => (reasoning += t),
    },
    startsInside,
  );
  splitter.push(output);
  const open = splitter.inReasoning;
  splitter.end();
  return { text, reasoning, open };
}

// ---------------------------------------------------------------------------
// Streams

/** What a running generation receives from its {@link TextStreamImpl}. */
interface RunContext {
  /** Aborted by `stop()` or by the caller's signal. */
  readonly signal: AbortSignal;
  /** Whether `stop()` (and not the caller's signal) ended the generation. */
  readonly stopped: () => boolean;
  readonly sink: Sink;
}

class TextStreamImpl implements TextStream {
  readonly text: Promise<string>;
  readonly reasoning: Promise<string>;
  readonly #queue = new AsyncQueue<string>();
  readonly #controller = new AbortController();
  #stopped = false;

  constructor(run: (context: RunContext) => Promise<void>, options: PromptOptions) {
    const { signal, onToken, onReasoning } = options;
    const onAbort = () => this.#controller.abort(signal?.reason);
    if (isAborted(signal)) onAbort();
    else signal?.addEventListener("abort", onAbort, { once: true });

    let text = "";
    let reasoning = "";
    // An error thrown by a callback stops the generation and is rethrown as is.
    let callbackError: { error: unknown } | undefined;
    const call = (callback: ((t: string) => void) | undefined, piece: string) => {
      if (callback === undefined || callbackError !== undefined) return;
      try {
        callback(piece);
      } catch (error) {
        callbackError = { error };
        this.stop();
      }
    };
    const context: RunContext = {
      signal: this.#controller.signal,
      stopped: () => this.#stopped && !isAborted(signal),
      sink: {
        text: (piece) => {
          text += piece;
          this.#queue.push(piece);
          call(onToken, piece);
        },
        reasoning: (piece) => {
          reasoning += piece;
          call(onReasoning, piece);
        },
      },
    };
    const done = run(context)
      .then(
        () => {
          if (callbackError !== undefined) throw callbackError.error;
          return { text, reasoning };
        },
        (error: unknown) => {
          throw callbackError !== undefined ? callbackError.error : toWebslmError(error);
        },
      )
      .catch((error: unknown) => {
        this.#queue.fail(error);
        throw error;
      })
      .finally(() => {
        signal?.removeEventListener("abort", onAbort);
        this.#queue.end();
      });
    this.text = done.then((r) => r.text);
    this.reasoning = done.then((r) => r.reasoning);
    // Iterating is enough: unread promises must not report unhandled rejections.
    this.text.catch(() => {});
    this.reasoning.catch(() => {});
  }

  stop(): void {
    if (this.#queue.done || this.#stopped) return;
    this.#stopped = true;
    this.#controller.abort();
  }

  [Symbol.asyncIterator](): AsyncIterator<string> {
    return this.#queue.iterate(() => this.stop());
  }
}

/** @internal Runs async functions one at a time, in call order. */
export class Lock {
  #tail: Promise<unknown> = Promise.resolve();

  run<T>(fn: () => Promise<T>): Promise<T> {
    const result = this.#tail.then(fn);
    this.#tail = result.catch(() => {});
    return result;
  }
}

/** Resolves an `ask`-style call from a stream. */
async function answerOf(stream: TextStream, withReasoning: boolean | undefined): Promise<string | Answer> {
  const text = await stream.text;
  return withReasoning === true ? { text, reasoning: await stream.reasoning } : text;
}

// ---------------------------------------------------------------------------
// Models

/** @internal How the chat template treats reasoning, probed once per model. */
export interface TemplateTraits {
  /** The template reads `enable_thinking`. */
  readonly thinkingSwitch: boolean;
  /** Whether the rendered prompt ends inside an opened `<think>` block, by `think` value. */
  readonly opensReasoning: (think: boolean | undefined) => boolean;
}

const NO_TRAITS: TemplateTraits = { thinkingSwitch: false, opensReasoning: () => false };

/** @internal The `think` value a prompt is rendered with: the option, else the template variable. */
export function effectiveThink(
  think: boolean | undefined,
  templateKwargs: Readonly<Record<string, unknown>> | undefined,
): boolean | undefined {
  const variable = templateKwargs?.["enable_thinking"];
  return think ?? (typeof variable === "boolean" ? variable : undefined);
}

/** What a generation needs: where to run, in which order, and what to send. */
interface Turn {
  readonly target: () => Promise<Pick<Model, "generate">>;
  readonly lock: Lock;
  readonly input: () => string | readonly ChatMessage[];
  /** Called with the answer when the generation completed or was stopped. */
  readonly onAnswer?: (answer: Answer) => void;
}

/** @internal The {@link LLM} implementation. */
class LLMImpl implements LLM {
  readonly model: Model;
  readonly #lock = new Lock();
  #traits: Promise<TemplateTraits> | undefined;

  constructor(model: Model) {
    this.model = model;
  }

  get info(): ModelInfo {
    return this.model.info();
  }

  ask(prompt: string, options: AskOptions & { readonly withReasoning: true }): Promise<Answer>;
  ask(prompt: string, options?: AskOptions & { readonly withReasoning?: false }): Promise<string>;
  ask(prompt: string, options?: AskOptions): Promise<string | Answer>;
  ask(prompt: string, options: AskOptions = {}): Promise<string | Answer> {
    return answerOf(this.stream(prompt, options), options.withReasoning);
  }

  stream(prompt: string, options: PromptOptions = {}): TextStream {
    return new TextStreamImpl((context) => this.runPrompt(context, prompt, options), options);
  }

  chat(options: ChatOptions = {}): Chat {
    return new ChatImpl(this, options);
  }

  async unload(): Promise<void> {
    await this.model.unload();
  }

  /** @internal Single-turn generation in the model's default session. */
  async runPrompt(context: RunContext, prompt: string, options: PromptOptions): Promise<void> {
    checkText(prompt, "prompt");
    const { system } = options;
    await this.run(context, options, {
      target: async () => this.model,
      lock: this.#lock,
      // A bare string lets `generate` complete it as raw text when the
      // checkpoint has no chat template.
      input: () => {
        const user = userMessage(prompt, options);
        if (system === undefined && user.media === undefined) return prompt;
        return [...(system === undefined ? [] : [{ role: "system", content: system }]), user];
      },
    });
  }

  /** @internal Runs one generation into a stream. */
  async run(context: RunContext, options: PromptOptions, turn: Turn): Promise<void> {
    const { signal, stopped, sink } = context;
    await turn.lock.run(async () => {
      if (signal.aborted) {
        if (stopped()) return;
        throw abortError(signal);
      }
      const target = await turn.target();
      const traits = await this.#templateTraits();
      let text = "";
      let reasoning = "";
      const splitter = new ReasoningSplitter(
        {
          text: (piece) => {
            text += piece;
            sink.text(piece);
          },
          reasoning: (piece) => {
            reasoning += piece;
            sink.reasoning(piece);
          },
        },
        traits.opensReasoning(effectiveThink(options.think, options.templateKwargs)),
      );
      const generation: CompletionOptions = {
        maxTokens: options.maxTokens ?? DEFAULT_MAX_TOKENS,
        // Curated models get their model card's sampling from the model
        // itself (`recommendedSampling`).
        ...(options.temperature === undefined && hasRecommendedSampling(this.model.info())
          ? {}
          : {
              temperature:
                options.temperature ?? this.model.info().generationConfig.temperature ?? DEFAULT_TEMPERATURE,
            }),
        ...(options.seed === undefined ? {} : { seed: options.seed }),
        ...(options.stop === undefined ? {} : { stop: options.stop }),
        ...passThrough(options),
        ...templateKwargs(options, traits.thinkingSwitch),
        signal,
        onDelta: (piece) => splitter.push(piece),
      };
      try {
        await target.generate(turn.input(), generation);
      } catch (error) {
        // `stop()` ends the stream normally, with the text so far.
        if (!(stopped() && toWebslmError(error).code === "ABORTED")) throw error;
      }
      splitter.end();
      turn.onAnswer?.({ text, reasoning });
    });
  }

  /** Renders a probe conversation to see how the template handles reasoning. */
  #templateTraits(): Promise<TemplateTraits> {
    this.#traits ??= probeTemplateTraits(this.model);
    return this.#traits;
  }
}

/** Whether the model card's sampling applies to `info` (`recommendedSampling`). */
function hasRecommendedSampling(info: ModelInfo): boolean {
  const traits = { repo: info.repo, modelType: info.modelType, doSample: info.generationConfig.doSample };
  return recommendedSampling(traits) !== undefined;
}

/** Generation options the simple API passes through unchanged. */
function passThrough(options: PromptOptions): CompletionOptions {
  const keys = [
    "topK",
    "topP",
    "minP",
    "repetitionPenalty",
    "presencePenalty",
    "frequencyPenalty",
    "json",
    "schema",
    "thinkingBudget",
    "loopDetection",
    "contextShift",
    "speculative",
    "media",
  ] as const;
  const out: Record<string, unknown> = {};
  for (const key of keys) if (options[key] !== undefined) out[key] = options[key];
  return out as CompletionOptions;
}

/** A user message: `text`, with the images and video of `options`. */
function userMessage(text: string, options: PromptOptions): ChatMessage {
  const media: MediaPart[] = [
    ...(options.images ?? []).map((image): MediaPart => ({ type: "image", image })),
    ...(options.video === undefined ? [] : [{ type: "video", video: options.video } as const]),
  ];
  return media.length === 0 ? { role: "user", content: text } : { role: "user", content: text, media };
}

/** `templateKwargs`, with `think` as `enable_thinking` when the template has that switch. */
function templateKwargs(options: PromptOptions, thinkingSwitch: boolean): CompletionOptions {
  const kwargs = {
    ...options.templateKwargs,
    ...(options.think !== undefined && thinkingSwitch ? { enable_thinking: options.think } : {}),
  };
  return Object.keys(kwargs).length === 0 ? {} : { templateKwargs: kwargs };
}

/** @internal Renders a probe conversation to see how a model's template handles reasoning. */
export async function probeTemplateTraits(
  model: Pick<Model, "info" | "renderChat">,
): Promise<TemplateTraits> {
  if (!model.info().hasChatTemplate) return NO_TRAITS;
  const messages = [{ role: "user", content: "Hi" }];
  try {
    const [unset, on, off] = await Promise.all([
      model.renderChat(messages),
      model.renderChat(messages, { enable_thinking: true }),
      model.renderChat(messages, { enable_thinking: false }),
    ]);
    const opens = (prompt: string) => prompt.trimEnd().endsWith(OPEN);
    const thinkingSwitch = on !== off;
    return {
      thinkingSwitch,
      opensReasoning: (think) =>
        !thinkingSwitch || think === undefined ? opens(unset) : think ? opens(on) : opens(off),
    };
  } catch {
    return NO_TRAITS;
  }
}

function checkText(value: unknown, name: string): void {
  if (typeof value !== "string") {
    throw new WebslmError("INVALID_ARGUMENT", `${name} must be a string`);
  }
}

/** @internal The {@link Chat} implementation. */
class ChatImpl implements Chat {
  readonly system: string | undefined;
  readonly #llm: LLMImpl;
  readonly #defaults: ChatOptions["defaults"];
  readonly #lock = new Lock();
  #history: ChatMessage[];
  #session: Promise<Session> | undefined;
  #epoch = 0;
  #disposed = false;

  constructor(llm: LLMImpl, options: ChatOptions) {
    if (options.system !== undefined) checkText(options.system, "system");
    this.#llm = llm;
    this.system = options.system;
    this.#defaults = options.defaults;
    this.#history = (options.messages ?? []).map((m) =>
      m.media === undefined ? { role: m.role, content: m.content } : { role: m.role, content: m.content, media: m.media },
    );
  }

  get history(): readonly ChatMessage[] {
    return this.#history.slice();
  }

  send(content: string, options: ChatTurnOptions & { readonly withReasoning: true }): Promise<Answer>;
  send(content: string, options?: ChatTurnOptions & { readonly withReasoning?: false }): Promise<string>;
  send(content: string, options?: ChatTurnOptions): Promise<string | Answer>;
  send(content: string, options: ChatTurnOptions = {}): Promise<string | Answer> {
    return answerOf(this.stream(content, options), options.withReasoning);
  }

  stream(content: string, options: Omit<ChatTurnOptions, "withReasoning"> = {}): TextStream {
    const merged: PromptOptions = { ...this.#defaults, ...options };
    return new TextStreamImpl(async (context) => {
      checkText(content, "content");
      if (this.#disposed) throw new WebslmError("DISPOSED", "this chat was disposed");
      const epoch = this.#epoch;
      const user = userMessage(content, options);
      await this.#llm.run(context, merged, {
        target: () => this.#openSession(),
        lock: this.#lock,
        // Built when the turn starts, after the turns queued before it.
        input: () => [
          ...(this.system === undefined ? [] : [{ role: "system", content: this.system }]),
          ...this.#history,
          user,
        ],
        onAnswer: (answer) => {
          if (epoch === this.#epoch) this.#history.push(user, { role: "assistant", content: answer.text });
        },
      });
    }, merged);
  }

  reset(): void {
    this.#epoch++;
    this.#history = [];
  }

  async dispose(): Promise<void> {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#epoch++;
    const session = this.#session;
    this.#session = undefined;
    if (session !== undefined) await session.then((s) => s.dispose()).catch(() => {});
  }

  #openSession(): Promise<Session> {
    if (this.#disposed) return Promise.reject(new WebslmError("DISPOSED", "this chat was disposed"));
    if (this.#session === undefined) {
      const pending = this.#llm.model.session();
      pending.catch(() => {
        if (this.#session === pending) this.#session = undefined;
      });
      this.#session = pending;
    }
    return this.#session;
  }
}

// ---------------------------------------------------------------------------
// Entry points

/**
 * Loads a model and returns a handle with simple methods. Every argument is
 * optional: the model defaults to {@link DEFAULT_MODEL}, and the options are
 * those of {@link loadModel} (device `"auto"`, quant `"q8"`, a worker, the
 * offline cache).
 *
 * The first load downloads the checkpoint from the Hugging Face Hub into the
 * cache (OPFS in browsers, the command-line tool's cache directory in Node);
 * later loads read it from there without network.
 *
 * ```ts
 * import { load } from "webslm";
 *
 * const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct", {
 *   onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes),
 * });
 * console.log(await llm.ask("Write a haiku about the sea"));
 *
 * const chat = llm.chat({ system: "You are concise." });
 * await chat.send("My name is Ana.");
 * console.log(await chat.send("What is my name?"));
 * await llm.unload();
 * ```
 *
 * @param model A Hugging Face repository id, or a {@link ModelSource} (local files, a custom store).
 * @param options Load options; see {@link LoadModelOptions}.
 */
export async function load(
  model: string | ModelSource = DEFAULT_MODEL,
  options: LoadModelOptions = {},
): Promise<LLM> {
  return new LLMImpl(await loadModel(model, options));
}

/** Models loaded by the module-level {@link ask} and {@link stream}, by source. */
const shared = new Map<string, Promise<LLMImpl>>();
const objectIds = new WeakMap<object, number>();
let nextObjectId = 1;

/** Identifies a source: repository ids by name, `files` and `fetch` sources by identity. */
function sharedKey(source: string | ModelSource): string {
  if (typeof source === "string") return `hub:${source.trim()}`;
  if (typeof source === "object" && source !== null && "hub" in source) {
    return `hub:${source.hub.trim()}@${source.revision ?? ""}@${source.hubUrl ?? ""}@${source.file ?? ""}`;
  }
  let id = objectIds.get(source);
  if (id === undefined) {
    id = nextObjectId++;
    objectIds.set(source, id);
  }
  return `object:${id}`;
}

/** Loads a model once; concurrent and later calls with the same source share it. */
function sharedModel(source: string | ModelSource = DEFAULT_MODEL): Promise<LLMImpl> {
  const key = sharedKey(source);
  let pending = shared.get(key);
  if (pending === undefined) {
    const loading = loadModel(source).then((model) => new LLMImpl(model));
    // A failed load is retried by the next call.
    loading.catch(() => {
      if (shared.get(key) === loading) shared.delete(key);
    });
    shared.set(key, loading);
    pending = loading;
  }
  return pending;
}

/**
 * Answers a prompt with a model loaded on first use and kept for later
 * calls (see {@link unloadAll}).
 *
 * ```ts
 * import { ask } from "webslm";
 *
 * const text = await ask("Write a haiku about the sea"); // DEFAULT_MODEL
 * const fact = await ask("What is 2 + 2?", { model: "Qwen/Qwen3-0.6B", think: false });
 * const { text: answer, reasoning } = await ask("Is 97 prime?", {
 *   model: "Qwen/Qwen3-0.6B",
 *   withReasoning: true,
 * });
 * ```
 */
export function ask(prompt: string, options: SharedAskOptions & { readonly withReasoning: true }): Promise<Answer>;
export function ask(
  prompt: string,
  options?: SharedAskOptions & { readonly withReasoning?: false },
): Promise<string>;
export function ask(prompt: string, options?: SharedAskOptions): Promise<string | Answer>;
export function ask(prompt: string, options: SharedAskOptions = {}): Promise<string | Answer> {
  return answerOf(stream(prompt, options), options.withReasoning);
}

/**
 * Streams the answer to a prompt with a model loaded on first use and kept
 * for later calls (see {@link unloadAll}). The stream yields pieces of the
 * answer; `text` and `reasoning` resolve once it is complete.
 *
 * ```ts
 * import { stream } from "webslm";
 *
 * for await (const text of stream("Tell me a story")) process.stdout.write(text);
 * ```
 */
export function stream(prompt: string, options: SharedStreamOptions = {}): TextStream {
  const { model, ...rest } = options;
  return new TextStreamImpl(async (context) => {
    const llm = await sharedModel(model);
    await llm.runPrompt(context, prompt, rest);
  }, rest);
}

/**
 * Unloads every model loaded by the module-level {@link ask} and
 * {@link stream} (and by `generateImage`).
 */
export async function unloadAll(): Promise<void> {
  const pending = [...shared.values()];
  shared.clear();
  await Promise.all([
    ...pending.map((p) => p.then((llm) => llm.unload(), () => {})),
    unloadImageModels(),
  ]);
}
