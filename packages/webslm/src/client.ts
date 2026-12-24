/**
 * The page side of the worker protocol: starts the engine (module Worker,
 * `worker_threads`, or in-thread), sends requests and routes answers.
 */

import { WebslmError, abortError, deserializeError, serializeError } from "./errors.js";
import type { Request, Response } from "./protocol.js";
import { importingWorkerUrl, importNode, isNode, isSecurityError } from "./runtime.js";
import type { TrainStep } from "./train.js";
import type { FetchFile, LoadProgress } from "./types.js";

export type RequestBody = Request extends infer R ? (R extends Request ? Omit<R, "id"> : never) : never;

/** A bidirectional message channel to an engine. */
export interface Channel {
  post(message: Request, transfer?: Transferable[]): void;
  /** Stops the engine. */
  terminate(): Promise<void>;
  /**
   * Called when the first request starts and when the last one ends. A Node
   * worker only keeps the process alive while requests are pending, so a
   * script that never unloads its model still exits.
   */
  setBusy?(busy: boolean): void;
}

export interface ChannelHandlers {
  message(message: Response): void;
  /** The engine died: every pending request fails with `error`. */
  fatal(error: WebslmError): void;
}

/** Hooks of one request. */
export interface RequestHooks {
  readonly onProgress?: (progress: LoadProgress) => void;
  readonly onDelta?: (delta: Extract<Response, { type: "delta" }>) => void;
  /** Progress of the prompt of a generation. */
  readonly onPrefill?: (done: number, total: number) => void;
  /** Serves reads of a `fetch` model source. */
  readonly onRead?: FetchFile;
  /** Serves reads of a `fetch` LoRA adapter source. */
  readonly onAdapterRead?: FetchFile;
  /** Serves reads of a `fetch` image decoder source. */
  readonly onDecoderRead?: FetchFile;
  /** Progress of an image generation. */
  readonly onImageProgress?: (progress: Extract<Response, { type: "imageProgress" }>) => void;
  /** A training step done. */
  readonly onTrainStep?: (step: TrainStep) => void;
  readonly signal?: AbortSignal;
  readonly transfer?: Transferable[];
  /**
   * Send the request, followed by its abort, even when `signal` is already
   * aborted: the engine then answers as for any stopped generation.
   */
  readonly sendAborted?: boolean;
}

interface Pending {
  readonly resolve: (value: unknown) => void;
  readonly reject: (error: WebslmError) => void;
  readonly hooks: RequestHooks;
}

/** Sends requests to an engine and matches the answers. */
export class EngineClient {
  readonly #channel: Channel;
  readonly #pending = new Map<number, Pending>();
  #nextId = 1;
  #dead: WebslmError | undefined;

  private constructor(start: (handlers: ChannelHandlers) => Channel) {
    this.#channel = start({
      message: (message) => this.#receive(message),
      fatal: (error) => this.#fail(error),
    });
  }

  /** Starts an engine: a worker unless `worker` is `false`. */
  static async start(options: { worker?: boolean } = {}): Promise<EngineClient> {
    const factory =
      options.worker === false
        ? await inThreadChannel()
        : isNode()
          ? await nodeWorkerChannel()
          : browserWorkerChannel();
    return new EngineClient(factory);
  }

  /** @internal Wraps a custom channel (tests, custom transports). */
  static fromChannel(start: (handlers: ChannelHandlers) => Channel): EngineClient {
    return new EngineClient(start);
  }

  /** Sends a request; resolves with its result. */
  request<T>(body: RequestBody, hooks: RequestHooks = {}): Promise<T> {
    if (this.#dead !== undefined) return Promise.reject(this.#dead);
    const { signal } = hooks;
    const aborted = signal?.aborted === true;
    if (aborted && hooks.sendAborted !== true) return Promise.reject(abortError(signal));
    const id = this.#nextId++;
    return new Promise<T>((resolve, reject) => {
      const onAbort = () => this.abort(id);
      signal?.addEventListener("abort", onAbort, { once: true });
      this.#pending.set(id, {
        resolve: (value) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(value as T);
        },
        reject: (error) => {
          signal?.removeEventListener("abort", onAbort);
          reject(error);
        },
        hooks,
      });
      if (this.#pending.size === 1) this.#channel.setBusy?.(true);
      try {
        this.#channel.post({ ...body, id } as Request, hooks.transfer);
      } catch (error) {
        // Never sent (a value that cannot be cloned): nothing will answer.
        signal?.removeEventListener("abort", onAbort);
        this.#settled(id);
        throw error;
      }
      if (aborted) this.abort(id);
    });
  }

  /** Asks the engine to cancel request `id`. */
  abort(id: number): void {
    if (this.#dead === undefined) this.#channel.post({ type: "abort", id: 0, target: id });
  }

  async terminate(): Promise<void> {
    this.#fail(new WebslmError("DISPOSED", "the model was unloaded"));
    await this.#channel.terminate();
  }

  #receive(message: Response): void {
    const pending = this.#pending.get(message.id);
    if (pending === undefined) return;
    switch (message.type) {
      case "result":
        this.#settled(message.id);
        pending.resolve(message.value);
        break;
      case "error":
        this.#settled(message.id);
        pending.reject(deserializeError(message.error));
        break;
      case "progress":
        pending.hooks.onProgress?.(message.progress);
        break;
      case "delta":
        pending.hooks.onDelta?.(message);
        break;
      case "prefill":
        pending.hooks.onPrefill?.(message.done, message.total);
        break;
      case "imageProgress":
        pending.hooks.onImageProgress?.(message);
        break;
      case "trainStep":
        pending.hooks.onTrainStep?.(message.step);
        break;
      case "read":
        void this.#serveRead(
          message.target === "adapter"
            ? pending.hooks.onAdapterRead
            : message.target === "decoder"
              ? pending.hooks.onDecoderRead
              : pending.hooks.onRead,
          message,
        );
        break;
    }
  }

  async #serveRead(fetchFile: FetchFile | undefined, message: Extract<Response, { type: "read" }>) {
    const reply = (body: { bytes?: Uint8Array | null; error?: ReturnType<typeof serializeError> }) => {
      const transfer =
        body.bytes instanceof Uint8Array && body.bytes.buffer instanceof ArrayBuffer
          ? [body.bytes.buffer]
          : undefined;
      if (this.#dead === undefined) {
        this.#channel.post({ type: "readResult", id: 0, readId: message.readId, ...body }, transfer);
      }
    };
    try {
      if (fetchFile === undefined) throw new WebslmError("ENGINE", "no source to read from");
      const range =
        message.start === undefined || message.end === undefined
          ? undefined
          : ([message.start, message.end] as const);
      const result = await fetchFile(message.path, range);
      if (result === null || result === undefined) {
        reply({ bytes: null });
        return;
      }
      // Copy so transferring never detaches the caller's own buffer.
      // (Not `slice()`: a Node Buffer's shares its memory.)
      const bytes = result instanceof Uint8Array ? new Uint8Array(result) : new Uint8Array(result.slice(0));
      reply({ bytes });
    } catch (error) {
      reply({ error: serializeError(error) });
    }
  }

  #settled(id: number): void {
    this.#pending.delete(id);
    if (this.#pending.size === 0) this.#channel.setBusy?.(false);
  }

  #fail(error: WebslmError): void {
    this.#dead ??= error;
    const pending = [...this.#pending.values()];
    this.#pending.clear();
    if (pending.length > 0) this.#channel.setBusy?.(false);
    for (const p of pending) p.reject(error);
  }
}

// ---------------------------------------------------------------------------
// Channels

/** @internal The module Worker of browsers (exported for tests). */
export function browserWorkerChannel(): (handlers: ChannelHandlers) => Channel {
  return (handlers) => {
    let worker: Worker;
    let blobUrl: string | undefined;
    try {
      try {
        // Bundlers recognize this exact pattern and emit the worker as its own chunk.
        worker = new Worker(new URL("./worker.js", import.meta.url), {
          type: "module",
          name: "webslm",
        });
      } catch (error) {
        // Browsers refuse worker scripts from another origin, as when the
        // package is imported from a CDN: start a same-origin worker that
        // imports the script instead.
        if (!isSecurityError(error)) throw error;
        // Not `new URL(…, import.meta.url)`: bundlers would emit the file twice.
        const base = import.meta.url;
        blobUrl = importingWorkerUrl(new URL("./worker.js", base).href);
        worker = new Worker(blobUrl, { type: "module", name: "webslm" });
      }
    } catch (error) {
      throw new WebslmError("WORKER", `cannot start the webslm worker: ${String(error)}`, {
        cause: error,
      });
    }
    worker.addEventListener("message", (event: MessageEvent<Response>) => handlers.message(event.data));
    worker.addEventListener("error", (event: ErrorEvent) => {
      event.preventDefault();
      handlers.fatal(new WebslmError("WORKER", `the webslm worker failed: ${event.message || "unknown error"}`));
    });
    worker.addEventListener("messageerror", () => {
      handlers.fatal(new WebslmError("WORKER", "a message to the webslm worker could not be decoded"));
    });
    return {
      post: (message, transfer) => worker.postMessage(message, transfer ?? []),
      terminate: async () => {
        worker.terminate();
        if (blobUrl !== undefined) URL.revokeObjectURL(blobUrl);
      },
    };
  };
}

interface NodeWorker {
  postMessage(message: unknown, transfer?: readonly Transferable[]): void;
  on(event: "message", listener: (message: Response) => void): void;
  on(event: "error", listener: (error: Error) => void): void;
  on(event: "exit", listener: (code: number) => void): void;
  terminate(): Promise<number>;
  ref(): void;
  unref(): void;
}

/** @internal Appended to errors of a Node worker that fails to start. */
export const NODE_WORKER_HINT =
  "webslm must run from its own files in node_modules: if a bundler builds it into a server bundle, " +
  'mark it external (Next.js: `serverExternalPackages: ["webslm"]` in next.config)';

async function nodeWorkerChannel(): Promise<(handlers: ChannelHandlers) => Channel> {
  const { Worker } = await importNode<{ Worker: new (url: URL) => NodeWorker }>("worker_threads");
  return (handlers) => {
    // Not written as `new URL(…, import.meta.url)` so browser bundlers do not
    // emit the Node worker as an asset.
    const base = import.meta.url;
    const worker = new Worker(new URL("./node-worker.js", base));
    // Idle until the first request (see `Channel.setBusy`).
    worker.unref();
    let terminated = false;
    let answered = false;
    worker.on("message", (message) => {
      answered = true;
      handlers.message(message);
    });
    worker.on("error", (error) => {
      // Failing before any answer means the worker's modules did not load,
      // typically because a bundler copied webslm into a server bundle.
      const hint = answered ? "" : ` (${NODE_WORKER_HINT})`;
      handlers.fatal(
        new WebslmError("WORKER", `the webslm worker failed: ${error.message}${hint}`, { cause: error }),
      );
    });
    worker.on("exit", (code) => {
      if (!terminated) handlers.fatal(new WebslmError("WORKER", `the webslm worker exited with code ${code}`));
    });
    return {
      post: (message, transfer) => worker.postMessage(message, transfer),
      terminate: async () => {
        terminated = true;
        await worker.terminate();
      },
      setBusy: (busy) => {
        if (terminated) return;
        if (busy) worker.ref();
        else worker.unref();
      },
    };
  };
}

/** Engines run in-thread share one WebAssembly instance (and its models). */
async function inThreadChannel(): Promise<(handlers: ChannelHandlers) => Channel> {
  const { Engine } = await import("./engine.js");
  return (handlers) => {
    let closed = false;
    const engine = new Engine({
      post: (message) => {
        // Deliver asynchronously, as a worker would.
        if (!closed) queueMicrotask(() => handlers.message(message));
      },
    });
    return {
      post: (message) => {
        if (!closed) queueMicrotask(() => engine.handle(message));
      },
      terminate: async () => {
        // Models were freed by their `unload` request.
        closed = true;
      },
    };
  };
}
