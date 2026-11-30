/** Lazy, shared model loads for the AI SDK provider. */

import type { Model } from "../models.js";
import { Lock, probeTemplateTraits, type TemplateTraits } from "../simple.js";
import type { LoadModelOptions, LoadProgress } from "../types.js";

/**
 * What loads models: `webslm` itself by default. Pass the module
 * (`import * as webslm from "webslm"`) or any object with a compatible
 * `loadModel`, for instance to count or cache loads yourself.
 */
export interface WebslmEngine {
  loadModel(source: string, options: LoadModelOptions): Promise<Model>;
}

/** Options of a load that decide which engine instance a model gets (not callbacks). */
export type WebslmLoadOptions = Omit<LoadModelOptions, "signal" | "onProgress">;

/** A model ready for generations: calls run one at a time, in order. */
export interface LoadedModel {
  readonly model: Model;
  readonly lock: Lock;
  readonly traits: Promise<TemplateTraits>;
}

type ProgressListener = (progress: LoadProgress) => void;

interface PendingLoad {
  readonly promise: Promise<LoadedModel>;
  readonly controller: AbortController;
  waiters: number;
}

/** The reason of an aborted signal, as an `AbortError` when it is not an error already. */
export function abortReason(signal: AbortSignal): Error {
  const reason: unknown = signal.reason;
  if (reason instanceof Error) return reason;
  const message = typeof reason === "string" ? reason : "This operation was aborted";
  return new DOMException(message, "AbortError");
}

/** `promise`, or a rejection with the signal's reason as soon as it aborts. */
export function raceAbort<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (signal === undefined) return promise;
  if (signal.aborted) return Promise.reject(abortReason(signal));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortReason(signal));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(error);
      },
    );
  });
}

/**
 * One model of a provider: loaded on first use and shared by every
 * language model with the same id and load options. A load that every
 * waiting caller gave up on (their signals aborted) is cancelled.
 */
export class ModelSlot {
  readonly #engine: WebslmEngine;
  readonly #modelId: string;
  readonly #options: WebslmLoadOptions;
  readonly #listeners = new Set<ProgressListener>();
  #loaded: LoadedModel | undefined;
  #pending: PendingLoad | undefined;

  constructor(engine: WebslmEngine, modelId: string, options: WebslmLoadOptions) {
    this.#engine = engine;
    this.#modelId = modelId;
    this.#options = options;
  }

  /** The loaded model, if it is loaded. */
  get loaded(): LoadedModel | undefined {
    return this.#loaded;
  }

  /** Loads the model, or waits for the load in progress, reporting its progress to `listeners`. */
  async acquire(
    signal: AbortSignal | undefined,
    listeners: readonly (ProgressListener | undefined)[] = [],
  ): Promise<LoadedModel> {
    if (this.#loaded !== undefined) return this.#loaded;
    if (signal?.aborted === true) throw abortReason(signal);
    const own = listeners.filter((l): l is ProgressListener => l !== undefined);
    for (const listener of own) this.#listeners.add(listener);
    const pending = (this.#pending ??= this.#start());
    pending.waiters++;
    try {
      return await raceAbort(pending.promise, signal);
    } finally {
      pending.waiters--;
      for (const listener of own) this.#listeners.delete(listener);
      // Nobody waits for this load any more: stop downloading.
      if (pending.waiters === 0 && this.#pending === pending && this.#loaded === undefined) {
        this.#pending = undefined;
        pending.controller.abort();
      }
    }
  }

  #start(): PendingLoad {
    const controller = new AbortController();
    let loading: Promise<Model>;
    try {
      loading = this.#engine.loadModel(this.#modelId, {
        ...this.#options,
        signal: controller.signal,
        onProgress: (progress) => {
          for (const listener of this.#listeners) {
            try {
              listener(progress);
            } catch {
              // A failing progress callback must not fail the load others wait for.
            }
          }
        },
      });
    } catch (error) {
      loading = Promise.reject(error);
    }
    const entry: PendingLoad = {
      controller,
      waiters: 0,
      promise: loading.then(
        (model): LoadedModel => {
          if (this.#pending !== entry) {
            // Cancelled after it finished: nobody holds it.
            void model.unload().catch(() => {});
            throw new DOMException("This operation was aborted", "AbortError");
          }
          this.#pending = undefined;
          const loaded = { model, lock: new Lock(), traits: probeTemplateTraits(model) };
          this.#loaded = loaded;
          return loaded;
        },
        (error: unknown) => {
          if (this.#pending === entry) this.#pending = undefined;
          throw error;
        },
      ),
    };
    // Callers see the error through `acquire`.
    entry.promise.catch(() => {});
    return entry;
  }

  /** Frees the model (after the generation in progress) or cancels its load. */
  async unload(): Promise<void> {
    const pending = this.#pending;
    if (pending !== undefined) {
      this.#pending = undefined;
      pending.controller.abort();
    }
    const loaded = this.#loaded;
    this.#loaded = undefined;
    if (loaded !== undefined) await loaded.lock.run(() => loaded.model.unload());
  }
}

/** Every field of {@link WebslmLoadOptions}. */
/**
 * The load options among a model's settings: every setting but the call
 * defaults (`omit`) and the callbacks, so that load options added to
 * `loadModel` later pass through too.
 */
export function pickLoadOptions(settings: object, omit: readonly string[]): WebslmLoadOptions {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(settings) as [string, unknown][]) {
    if (value === undefined || omit.includes(key) || key === "signal" || key === "onProgress") continue;
    out[key] = value;
  }
  return out as WebslmLoadOptions;
}

const objectIds = new WeakMap<object, number>();
let nextObjectId = 1;

/**
 * A key naming a model and the load options that make it a distinct engine
 * instance: plain values by value, objects (a LoRA adapter's files, say) by
 * identity.
 */
export function slotKey(modelId: string, options: WebslmLoadOptions): string {
  const entries = Object.entries(options)
    .filter(([, value]) => value !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([key, value]) => {
      if (typeof value !== "object" || value === null) return [key, value];
      let id = objectIds.get(value);
      if (id === undefined) {
        id = nextObjectId++;
        objectIds.set(value, id);
      }
      return [key, `#${id}`];
    });
  return JSON.stringify([modelId.trim(), entries]);
}
