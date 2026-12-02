/** Typed errors raised by webslm. */

/** Stable error codes. */
export type WebslmErrorCode =
  /** The operation was cancelled through an `AbortSignal` or `stop()`. */
  | "ABORTED"
  /** A repository, revision or file does not exist. */
  | "NOT_FOUND"
  /** The repository is gated or private: a Hugging Face token with access is needed. */
  | "UNAUTHORIZED"
  /** A network request failed or returned an unexpected status. */
  | "NETWORK"
  /** The checkpoint's architecture (or format) is not supported by this build. */
  | "UNSUPPORTED_MODEL"
  /**
   * The model cannot do what was asked: generating text with an embedding model (an encoder),
   * or `embed` on a language model.
   */
  | "UNSUPPORTED_TASK"
  /** The requested device is not available. */
  | "UNSUPPORTED_DEVICE"
  /** Malformed checkpoint files (config, safetensors header, tokenizer...). */
  | "INVALID_CHECKPOINT"
  /** A LoRA adapter that is malformed or does not fit the model. */
  | "INVALID_ADAPTER"
  /** A chat call on a checkpoint without a chat template. */
  | "NO_CHAT_TEMPLATE"
  /** The call does not fit the session state (e.g. rewinding a recurrent model). */
  | "INVALID_STATE"
  /** Bad arguments or options. */
  | "INVALID_ARGUMENT"
  /** A session is already running a call. */
  | "BUSY"
  /** The model was unloaded. */
  | "DISPOSED"
  /** Reading a checkpoint file failed. */
  | "READ_FAILED"
  /** A downloaded file does not match its expected SHA-256. */
  | "INTEGRITY"
  /** The local cache (OPFS, Cache API or directory) failed. */
  | "CACHE"
  /** The worker crashed or could not start. */
  | "WORKER"
  /**
   * The model does not fit in GPU memory, by the estimate made before loading or because the
   * device failed an allocation. `device: "auto"` falls back to the CPU instead (see `deviceNote`).
   */
  | "GPU_OUT_OF_MEMORY"
  /** The GPU device was lost (driver reset, GPU removed): load the model again. */
  | "GPU_DEVICE_LOST"
  /** Any other error the GPU device reported (validation, internal). */
  | "GPU_ERROR"
  /** Any other engine failure. */
  | "ENGINE";

const CODES: ReadonlySet<string> = new Set<WebslmErrorCode>([
  "ABORTED",
  "NOT_FOUND",
  "UNAUTHORIZED",
  "NETWORK",
  "UNSUPPORTED_MODEL",
  "UNSUPPORTED_TASK",
  "UNSUPPORTED_DEVICE",
  "INVALID_CHECKPOINT",
  "INVALID_ADAPTER",
  "NO_CHAT_TEMPLATE",
  "INVALID_STATE",
  "INVALID_ARGUMENT",
  "BUSY",
  "DISPOSED",
  "READ_FAILED",
  "INTEGRITY",
  "CACHE",
  "WORKER",
  "GPU_OUT_OF_MEMORY",
  "GPU_DEVICE_LOST",
  "GPU_ERROR",
  "ENGINE",
]);

/** Plain-data form of an error, as sent between the worker and the page. */
export interface SerializedError {
  readonly code: WebslmErrorCode;
  readonly message: string;
}

/** Every error webslm throws on purpose. Check `code` rather than `message`. */
export class WebslmError extends Error {
  override readonly name = "WebslmError";
  readonly code: WebslmErrorCode;

  constructor(code: WebslmErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.code = code;
  }

  /** Whether `error` is a {@link WebslmError}, optionally with the given code. */
  static is(error: unknown, code?: WebslmErrorCode): error is WebslmError {
    return error instanceof WebslmError && (code === undefined || error.code === code);
  }

  toJSON(): SerializedError {
    return { code: this.code, message: this.message };
  }
}

/** Whether `code` is a known error code. */
export function isErrorCode(code: unknown): code is WebslmErrorCode {
  return typeof code === "string" && CODES.has(code);
}

/**
 * Converts anything thrown (engine errors carrying a `code`, DOM exceptions,
 * plain errors) into a {@link WebslmError}.
 */
export function toWebslmError(error: unknown, fallback: WebslmErrorCode = "ENGINE"): WebslmError {
  if (error instanceof WebslmError) return error;
  if (typeof error === "object" && error !== null) {
    const { code, name, message } = error as { code?: unknown; name?: unknown; message?: unknown };
    const text = typeof message === "string" ? message : String(error);
    if (name === "AbortError") return new WebslmError("ABORTED", text || "aborted", { cause: error });
    if (name === "NotFoundError") return new WebslmError("NOT_FOUND", text, { cause: error });
    if (name === "QuotaExceededError") return new WebslmError("CACHE", text, { cause: error });
    if (isErrorCode(code)) return new WebslmError(code, text, { cause: error });
    return new WebslmError(fallback, text, { cause: error });
  }
  return new WebslmError(fallback, String(error));
}

/** Serializes an error for `postMessage`. */
export function serializeError(error: unknown): SerializedError {
  return toWebslmError(error).toJSON();
}

/** Rebuilds an error received from the worker. */
export function deserializeError(error: SerializedError): WebslmError {
  return new WebslmError(isErrorCode(error.code) ? error.code : "ENGINE", error.message);
}

/** The error to throw when `signal` is aborted. */
export function abortError(signal?: AbortSignal): WebslmError {
  const reason: unknown = signal?.reason;
  const message =
    reason instanceof Error ? reason.message : typeof reason === "string" ? reason : "aborted";
  return new WebslmError("ABORTED", message, { cause: reason });
}

/** Whether `signal` is aborted (a function, so checks are never narrowed away). */
export function isAborted(signal?: AbortSignal): boolean {
  return signal?.aborted === true;
}

/** Throws {@link abortError} when `signal` is aborted. */
export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted === true) throw abortError(signal);
}
