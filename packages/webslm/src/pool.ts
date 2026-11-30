/**
 * Starts the workers of the `threads` build's pool.
 *
 * wasm-bindgen-rayon's worker script starts copies of itself
 * (`new Worker(new URL("./workerHelpers.js", import.meta.url))`), a worker
 * that references its own module, which Turbopack cannot build (Next.js
 * hangs). `cargo xtask build-wasm` patches the script to call the function
 * {@link installPoolWorkerFactory} registers instead, which starts
 * `pool-worker.js`: no worker script starts itself, and bundlers see a plain
 * `new Worker(new URL(..., import.meta.url))`.
 */

import { importingWorkerUrl, isSecurityError } from "./runtime.js";

/** The global the patched worker script calls (see `xtask/src/wasm.rs`). */
const FACTORY = "__webslmStartPoolWorker";

let blobUrl: string | undefined;

/** Starts one pool worker. */
function startPoolWorker(): Worker {
  try {
    // Bundlers recognize this exact pattern, options included (Vite needs
    // them literal), and emit the pool worker as its own chunk.
    return new Worker(new URL("./pool-worker.js", import.meta.url), { type: "module", name: "webslm-pool" });
  } catch (error) {
    // A script from another origin (the package on a CDN): import it from a
    // same-origin worker, one blob: URL for the whole pool.
    if (!isSecurityError(error)) throw error;
    // Not `new URL(…, import.meta.url)`: bundlers would emit the file twice.
    const base = import.meta.url;
    blobUrl ??= importingWorkerUrl(new URL("./pool-worker.js", base).href);
    return new Worker(blobUrl, { type: "module", name: "webslm-pool" });
  }
}

/**
 * Lets the `threads` bindings start their pool. Call before
 * `startThreadPool`; in Node, after `installNodeWebWorker` (which provides
 * `Worker`).
 */
export function installPoolWorkerFactory(): void {
  (globalThis as Record<string, unknown>)[FACTORY] ??= startPoolWorker;
}
