/**
 * A minimal Web `Worker` for Node, on `worker_threads`, so the `threads`
 * wasm flavour can start its pool there: `pool.ts` starts
 * `new Worker(poolWorkerUrl, { type: "module" })` and wasm-bindgen-rayon talks
 * to it with `postMessage` and `message` events only.
 *
 * Each worker runs `node-pool-worker.js`, which gives the thread a
 * worker-like global scope (`self`, `postMessage`, `addEventListener`) and
 * then imports the requested script. Pool workers are `unref`ed: they never
 * keep a Node process alive.
 */

import { importNode } from "./runtime.js";

interface NodeWorker {
  postMessage(message: unknown): void;
  on(event: "message" | "error", listener: (value: unknown) => void): void;
  off(event: "message", listener: (value: unknown) => void): void;
  unref(): void;
  terminate(): Promise<number>;
}

interface WorkerThreads {
  Worker: new (url: URL, options: { workerData: unknown }) => NodeWorker;
}

type MessageListener = (event: { data: unknown }) => void;

/** The script each pool worker starts with. */
const BOOTSTRAP = "./node-pool-worker.js";

/**
 * Where {@link BOOTSTRAP} lives. Not written as `new URL(…, import.meta.url)`:
 * browser bundlers would try to resolve this Node-only file as an asset.
 */
function bootstrapUrl(): URL {
  const base = import.meta.url;
  return new URL(BOOTSTRAP, base);
}

/**
 * Whether pool workers can start: the compiled bootstrap script sits next to
 * this module (not the case when running from TypeScript sources).
 */
export async function nodePoolAvailable(): Promise<boolean> {
  const fs = await importNode<{ access(path: URL): Promise<void> }>("fs/promises");
  try {
    await fs.access(bootstrapUrl());
    return true;
  } catch {
    return false;
  }
}

/**
 * Defines `globalThis.Worker` in Node, unless one exists already. Also gives
 * the calling thread the bits of a worker scope that wasm-bindgen-rayon's
 * script touches when it is imported (`self`, `addEventListener`): it waits
 * there for a start message that only pool workers receive.
 */
export async function installNodeWebWorker(): Promise<void> {
  const scope = globalThis as {
    Worker?: unknown;
    self?: unknown;
    addEventListener?: unknown;
    removeEventListener?: unknown;
  };
  scope.self ??= globalThis;
  scope.addEventListener ??= () => {};
  scope.removeEventListener ??= () => {};
  if (typeof scope.Worker === "function") return;
  const { Worker } = await importNode<WorkerThreads>("worker_threads");
  const bootstrap = bootstrapUrl();

  class NodeWebWorker {
    readonly #worker: NodeWorker;
    readonly #listeners = new Map<MessageListener, (value: unknown) => void>();

    constructor(url: URL | string) {
      this.#worker = new Worker(bootstrap, { workerData: { url: String(url) } });
      this.#worker.on("error", (error) => {
        console.error("webslm: a thread pool worker failed", error);
      });
      this.#worker.unref();
    }

    postMessage(message: unknown): void {
      this.#worker.postMessage(message);
    }

    addEventListener(type: string, listener: MessageListener): void {
      if (type !== "message" || this.#listeners.has(listener)) return;
      const wrapped = (data: unknown) => listener({ data });
      this.#listeners.set(listener, wrapped);
      this.#worker.on("message", wrapped);
    }

    removeEventListener(type: string, listener: MessageListener): void {
      const wrapped = this.#listeners.get(listener);
      if (type !== "message" || wrapped === undefined) return;
      this.#worker.off("message", wrapped);
      this.#listeners.delete(listener);
    }

    terminate(): void {
      void this.#worker.terminate();
    }
  }

  scope.Worker = NodeWebWorker;
}
