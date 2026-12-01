/**
 * Entry point of the workers of the `threads` build's pool (see `pool.ts`).
 * Waits for wasm-bindgen-rayon's start message, instantiates the module on
 * the shared memory it carries, and joins the pool.
 *
 * In browsers this runs in a module Worker; in Node, `node-pool-worker.js`
 * gives the worker thread the same global scope, then imports this module.
 */

interface InitMessage {
  readonly type: "wasm_bindgen_worker_init";
  readonly init: { readonly module_or_path: WebAssembly.Module; readonly memory: WebAssembly.Memory };
  readonly receiver: number;
}

interface PoolWorkerScope {
  postMessage(message: unknown): void;
  addEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
  removeEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
}

const scope = globalThis as unknown as PoolWorkerScope;

function isInit(data: unknown): data is InitMessage {
  return (data as { type?: unknown } | null)?.type === "wasm_bindgen_worker_init";
}

/** The part of the `threads` bindings a pool worker uses. */
interface ThreadsBindings {
  default(init: InitMessage["init"]): Promise<unknown>;
  wbg_rayon_start_worker(receiver: number): void;
}

async function join({ init, receiver }: InitMessage): Promise<void> {
  // Typed by hand: the `threads` build may be missing when the package is
  // built from source (the pool only starts once it loaded).
  // @ts-ignore: present once built (or as a placeholder).
  const bindings = (await import("../wasm/threads/webslm_wasm.js")) as ThreadsBindings;
  await bindings.default(init);
  scope.postMessage({ type: "wasm_bindgen_worker_ready" });
  // Runs the pool's work loop; returns only when the pool shuts down.
  bindings.wbg_rayon_start_worker(receiver);
}

function onMessage(event: { data: unknown }): void {
  if (!isInit(event.data)) return;
  scope.removeEventListener("message", onMessage);
  void join(event.data);
}

scope.addEventListener("message", onMessage);
