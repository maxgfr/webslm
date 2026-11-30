/** Environment helpers shared by the page and the worker. */

/** Whether the code runs in Node.js (or a Node worker thread). */
export function isNode(): boolean {
  const process = (globalThis as { process?: { versions?: { node?: string } } }).process;
  return typeof process?.versions?.node === "string";
}

/**
 * Imports a Node built-in module without letting bundlers see the specifier,
 * so browser builds never try to resolve `node:*`.
 */
export function importNode<T>(name: string): Promise<T> {
  const specifier = `node:${name}`;
  return import(/* @vite-ignore */ /* webpackIgnore: true */ specifier) as Promise<T>;
}

/** Whether `error` is the `SecurityError` browsers throw for a cross-origin worker script. */
export function isSecurityError(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { name?: unknown }).name === "SecurityError";
}

/**
 * A `blob:` URL (same origin as the page) of a module worker that imports
 * `script`. Browsers refuse worker scripts from another origin, as when the
 * package is imported from a CDN; a same-origin worker may still import them
 * (with CORS).
 */
export function importingWorkerUrl(script: string): string {
  const source = `import ${JSON.stringify(script)};\n`;
  return URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
}

/** Resolves after pending messages and events had a chance to run (a macrotask). */
export function yieldToEventLoop(): Promise<void> {
  const setImmediate = (globalThis as { setImmediate?: (fn: () => void) => unknown })
    .setImmediate;
  if (typeof setImmediate === "function") {
    return new Promise((resolve) => {
      setImmediate(resolve);
    });
  }
  if (typeof MessageChannel === "function") {
    return new Promise((resolve) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = () => {
        channel.port1.close();
        resolve();
      };
      channel.port2.postMessage(null);
    });
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** Current time in milliseconds, with sub-millisecond precision where available. */
export function now(): number {
  return typeof performance === "undefined" ? Date.now() : performance.now();
}
