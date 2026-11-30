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
