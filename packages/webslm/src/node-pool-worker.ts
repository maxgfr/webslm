/**
 * Entry point of the `worker_threads` workers started by
 * `node-web-worker.ts`: gives the thread the global scope of a Web Worker,
 * then runs the requested module (wasm-bindgen-rayon's worker script).
 */

import { importNode } from "./runtime.js";

interface ParentPort {
  postMessage(message: unknown): void;
  on(event: "message", listener: (value: unknown) => void): void;
  off(event: "message", listener: (value: unknown) => void): void;
}

type MessageListener = (event: { data: unknown }) => void;

const { parentPort, workerData } = await importNode<{
  parentPort: ParentPort | null;
  workerData: { url: string };
}>("worker_threads");
if (parentPort === null) throw new Error("webslm/node-pool-worker must run in a worker thread");
const port = parentPort;
const listeners = new Map<MessageListener, (value: unknown) => void>();

Object.assign(globalThis, {
  self: globalThis,
  postMessage(message: unknown) {
    port.postMessage(message);
  },
  addEventListener(type: string, listener: MessageListener) {
    if (type !== "message" || listeners.has(listener)) return;
    const wrapped = (data: unknown) => listener({ data });
    listeners.set(listener, wrapped);
    port.on("message", wrapped);
  },
  removeEventListener(type: string, listener: MessageListener) {
    const wrapped = listeners.get(listener);
    if (type !== "message" || wrapped === undefined) return;
    port.off("message", wrapped);
    listeners.delete(listener);
  },
});

await import(/* @vite-ignore */ /* webpackIgnore: true */ workerData.url);
