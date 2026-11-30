/**
 * Entry point of the dedicated module Worker that runs the engine in
 * browsers. Started by the page with
 * `new Worker(new URL("./worker.js", import.meta.url), { type: "module" })`.
 */

import { Engine } from "./engine.js";
import type { Request, Response } from "./protocol.js";

interface WorkerScope {
  postMessage(message: Response, transfer: Transferable[]): void;
  addEventListener(type: "message", listener: (event: MessageEvent<Request>) => void): void;
}

const scope = globalThis as unknown as WorkerScope;
const engine = new Engine({
  post: (message, transfer) => scope.postMessage(message, transfer ?? []),
});
scope.addEventListener("message", (event) => engine.handle(event.data));
