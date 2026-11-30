/** Entry point of the `worker_threads` worker that runs the engine in Node. */

import { Engine } from "./engine.js";
import type { Request, Response } from "./protocol.js";
import { importNode } from "./runtime.js";

interface ParentPort {
  postMessage(message: Response, transfer?: readonly Transferable[]): void;
  on(event: "message", listener: (message: Request) => void): void;
}

const { parentPort } = await importNode<{ parentPort: ParentPort | null }>("worker_threads");
if (parentPort === null) throw new Error("webslm/node-worker must run in a worker thread");
const port = parentPort;
const engine = new Engine({ post: (message, transfer) => port.postMessage(message, transfer) });
port.on("message", (message) => engine.handle(message));
