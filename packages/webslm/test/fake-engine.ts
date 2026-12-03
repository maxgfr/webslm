/** A scripted engine for API tests: answers requests without WebAssembly. */

import { EngineClient, type ChannelHandlers } from "../src/client.js";
import type { Request, Response, WireGenerationResult } from "../src/protocol.js";
import type { ModelInfo } from "../src/types.js";

/** A scripted engine behind a channel: `respond` decides what each request gets. */
export function fakeEngine(
  respond: (request: Request, send: (message: Response) => void) => void,
): { client: EngineClient; sent: Request[]; handlers: () => ChannelHandlers; terminated: () => boolean } {
  const sent: Request[] = [];
  let handlers: ChannelHandlers | undefined;
  let terminated = false;
  const client = EngineClient.fromChannel((h) => {
    handlers = h;
    return {
      post: (message) => {
        sent.push(message);
        // Answer asynchronously, like a worker.
        setTimeout(() => respond(message, (m) => h.message(m)), 0);
      },
      terminate: async () => {
        terminated = true;
      },
    };
  });
  return {
    client,
    sent,
    handlers: () => {
      if (handlers === undefined) throw new Error("no channel");
      return handlers;
    },
    terminated: () => terminated,
  };
}

export const INFO: ModelInfo = {
  modelType: "llama",
  architecture: "llama",
  device: "cpu",
  runtime: "wasm",
  backend: "CPU (wasm)",
  quant: "q8_0",
  activations: "quantized",
  hiddenSize: 4,
  numLayers: 2,
  vocabSize: 8,
  contextLength: 16,
  tiesEmbeddings: true,
  hasRecurrentState: false,
  hasChatTemplate: true,
  stopTokens: [2],
  tokenizer: { vocabSize: 8, stopTokenStrings: ["</s>"] },
  generationConfig: {},
  files: [],
  fromCache: true,
  weightCache: { status: "off", bytes: 0 },
  memory: {
    weights: 1024,
    kvCache: 512,
    kvPerToken: 32,
    kvCacheType: "f32",
    scratch: 64,
    total: 1600,
    contextLength: 16,
  },
  loadTimeMs: 1,
};

export function summary(text: string, finishReason: WireGenerationResult["finishReason"]): WireGenerationResult {
  return {
    text,
    tokens: [1, 2],
    finishReason,
    promptTokens: 3,
    reusedTokens: 0,
    generatedTokens: 2,
    droppedTokens: 0,
    speculativePasses: 0,
    draftedTokens: 0,
    acceptedTokens: 0,
    length: 5,
    timeToFirstTokenMs: 1,
    tokensPerSecond: 10,
  };
}
