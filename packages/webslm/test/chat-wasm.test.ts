/**
 * Multi-turn chat through the WebAssembly engine in Node, against
 * `transformers` (`fixtures/golden/chat_greedy.json`): a system prompt and
 * three user turns, each answered with greedy decoding, the answer becoming
 * the history of the next turn, the way `useChat` and chat UIs call the
 * stateless `model.chat(messages)` with the whole conversation. Every
 * answer must be the reference's tokens, and each turn must reuse the
 * cache of the previous one instead of prefilling the conversation again.
 *
 * Runs SmolLM2-135M-Instruct (float32) when the wasm build and the
 * checkpoint are there; `WEBSLM_CHAT_MODELS=smollm2_360m,lfm2` adds other
 * models of the fixture (Qwen3 and Qwen3.5 in float32 do not fit in wasm32
 * memory: the native test `crates/webslm-models/tests/chat.rs` covers
 * them).
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { ChatMessage } from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));
const fixture = JSON.parse(
  readFileSync(fileURLToPath(new URL("fixtures/golden/chat_greedy.json", root)), "utf8"),
) as {
  models: Record<
    string,
    {
      dir: string;
      system: string;
      template_kwargs: Record<string, unknown>;
      max_tokens: number;
      stop_ids: number[];
      turns: { user: string; prompt_ids: number[]; generated_ids: number[]; margins: number[]; answer: string }[];
    }
  >;
};
const MODELS = ["smollm2", ...(process.env["WEBSLM_CHAT_MODELS"] ?? "").split(",").filter((m) => m !== "")];

/** A reference margin under which f32 sum-order differences may flip the greedy choice. */
const TIE_MARGIN = 2e-3;

function checkpointFiles(dir: string): Record<string, Uint8Array> | undefined {
  const path = fileURLToPath(new URL(`fixtures/cache/${dir}/`, root));
  if (!existsSync(`${path}config.json`)) return undefined;
  const names = readdirSync(path).filter((name) => !name.startsWith("."));
  return Object.fromEntries(names.map((name) => [name, new Uint8Array(readFileSync(path + name))]));
}

describe.skipIf(!existsSync(wasmFile))("multi-turn chat in wasm", () => {
  for (const key of MODELS) {
    const conversation = fixture.models[key];
    const files = conversation === undefined ? undefined : checkpointFiles(conversation.dir);
    it.skipIf(files === undefined)(`${key}: greedy answers equal transformers, and turns reuse the cache`, async () => {
      const conv = conversation!;
      const { createEngine, loadModel } = await import("../src/index.js");
      const engine = await createEngine({ worker: false });
      const model = await loadModel({ files: files! }, { quant: "f32", engine, contextLength: 1024 });
      try {
        const messages: ChatMessage[] = [{ role: "system", content: conv.system }];
        let previousPrompt = 0;
        for (const [index, turn] of conv.turns.entries()) {
          messages.push({ role: "user", content: turn.user });
          const result = await model.chat(messages, {
            temperature: 0,
            maxTokens: conv.max_tokens,
            templateKwargs: conv.template_kwargs,
          }).result;
          expect(result.promptTokens, `turn ${index}: prompt tokens`).toBe(turn.prompt_ids.length);
          const matching = result.tokens.findIndex((t, i) => t !== turn.generated_ids[i]);
          if (matching === -1) {
            expect(result.tokens, `turn ${index}`).toEqual(turn.generated_ids);
            expect(result.text.trimEnd()).toBe(turn.answer.trimEnd());
          } else {
            expect(turn.margins[matching] ?? Infinity, `turn ${index}: diverges at ${matching}`).toBeLessThan(
              TIE_MARGIN,
            );
          }
          if (index > 0) {
            // The previous prompt is served from the cache (all of it, up to
            // the generation prompt a template renders differently).
            expect(result.reusedTokens, `turn ${index}: reused`).toBeGreaterThanOrEqual(previousPrompt - 8);
          }
          console.log(
            `${key} turn ${index}: ${result.promptTokens} prompt tokens, ${result.reusedTokens} reused, ` +
              `${result.generatedTokens} generated: ${JSON.stringify(result.text)}`,
          );
          previousPrompt = result.promptTokens;
          messages.push({ role: "assistant", content: turn.answer });
        }
      } finally {
        await model.unload();
        await engine.terminate();
      }
    }, 300_000);
  }
});
