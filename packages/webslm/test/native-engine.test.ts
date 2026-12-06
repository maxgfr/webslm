/**
 * The native engine (the Node-API addon) against the WebAssembly engine and
 * the `transformers` goldens: SmolLM2-135M-Instruct served by a local
 * stand-in for the Hub, downloaded into a temporary cache, then loaded by
 * the addon from that directory.
 *
 * Runs when the addon is built (`cargo xtask build-native --release` writes
 * `target/native/<platform>/webslm.node`, or set `WEBSLM_NATIVE_PATH`) and the checkpoint is in `fixtures/cache/`. On
 * macOS it also runs the model on Metal.
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import type { Model } from "../src/index.js";
import { serveCheckpoint, type HubServer } from "./hub-server.js";

const root = new URL("../../../", import.meta.url);
const REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const SHA = "0123456789abcdef0123456789abcdef01234567";
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const adapterDir = fileURLToPath(new URL("fixtures/cache/adapters/smollm2-lora-attention/", root));
const golden = fileURLToPath(new URL("fixtures/golden/smollm2.json", root));
const wasmFile = fileURLToPath(new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root));

/** The addon built for this machine (`target/native/<platform>/webslm.node`), if any. */
function builtAddon(): string | undefined {
  const explicit = process.env["WEBSLM_NATIVE_PATH"];
  if (explicit !== undefined && explicit !== "") return existsSync(explicit) ? explicit : undefined;
  const dir = fileURLToPath(new URL("target/native/", root));
  if (!existsSync(dir)) return undefined;
  for (const platform of readdirSync(dir)) {
    const file = join(dir, platform, "webslm.node");
    if (existsSync(file) && platform.startsWith(`${process.platform}-${process.arch}`)) return file;
  }
  return undefined;
}

const addon = builtAddon();
const ready = addon !== undefined && existsSync(`${checkpoint}model.safetensors`);
if (!ready) {
  console.warn(
    "SKIPPED native engine test: build the addon (`cargo xtask build-native --release`) and download the checkpoint (`cargo xtask fixtures --models smollm2 --download-only`)",
  );
}

const decisionCheckpoint = fileURLToPath(new URL("fixtures/cache/mgoeckel__oscar-1-17m/", root));
describe.skipIf(addon === undefined || !existsSync(decisionCheckpoint + "model.safetensors"))("decision head in native Node", () => {
  it("downloads the split layout and matches PyTorch", async () => {
    process.env["WEBSLM_NATIVE_PATH"] = addon;
    const hub = await serveCheckpoint(decisionCheckpoint, "mgoeckel/oscar-1-17m", SHA);
    const cacheDir = await mkdtemp(join(tmpdir(), "webslm-decision-native-"));
    try {
      const api = await import("../src/index.js");
      const model = await api.loadModel({ hub: "mgoeckel/oscar-1-17m", revision: SHA, hubUrl: hub.url },
        { backend: "native", quant: "f32", device: "cpu", cacheDir, worker: false });
      try {
        const golden = JSON.parse(readFileSync(new URL("fixtures/golden/decision_oscar.json", root), "utf8")) as
          import("../src/types.js").DecisionRequest & { probabilities: number[][] };
        const result = await model.decide({ state: golden.state, questions: golden.questions });
        expect(model.info()).toMatchObject({ runtime: "native", decision: { kind: "head" } });
        for (let i = 0; i < result.length; i++) {
          expect(result[i]?.probs).toBeInstanceOf(Float32Array);
          for (let j = 0; j < golden.probabilities[i]!.length; j++) {
            expect(Math.abs(result[i]!.probs[j]! - golden.probabilities[i]![j]!)).toBeLessThan(1e-4);
          }
        }
      } finally {
        await model.unload();
      }
    } finally {
      await hub.close();
      await rm(cacheDir, { recursive: true, force: true });
    }
  }, 120_000);
});

interface GoldenCase {
  name: string;
  messages: { role: string; content: string }[] | null;
  prompt: string;
  input_ids: number[];
  greedy_ids: number[];
}

function chatCase(): GoldenCase {
  const cases = (JSON.parse(readFileSync(golden, "utf8")) as { cases: GoldenCase[] }).cases;
  const found = cases.find((c) => c.name === "chat");
  if (found === undefined) throw new Error("no chat case in the golden file");
  return found;
}

async function greedyTokens(model: Model, messages: GoldenCase["messages"], maxTokens = 32): Promise<number[]> {
  const stream = model.chat(messages ?? [], { maxTokens, temperature: 0, ignoreStopTokens: true });
  let text = "";
  for await (const delta of stream) text += delta;
  const result = await stream.result;
  expect(result.text).toBe(text);
  return [...result.tokens];
}

function commonPrefix(a: readonly number[], b: readonly number[]): number {
  let n = 0;
  while (n < a.length && n < b.length && a[n] === b[n]) n++;
  return n;
}

describe.skipIf(!ready)("SmolLM2-135M on the native engine (Node)", () => {
  const g = ready ? chatCase() : undefined;
  let hub: HubServer;
  let cacheDir: string;
  let api: typeof import("../src/index.js");

  beforeAll(async () => {
    process.env["WEBSLM_NATIVE_PATH"] = addon;
    hub = await serveCheckpoint(checkpoint, REPO, SHA);
    cacheDir = await mkdtemp(join(tmpdir(), "webslm-native-test-"));
    api = await import("../src/index.js");
  }, 60_000);

  afterAll(async () => {
    await hub?.close();
    if (cacheDir !== undefined) await rm(cacheDir, { recursive: true, force: true });
  });

  const load = (options: Parameters<typeof api.loadModel>[1] = {}) =>
    api.loadModel({ hub: REPO, revision: SHA, hubUrl: hub.url }, { cacheDir, worker: false, ...options });

  it("matches the 32 golden greedy tokens in f32 on the CPU, and the session calls work", async () => {
    const model = await load({ backend: "native", device: "cpu", quant: "f32" });
    try {
      const info = model.info();
      expect(info).toMatchObject({ runtime: "native", device: "cpu", quant: "f32", numLayers: 30 });
      expect(info.backend).toMatch(/^CPU \(native, [\w-]+, \d+ threads?\)$/);
      expect(info.cpu?.flavour).toBe("native");
      expect(info.weightCache.status).toBe("off");
      expect(await model.renderChat(g!.messages ?? [])).toBe(g!.prompt);
      expect(Array.from(await model.tokenize(g!.prompt))).toEqual(g!.input_ids);
      expect(await greedyTokens(model, g!.messages)).toEqual(g!.greedy_ids);

      const decisions = await model.decide({
        state: "A cat purrs.",
        questions: [{ type: "choice", question: "Which animal?", options: ["cat", "dog"] }],
      }, { mode: "lm-scoring" });
      expect(decisions[0]?.probs).toBeInstanceOf(Float32Array);
      expect(decisions[0]?.calibrated).toBe(false);
      expect([...decisions[0]!.probs].reduce((a, b) => a + b)).toBeCloseTo(1);
      const session = await model.session();
      const scored = await session.score(g!.input_ids, { logits: "all", hiddenStates: [0, 30] });
      expect(scored.positions).toBe(g!.input_ids.length);
      expect(scored.logits?.length).toBe(g!.input_ids.length * scored.vocabSize);
      expect(scored.hidden[30]?.length).toBe(g!.input_ids.length * scored.hiddenSize);
      expect(session.length).toBe(g!.input_ids.length);
      const fork = await session.fork();
      const stepped = await fork.step(g!.greedy_ids[0]!, { logits: true });
      expect(stepped.length).toBe(g!.input_ids.length + 1);
      expect(fork.length).toBe(g!.input_ids.length + 1);
      expect(session.length).toBe(g!.input_ids.length);
      const [first] = await session.scoreContinuations(g!.input_ids.slice(0, 4), [g!.input_ids.slice(4, 6)]);
      expect(first?.length).toBe(2);
      await session.truncate(3);
      expect(session.length).toBe(3);
      await session.reset();
      expect(session.length).toBe(0);
      await fork.dispose();
      await session.dispose();
    } finally {
      await model.unload();
    }
  }, 300_000);

  it("gives the WebAssembly engine's greedy tokens in q8, and caches the converted weights", async () => {
    const tokens: Record<string, number[]> = {};
    const native = await load({ backend: "native", device: "cpu", quant: "q8" });
    try {
      expect(native.info().quant).toBe("q8_0");
      expect(native.info().weightCache.status).toBe("written");
      tokens["native"] = await greedyTokens(native, g!.messages);
    } finally {
      await native.unload();
    }
    const again = await load({ backend: "native", device: "cpu", quant: "q8" });
    try {
      expect(again.info().weightCache.status).toBe("hit");
      expect(await greedyTokens(again, g!.messages)).toEqual(tokens["native"]);
    } finally {
      await again.unload();
    }
    if (existsSync(wasmFile)) {
      const wasm = await load({ backend: "wasm", quant: "q8" });
      try {
        expect(wasm.info().runtime).toBe("wasm");
        tokens["wasm"] = await greedyTokens(wasm, g!.messages);
      } finally {
        await wasm.unload();
      }
      expect(tokens["native"]).toEqual(tokens["wasm"]);
    }
    expect(commonPrefix(tokens["native"]!, g!.greedy_ids)).toBeGreaterThanOrEqual(16);
  }, 300_000);

  it("picks the native engine under auto, on the GPU when there is a hardware one", async () => {
    const model = await load();
    try {
      const info = model.info();
      expect(info.runtime).toBe("native");
      expect(info.runtimeNote).toBeUndefined();
      // SmolLM2-135M has 134.5M parameters, above the 100M threshold: Metal
      // on macOS; without a GPU (CI runners) the CPU, saying why.
      if (process.platform === "darwin") expect(info.device).toBe("gpu");
      if (info.device === "cpu") expect(info.deviceNote).toMatch(/^auto: /);
    } finally {
      await model.unload();
    }
  }, 300_000);

  it("stops a generation on abort and streams every token it counts", async () => {
    const model = await load({ backend: "native", device: "cpu", quant: "q8" });
    try {
      const controller = new AbortController();
      let seen = 0;
      const stream = model.chat(g!.messages ?? [], {
        maxTokens: 200,
        temperature: 0,
        ignoreStopTokens: true,
        signal: controller.signal,
        onToken: () => {
          seen += 1;
          if (seen === 4) controller.abort();
        },
      });
      let text = "";
      for await (const delta of stream) text += delta;
      const result = await stream.result;
      expect(result.finishReason).toBe("aborted");
      expect(result.tokens.length).toBeLessThan(200);
      expect(result.text).toBe(text);
    } finally {
      await model.unload();
    }
  }, 300_000);

  it.skipIf(!existsSync(`${adapterDir}adapter_model.safetensors`))(
    "applies and removes a LoRA adapter held in files",
    async () => {
      const model = await load({ backend: "native", device: "cpu", quant: "f32" });
      try {
        const files = Object.fromEntries(
          ["adapter_config.json", "adapter_model.safetensors"].map((f) => [
            f,
            new Uint8Array(readFileSync(adapterDir + f)),
          ]),
        );
        const base = await greedyTokens(model, g!.messages, 8);
        const lora = await model.applyAdapter({ files });
        expect(lora.mode).toBe("unmerged");
        expect(lora.modules.length).toBeGreaterThan(0);
        expect(model.info().lora?.rank).toBe(lora.rank);
        await model.removeAdapter();
        expect(model.info().lora).toBeUndefined();
        expect(await greedyTokens(model, g!.messages, 8)).toEqual(base);
      } finally {
        await model.unload();
      }
    },
    300_000,
  );

  it.skipIf(process.platform !== "darwin")(
    "runs on Metal",
    async () => {
      const model = await load({ backend: "native", device: "gpu", quant: "f32" });
      try {
        const info = model.info();
        expect(info.device).toBe("gpu");
        expect(info.backend).toMatch(/^GPU \(native, .*Metal/);
        const tokens = await greedyTokens(model, g!.messages);
        expect(commonPrefix(tokens, g!.greedy_ids)).toBeGreaterThanOrEqual(16);
      } finally {
        await model.unload();
      }
    },
    300_000,
  );

  it("loads prompt prefixes from the persistent prefix cache, with the same tokens", async () => {
    const system = { role: "system", content: "You answer questions about the solar system in one sentence. ".repeat(24) };
    const messages = [system, { role: "user", content: "Which planet is the largest?" }];
    const answer = async (options: Parameters<typeof api.loadModel>[1]) => {
      const model = await load({ backend: "native", device: "cpu", quant: "q8", deterministic: true, ...options });
      try {
        const stream = model.chat(messages, { maxTokens: 12, temperature: 0, ignoreStopTokens: true });
        return await stream.result;
      } finally {
        await model.unload();
      }
    };
    const plain = await answer({});
    const cold = await answer({ prefixCache: { memoryBytes: 0 } });
    const warm = await answer({ prefixCache: { memoryBytes: 0 } });
    expect(cold.tokens).toEqual(plain.tokens);
    expect(warm.tokens).toEqual(plain.tokens);
    expect(cold.restoredTokens).toBe(0);
    expect(warm.restoredTokens).toBe(Math.floor((plain.promptTokens - 1) / 64) * 64);
    const usage = await api.prefixCacheUsage({ cacheDir });
    expect(usage.entries).toBeGreaterThan(0);
    console.log(
      `SmolLM2-135M q8 on the native engine, ${plain.promptTokens}-token prompt: first token in ` +
        `${Math.round(plain.timeToFirstTokenMs)} ms without the prefix cache, ` +
        `${Math.round(cold.timeToFirstTokenMs)} ms cold (storing), ` +
        `${Math.round(warm.timeToFirstTokenMs)} ms warm (${warm.restoredTokens} tokens loaded from disk)`,
    );
    await api.clearPrefixCache({ cacheDir });
    expect(await api.prefixCacheUsage({ cacheDir })).toEqual({ entries: 0, bytes: 0 });
  }, 300_000);

  it("trains LoRA factors on the native engine and applies them back", async () => {
    const model = await load({ backend: "native", device: "cpu", quant: "f32" });
    try {
      const steps: number[] = [];
      const result = await model.train({
        steps: 3,
        params: { rank: 2, targets: ["q_proj"], layers: [29] },
        optimizer: { lr: 5e-2, schedule: "constant" },
        dataset: [{ ids: g!.input_ids }],
        batchSize: 1,
        device: "cpu",
        onStep: (s) => steps.push(s.loss),
      });
      expect(steps).toHaveLength(3);
      expect(steps[2]!).toBeLessThan(steps[0]!);
      expect(result).toMatchObject({ method: "lora", device: "cpu", modules: ["model.layers.29.self_attn.q_proj"] });
      expect(result.trainableParameters).toBe(2 * (576 + 576));
      const config = JSON.parse(new TextDecoder().decode(result.files["adapter_config.json"])) as Record<string, unknown>;
      expect(config).toMatchObject({ r: 2, base_model_name_or_path: REPO });
      const lora = await model.applyAdapter({ files: result.files }, { scale: 0.5 });
      expect(lora.modules).toEqual(["model.layers.29.self_attn.q_proj"]);
    } finally {
      await model.unload();
    }
  }, 300_000);
});

const WHISPER = "openai/whisper-tiny";
const whisperDir = fileURLToPath(new URL("fixtures/cache/openai__whisper-tiny/", root));
const whisperReady = addon !== undefined && existsSync(`${whisperDir}model.safetensors`);

describe.skipIf(!whisperReady)("whisper-tiny on the native engine (Node)", () => {
  const golden = JSON.parse(readFileSync(fileURLToPath(new URL("fixtures/golden/whisper_tiny.json", root)), "utf8")) as {
    clip: string;
    cases: { name: string; sequence?: number[]; text?: string; detected_language?: string }[];
  };
  const english = golden.cases.find((c) => c.name === "en_transcribe")!;
  const wav = whisperReady
    ? new Uint8Array(readFileSync(fileURLToPath(new URL(`fixtures/audio/${golden.clip}`, root))))
    : new Uint8Array(0);
  let hub: HubServer;
  let cacheDir: string;
  let api: typeof import("../src/index.js");

  beforeAll(async () => {
    process.env["WEBSLM_NATIVE_PATH"] = addon;
    hub = await serveCheckpoint(whisperDir, WHISPER, SHA);
    cacheDir = await mkdtemp(join(tmpdir(), "webslm-native-whisper-"));
    api = await import("../src/index.js");
  }, 60_000);

  afterAll(async () => {
    await hub?.close();
    if (cacheDir !== undefined) await rm(cacheDir, { recursive: true, force: true });
  });

  it("transcribes like transformers, streams the text and stops on a signal", async () => {
    const model = await api.loadModel(
      { hub: WHISPER, revision: SHA, hubUrl: hub.url },
      { cacheDir, worker: false, backend: "native", device: "cpu" },
    );
    try {
      const info = model.info();
      expect(info).toMatchObject({ runtime: "native", device: "cpu", quant: "f32" });
      expect(info.speech?.multilingual).toBe(true);
      let streamed = "";
      const result = await model.transcribe(wav, {
        language: "en",
        onToken: (text) => {
          streamed += text;
        },
      });
      expect(result.text).toBe(english.text!.trim());
      expect(result.segments[0]!.tokens).toEqual(english.sequence);
      expect(streamed.trim()).toBe(result.text);
      const detected = await model.transcribe(wav);
      expect(detected.language).toBe("en");

      const controller = new AbortController();
      await expect(
        model.transcribe(wav, { onToken: () => controller.abort(), signal: controller.signal }),
      ).rejects.toMatchObject({ code: "ABORTED" });
      await expect(model.generate("x", { maxTokens: 1 })).rejects.toMatchObject({ code: "UNSUPPORTED_TASK" });
    } finally {
      await model.unload();
    }
  }, 300_000);
});
