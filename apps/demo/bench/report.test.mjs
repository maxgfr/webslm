// Tests of the browser benchmark's report and Hub stand-in: `node --test bench/*.test.mjs`.

import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import { fmt, median, mergeReports, renderMarkdown } from "./report.mjs";
import { FAKE_SHA, revisionInfo, startServer } from "./server.mjs";

const sample = (decode, extra = {}) => ({
  promptTokens: 150,
  generatedTokens: 128,
  ttftMs: 100,
  prefillTokS: 1500,
  decodeTokS: decode,
  drafted: 0,
  accepted: 0,
  restored: 0,
  ...extra,
});

const speed = (prompt, mode, decode, extra = {}, same = true, tokens = [1, 2, 3]) => ({
  prompt,
  mode,
  samples: [],
  median: sample(decode, extra),
  sameTokensAsOff: same,
  tokens,
});

const meta = {
  machine: "Apple M5 (10 cores, 16 GB), darwin 25.0.0",
  browser: "Chromium 150.0.0.0 (headless, Playwright)",
  date: "2026-12-04",
  gpu: "apple metal-3",
  tokens: 128,
  prefixTokens: 32,
  runs: 3,
};

test("median of odd and even counts", () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
  assert.ok(Number.isNaN(median([])));
});

test("numbers: one decimal below 100, integers above", () => {
  assert.equal(fmt(12.345), "12.3");
  assert.equal(fmt(1234.5), "1,235");
  assert.equal(fmt(undefined), "–");
});

test("the report has the speed, speculative and prefix tables", () => {
  const info = { backend: "WebGPU (apple metal-3)", device: "webgpu", quant: "q8_0" };
  const entries = [
    {
      model: "qwen3.5-0.8b",
      repo: "Qwen/Qwen3.5-0.8B",
      quant: "q8",
      config: "webgpu",
      kind: "speed",
      result: {
        info,
        speed: [
          speed("extract", "off", 100, { dispatchesPerToken: 160 }),
          speed("extract", "auto", 150, { drafted: 60, accepted: 45 }),
          speed("free", "off", 100),
          speed("free", "auto", 98, {}, false),
        ],
      },
    },
    {
      model: "qwen3.5-0.8b",
      repo: "Qwen/Qwen3.5-0.8B",
      quant: "q8",
      config: "webgpu",
      kind: "mtp",
      result: { info, speed: [speed("extract", "mtp", 130, { drafted: 100, accepted: 80 })] },
    },
    {
      model: "qwen3.5-0.8b",
      repo: "Qwen/Qwen3.5-0.8B",
      quant: "q8",
      config: "webgpu",
      kind: "prefix",
      result: {
        info,
        speed: [],
        prefix: {
          coldMedian: sample(100, { promptTokens: 650, ttftMs: 400 }),
          warmMedian: sample(100, { promptTokens: 650, ttftMs: 100, restored: 640 }),
          sameTokens: true,
        },
      },
    },
    { model: "smollm2-135m", repo: "HuggingFaceTB/SmolLM2-135M-Instruct", quant: "q4", config: "wasm", kind: "speed", error: "boom" },
  ];
  const md = renderMarkdown({ meta, entries });
  assert.match(md, /Apple M5/);
  assert.match(md, /\| Qwen3\.5-0\.8B \| q8 \| WebGPU \(apple metal-3\) \| 150 \| 1,500 \| 100 \| 100 \| 160 \|/);
  assert.match(md, /\| `auto` \| 100 → 150 \(1\.50x\), 45\/60 \| 100 → 98\.0 \(0\.98x\), 0\/0 † \|/);
  assert.match(md, /\| `mtp` \| 100 → 130 \(1\.30x\), 80\/100 \| – \|/);
  assert.match(md, /\| 650 \| 640 \| 400 \| 100 \| 4\.00x \|/);
  assert.match(md, /† the greedy tokens differ/);
  assert.match(md, /SmolLM2-135M q4 WebAssembly, 1 thread \(speed\): boom/);
  assert.doesNotMatch(md, /GPU utilization/);
  const busy = renderMarkdown({ meta, entries: [{ ...entries[0], gpuBusyBefore: 41 }, { ...entries[1], gpuBusyBefore: 47 }] });
  assert.match(busy, /GPU utilization by other work before the WebGPU loads \(`ioreg`\): 41–47%\./);
});

test("merging keeps every entry and both dates", () => {
  const a = { meta, entries: [{ model: "smollm2-135m", kind: "speed" }] };
  const b = { meta: { ...meta, date: "2026-12-05" }, entries: [{ model: "qwen3-0.6b", kind: "speed" }] };
  const merged = mergeReports([b, a]);
  assert.deepEqual(
    merged.entries.map((e) => e.model),
    ["smollm2-135m", "qwen3-0.6b"],
  );
  assert.equal(merged.meta.date, "2026-12-05 / 2026-12-04");
  assert.equal(merged.meta.browser, meta.browser);
});

test("the Hub stand-in serves revisions, ranges and the isolation headers", async () => {
  const root = mkdtempSync(join(tmpdir(), "webslm-bench-test-"));
  try {
    mkdirSync(join(root, "cache", "org__model"), { recursive: true });
    mkdirSync(join(root, "dist"));
    writeFileSync(join(root, "cache", "org__model", "config.json"), "{}");
    writeFileSync(join(root, "cache", "org__model", "model.safetensors"), "0123456789");
    writeFileSync(join(root, "dist", "bench.html"), "<!doctype html>");
    assert.deepEqual(revisionInfo(join(root, "cache"), "org/model").siblings.map((s) => s.rfilename).sort(), [
      "config.json",
      "model.safetensors",
    ]);
    const port = 4290 + Math.floor(Math.random() * 100);
    const close = await startServer({ port, isolated: true, dist: join(root, "dist"), checkpoints: join(root, "cache") });
    try {
      const base = `http://127.0.0.1:${port}`;
      const page = await fetch(`${base}/webslm/bench.html`);
      assert.equal(page.headers.get("cross-origin-embedder-policy"), "require-corp");
      assert.equal(await page.text(), "<!doctype html>");
      const info = await (await fetch(`${base}/hub/api/models/org/model/revision/main?blobs=true`)).json();
      assert.equal(info.sha, FAKE_SHA);
      const part = await fetch(`${base}/hub/org/model/resolve/${FAKE_SHA}/model.safetensors`, {
        headers: { range: "bytes=2-5" },
      });
      assert.equal(part.status, 206);
      assert.equal(await part.text(), "2345");
      assert.equal((await fetch(`${base}/hub/org/model/resolve/${FAKE_SHA}/missing.json`)).status, 404);
      assert.equal((await fetch(`${base}/hub/org/model/resolve/${FAKE_SHA}/..%2F..%2Fdist%2Fbench.html`)).status, 403);
    } finally {
      await close();
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
