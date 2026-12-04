// The browser benchmark: runs `bench.html` of the built demo in Chromium
// (Playwright, headless by default) over a matrix of models, weight formats
// and configurations (WebGPU; WebAssembly with threads, on a cross-origin
// isolated page; WebAssembly on one thread, on a page that is not), with
// speculative decoding off and on and the prefix cache cold and warm, and
// writes a Markdown report and the raw JSON.
//
// Checkpoints come from `fixtures/cache/` (`cargo xtask fixtures
// --download-only`), served by a local stand-in for the Hugging Face Hub;
// the browser profile (and its OPFS cache) lives in a temporary directory,
// removed at the end. Build first: `pnpm build:wasm && pnpm -r build`.
//
//   pnpm bench:browser [--models smollm2-135m,qwen3.5-0.8b] [--quants q8,q4]
//     [--configs webgpu,wasm-threads,wasm] [--speculative off,auto]
//     [--prompts code,extract,free] [--tokens 128] [--runs 3]
//     [--prefix-quants q8|none] [--prefix-tokens 32] [--no-mtp] [--headed]
//     [--gpu-idle 20] [--out bench-results] [--checkpoints DIR]
//
// On macOS, the GPU's utilization is read (`ioreg`) before each WebGPU load
// and kept in the report: another process using the GPU (a build, a model,
// the system's media analysis) slows WebGPU down by an order of magnitude.
// `--gpu-idle P` waits (up to 30 minutes) until it is below P percent.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { cpus, platform, release, tmpdir, totalmem } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { chromium } from "@playwright/test";

import { CONFIGS, MODELS, renderMarkdown } from "./report.mjs";
import { checkpointDir, startServer } from "./server.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const dist = resolve(here, "../dist");

const { values: args } = parseArgs({
  options: {
    models: { type: "string", default: Object.keys(MODELS).join(",") },
    quants: { type: "string", default: "q8,q4" },
    configs: { type: "string", default: Object.keys(CONFIGS).join(",") },
    speculative: { type: "string", default: "off,auto" },
    prompts: { type: "string", default: "code,extract,free" },
    tokens: { type: "string", default: "128" },
    runs: { type: "string", default: "3" },
    "prefix-quants": { type: "string", default: "q8" },
    "prefix-tokens": { type: "string", default: "32" },
    "no-mtp": { type: "boolean", default: false },
    headed: { type: "boolean", default: false },
    out: { type: "string", default: resolve(here, "../bench-results") },
    checkpoints: { type: "string", default: resolve(here, "../../../fixtures/cache") },
    port: { type: "string", default: "4190" },
    "gpu-idle": { type: "string" },
  },
});

const list = (value) =>
  value
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s !== "" && s !== "none");

const models = list(args.models);
const quants = list(args.quants);
const configs = list(args.configs);
const prompts = list(args.prompts);
const prefixQuants = list(args["prefix-quants"]);
// `off` first: the other modes are compared with it.
const modes = ["off", ...list(args.speculative).filter((m) => m !== "off")].map((m) =>
  /^\d+$/.test(m) ? Number(m) : m,
);
const tokens = Number(args.tokens);
const runs = Number(args.runs);
const prefixTokens = Number(args["prefix-tokens"]);

for (const m of models) if (MODELS[m] === undefined) throw new Error(`unknown model ${m} (${Object.keys(MODELS).join(", ")})`);
for (const c of configs) if (CONFIGS[c] === undefined) throw new Error(`unknown config ${c} (${Object.keys(CONFIGS).join(", ")})`);
if (!existsSync(join(dist, "bench.html"))) {
  throw new Error(`${dist}/bench.html is missing: build first (\`pnpm build:wasm && pnpm -r build\`)`);
}

const ports = { isolated: Number(args.port), plain: Number(args.port) + 1 };
const origin = (isolated) => `http://127.0.0.1:${isolated ? ports.isolated : ports.plain}`;
const closers = [
  await startServer({ port: ports.isolated, isolated: true, dist, checkpoints: args.checkpoints }),
  await startServer({ port: ports.plain, isolated: false, dist, checkpoints: args.checkpoints }),
];

// WebGPU in automated Chromium: the new headless mode (`chromium` channel)
// with WebGPU forced on (Metal on macOS, Vulkan elsewhere).
const profile = mkdtempSync(join(tmpdir(), "webslm-bench-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: !args.headed,
  args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--ignore-gpu-blocklist"],
  // The page's coi-serviceworker would make the plain origin isolated.
  serviceWorkers: "block",
  viewport: { width: 1280, height: 800 },
});

/** The GPU's utilization in percent (macOS), `undefined` elsewhere. */
function gpuBusy() {
  if (platform() !== "darwin") return undefined;
  try {
    const out = execFileSync("ioreg", ["-r", "-c", "IOAccelerator", "-d", "1"], { encoding: "utf8" });
    const values = [...out.matchAll(/"Device Utilization %"=(\d+)/g)].map((m) => Number(m[1]));
    return values.length === 0 ? undefined : Math.max(...values);
  } catch {
    return undefined;
  }
}

/** Waits until the GPU is idle enough (`--gpu-idle`), then returns its utilization. */
async function waitForGpu() {
  const limit = args["gpu-idle"] === undefined ? undefined : Number(args["gpu-idle"]);
  const deadline = Date.now() + 30 * 60_000;
  let busy = gpuBusy();
  while (limit !== undefined && busy !== undefined && busy > limit && Date.now() < deadline) {
    console.log(`  the GPU is ${busy}% busy with other work, waiting`);
    await new Promise((done) => setTimeout(done, 10_000));
    busy = gpuBusy();
  }
  return busy;
}

/** Opens the bench page on an origin. */
async function openPage(isolated) {
  const page = await context.newPage();
  page.on("console", (message) => {
    const text = message.text();
    if (text.startsWith("[bench]")) console.log(`  ${text.slice(8)}`);
  });
  page.on("pageerror", (error) => {
    // coi-serviceworker fails on the plain origin, where service workers are blocked.
    if (!(error.stack ?? "").includes("coi-serviceworker")) console.log(`  [page error] ${error.message}`);
  });
  await page.goto(`${origin(isolated)}/webslm/bench.html`);
  await page.waitForFunction(() => window.webslmBench !== undefined);
  return page;
}

const probe = await openPage(true);
const env = await probe.evaluate(async () => {
  const gpu = navigator.gpu;
  const adapter = gpu === undefined ? null : await gpu.requestAdapter();
  const info = adapter?.info;
  // The user agent string reduces the version to `major.0.0.0`.
  const brands = (await navigator.userAgentData?.getHighEntropyValues(["fullVersionList"]))?.fullVersionList ?? [];
  return {
    version: brands.find((b) => /Chrom/.test(b.brand))?.version,
    userAgent: navigator.userAgent,
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
    gpu: info === undefined ? undefined : [info.vendor, info.architecture, info.description].filter((s) => s).join(" "),
  };
});
await probe.close();
const version = env.version ?? /(?:Headless)?Chrome\/([\d.]+)/.exec(env.userAgent)?.[1] ?? "unknown";
const date = new Date().toISOString().slice(0, 10);
const meta = {
  machine: `${cpus()[0]?.model ?? "unknown CPU"} (${cpus().length} cores, ${Math.round(totalmem() / 2 ** 30)} GB), ${platform()} ${release()}`,
  browser: `Chromium ${version} (${args.headed ? "headed" : "headless"}, Playwright)`,
  date,
  gpu: env.gpu,
  tokens,
  prefixTokens,
  runs,
  modes: modes.map(String),
  prompts,
};
console.log(`${meta.machine}\n${meta.browser}\nWebGPU adapter: ${env.gpu ?? "none"}`);

mkdirSync(args.out, { recursive: true });
const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
const jsonPath = join(args.out, `browser-${stamp}.json`);
const mdPath = join(args.out, `browser-${stamp}.md`);
const entries = [];
const save = () => {
  writeFileSync(jsonPath, `${JSON.stringify({ meta, entries }, null, 2)}\n`);
  writeFileSync(mdPath, renderMarkdown({ meta, entries }));
};

/** The loads of one model, weight format and config. */
function loads(model, quant) {
  const base = { repo: MODELS[model].repo, quant, prompts, tokens, runs };
  const out = [{ kind: "speed", spec: { ...base, modes } }];
  if (MODELS[model].mtp === true && !args["no-mtp"]) {
    // The head drafts; `off` comes from the plain load.
    out.push({ kind: "mtp", spec: { ...base, mtp: true, modes: ["mtp"] } });
  }
  if (prefixQuants.includes(quant)) {
    out.push({ kind: "prefix", spec: { ...base, modes: [], prompts: [], prefix: { tokens: prefixTokens } } });
  }
  return out;
}

try {
  for (const model of models) {
    const { repo } = MODELS[model];
    if (!existsSync(join(checkpointDir(args.checkpoints, repo), "config.json"))) {
      console.log(`skip ${repo}: not in ${args.checkpoints}`);
      entries.push({ model, repo, kind: "speed", config: "-", quant: "-", error: "checkpoint missing" });
      continue;
    }
    for (const [i, config] of configs.entries()) {
      const { device, isolated } = CONFIGS[config];
      if (device === "gpu" && env.gpu === undefined) {
        console.log(`skip ${config}: this browser exposes no WebGPU adapter`);
        continue;
      }
      for (const quant of quants) {
        for (const { kind, spec } of loads(model, quant)) {
          console.log(`\n== ${repo} ${quant} ${config} (${kind})`);
          const entry = { model, repo, quant, config, kind };
          if (device === "gpu") {
            entry.gpuBusyBefore = await waitForGpu();
            if (entry.gpuBusyBefore !== undefined) console.log(`  GPU ${entry.gpuBusyBefore}% busy before the load`);
          }
          const page = await openPage(isolated);
          try {
            entry.result = await page.evaluate(
              (s) => window.webslmBench.run(s),
              { ...spec, device, hubUrl: `${origin(isolated)}/hub` },
            );
          } catch (error) {
            entry.error = (error instanceof Error ? error.message : String(error)).split("\n")[0];
            console.log(`  failed: ${entry.error}`);
          } finally {
            await page.close();
          }
          entries.push(entry);
          save();
        }
      }
      // Free the disk once no later config uses this origin.
      if (!configs.slice(i + 1).some((c) => CONFIGS[c].isolated === isolated)) {
        const page = await openPage(isolated);
        await page.evaluate((r) => window.webslmBench.removeModel(r), repo).catch(() => {});
        await page.close();
      }
    }
  }
} finally {
  save();
  await context.close();
  rmSync(profile, { recursive: true, force: true });
  for (const close of closers) await close();
}

console.log(`\n${renderMarkdown({ meta, entries })}`);
console.log(`Written ${mdPath} and ${jsonPath}`);
