/**
 * Runs the built demo on WebGPU (Chromium with `--enable-unsafe-webgpu`,
 * the `chromium-webgpu` project): loads SmolLM2-360M and Qwen3-0.6B from the
 * local fixture server, checks the WebGPU backend was picked, asks a
 * question and logs the decode speed. Tests skip when the checkpoint is not
 * in `fixtures/cache/` or the browser exposes no WebGPU adapter.
 *
 * Each test uses a persistent browser profile in a temporary directory:
 * the default (incognito-like) contexts keep OPFS in memory, with a quota
 * too small for a 1.5 GB checkpoint.
 */

import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium, expect, test, type BrowserContext, type Page } from "@playwright/test";

const BASE = "http://127.0.0.1:4173/webslm/";

const FIXTURE_SERVER = "http://127.0.0.1:4180";
/** Any 40-hex revision: the fixture checkpoints are served under it. */
const SHA = "0000000000000000000000000000000000000001";

const MODELS = [
  { repo: "HuggingFaceTB/SmolLM2-360M-Instruct", name: "SmolLM2 360M" },
  { repo: "Qwen/Qwen3-0.6B", name: "Qwen3 0.6B" },
];

const checkpointDir = (repo: string) =>
  fileURLToPath(new URL(`../../../fixtures/cache/${repo.replace("/", "__")}/`, import.meta.url));

/** The revision API answer for a local checkpoint. */
function revisionInfo(repo: string) {
  const dir = checkpointDir(repo);
  const files = readdirSync(dir).filter((name) => statSync(dir + name).isFile());
  return {
    id: repo,
    sha: SHA,
    gated: false,
    siblings: files.map((name) => {
      const size = statSync(dir + name).size;
      if (!name.endsWith(".safetensors")) return { rfilename: name, size };
      const sha256 = createHash("sha256").update(readFileSync(dir + name)).digest("hex");
      return { rfilename: name, size, lfs: { sha256, size } };
    }),
  };
}

const cors = { "access-control-allow-origin": "*", "access-control-allow-headers": "range, authorization" };

/** Routes huggingface.co to the fixture server for `repo`. */
async function routeHub(context: BrowserContext, repo: string) {
  const info = revisionInfo(repo);
  await context.route("https://huggingface.co/**", async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") {
      await route.fulfill({ status: 204, headers: cors });
      return;
    }
    const url = new URL(request.url());
    if (url.pathname.startsWith(`/api/models/${repo}/revision/`)) {
      await route.fulfill({ status: 200, headers: cors, json: info });
      return;
    }
    const resolve = `/${repo}/resolve/${SHA}/`;
    if (url.pathname.startsWith(resolve)) {
      const file = url.pathname.slice(resolve.length);
      await route.fulfill({
        status: 302,
        headers: { ...cors, location: `${FIXTURE_SERVER}/${repo.replace("/", "__")}/${file}` },
      });
      return;
    }
    await route.fulfill({ status: 404, headers: cors, json: { error: "not found" } });
  });
}

async function hasWebGpuAdapter(page: Page): Promise<boolean> {
  return page.evaluate(async () => {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    if (gpu === undefined) return false;
    return (await gpu.requestAdapter()) != null;
  });
}

for (const { repo, name } of MODELS) {
  test(`${name} runs on WebGPU`, async ({ browserName }, testInfo) => {
    test.skip(browserName !== "chromium", "WebGPU flags are Chromium's");
    test.skip(!existsSync(`${checkpointDir(repo)}config.json`), `checkpoint ${repo} missing`);
    test.setTimeout(900_000);
    const profile = mkdtempSync(join(tmpdir(), "webslm-webgpu-"));
    const context = await chromium.launchPersistentContext(profile, {
      channel: "chromium",
      args: testInfo.project.use.launchOptions?.args ?? [],
      serviceWorkers: "block",
      viewport: { width: 1280, height: 800 },
    });
    try {
      await run(context, repo, name);
    } finally {
      await context.close();
      rmSync(profile, { recursive: true, force: true });
    }
  });
}

async function run(context: BrowserContext, repo: string, name: string) {
  {
    await routeHub(context, repo);
    const page = await context.newPage();
    await page.goto(BASE);
    test.skip(!(await hasWebGpuAdapter(page)), "this browser exposes no WebGPU adapter");

    await page.getByRole("radio", { name: new RegExp(name) }).check();
    await page.getByRole("button", { name: `Load ${name}` }).click();
    await expect(page.getByRole("button", { name: "Loaded" })).toBeVisible({ timeout: 600_000 });
    await expect(page.getByText(/^WebGPU/).first()).toBeVisible();

    // Greedy decoding, for a reproducible answer.
    await page.getByLabel("Temperature").fill("0");
    await page.getByRole("button", { name: "What is the capital of France? Answer in one sentence." }).click();
    const speed = page.getByTestId("tokens-per-second");
    await expect(speed).toBeVisible({ timeout: 300_000 });
    await expect(page.locator(".turn-assistant .answer").first()).toContainText("Paris", {
      timeout: 300_000,
    });
    const tokensPerSecond = Number.parseFloat((await speed.textContent()) ?? "0");
    expect(tokensPerSecond).toBeGreaterThan(0);
    const backend = await page.locator(".backend").first().textContent();
    const line = `${name} on ${backend}: ${tokensPerSecond} tokens/s`;
    console.log(line);
    test.info().annotations.push({ type: "speed", description: line });
  }
}
