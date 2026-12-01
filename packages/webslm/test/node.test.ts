/**
 * Runs `test/node/ask.mjs` in a real Node subprocess: a plain ESM script
 * that imports the built package by name (no bundler, no setup) and answers
 * a prompt with the module-level `ask` and SmolLM2-135M from
 * `fixtures/cache/`, once from local files, once through a local stand-in
 * for the Hub (downloaded into a temporary cache directory), and once more
 * from that cache with the stand-in stopped and `WEBSLM_OFFLINE=1`.
 *
 * Skipped when the wasm build, the built package (`pnpm build`) or the
 * checkpoint is missing.
 */

import { spawn } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { serveCheckpoint, type HubServer } from "./hub-server.js";

const root = new URL("../../../", import.meta.url);
const REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const SHA = "0123456789abcdef0123456789abcdef01234567";
const checkpoint = fileURLToPath(new URL("fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/", root));
const script = fileURLToPath(new URL("node/ask.mjs", import.meta.url));
const required = {
  "the wasm build (`pnpm build:wasm`)": fileURLToPath(
    new URL("packages/webslm/wasm/simd/webslm_wasm_bg.wasm", root),
  ),
  "the built package (`pnpm --filter webslm build`)": fileURLToPath(
    new URL("packages/webslm/dist/index.js", root),
  ),
  "the SmolLM2-135M checkpoint (`cargo xtask fixtures --models smollm2 --download-only`)":
    `${checkpoint}model.safetensors`,
};
const missing = Object.entries(required)
  .filter(([, path]) => !existsSync(path))
  .map(([what]) => what);
if (missing.length > 0) console.warn(`SKIPPED Node subprocess test: missing ${missing.join(", ")}`);

interface Output {
  readonly first: string;
  readonly second: string;
}

/** Runs the script; resolves with its parsed output once the process exits by itself. */
function runScript(args: string[], env: Record<string, string> = {}): Promise<Output> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [script, ...args], {
      env: { ...process.env, ...env },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk: Buffer) => (stdout += chunk.toString()));
    child.stderr.on("data", (chunk: Buffer) => (stderr += chunk.toString()));
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`the script did not exit within 150 s\nstdout: ${stdout}\nstderr: ${stderr}`));
    }, 150_000);
    child.on("error", reject);
    child.on("exit", (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        reject(new Error(`the script exited with code ${code}\nstderr: ${stderr}`));
        return;
      }
      resolve(JSON.parse(stdout.trim().split("\n").at(-1) ?? "") as Output);
    });
  });
}

describe.skipIf(missing.length > 0)("import { ask } from \"webslm\" in a plain Node script", () => {
  let fromFiles: Output;

  beforeAll(async () => {
    fromFiles = await runScript(["files", checkpoint]);
  }, 180_000);

  it("answers from local files, deterministically at temperature 0, and exits by itself", () => {
    expect(fromFiles.first.trim()).not.toBe("");
    expect(fromFiles.second).toBe(fromFiles.first);
  });

  describe("from the Hub", () => {
    let hub: HubServer;
    let cacheDir: string;

    beforeAll(async () => {
      hub = await serveCheckpoint(checkpoint, REPO, SHA);
      cacheDir = await mkdtemp(join(tmpdir(), "webslm-node-test-"));
    });

    afterAll(async () => {
      if (hub?.server.listening === true) await hub.close();
      if (cacheDir !== undefined) await rm(cacheDir, { recursive: true, force: true });
    });

    it("downloads into WEBSLM_CACHE_DIR and gives the same answer", async () => {
      const output = await runScript(["hub", REPO, hub.url], {
        WEBSLM_CACHE_DIR: cacheDir,
      });
      expect(output).toEqual(fromFiles);
      expect(readdirSync(cacheDir).length).toBeGreaterThan(0);
    }, 180_000);

    it("loads the pulled model again with the network off (WEBSLM_OFFLINE)", async () => {
      await hub.close();
      const output = await runScript(["hub", REPO, hub.url], {
        WEBSLM_CACHE_DIR: cacheDir,
        WEBSLM_OFFLINE: "1",
      });
      expect(output).toEqual(fromFiles);
    }, 180_000);
  });
});
