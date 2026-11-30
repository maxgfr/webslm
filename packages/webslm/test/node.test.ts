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
import { createHash } from "node:crypto";
import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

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

/** Serves the checkpoint the way huggingface.co does (revision API, resolve with Range). */
function startHub(): Promise<Server> {
  const names = readdirSync(checkpoint).filter((name) => statSync(checkpoint + name).isFile());
  const revision = {
    id: REPO,
    sha: SHA,
    gated: false,
    siblings: names.map((name) => {
      const size = statSync(checkpoint + name).size;
      if (!name.endsWith(".safetensors")) return { rfilename: name, size };
      const sha256 = createHash("sha256").update(readFileSync(checkpoint + name)).digest("hex");
      return { rfilename: name, size, lfs: { sha256, size } };
    }),
  };
  const server = createServer((request, response) => {
    const path = new URL(request.url ?? "/", "http://hub").pathname;
    if (path.startsWith(`/api/models/${REPO}/revision/`)) {
      response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(revision));
      return;
    }
    const prefix = `/${REPO}/resolve/${SHA}/`;
    const name = decodeURIComponent(path.slice(prefix.length));
    if (!path.startsWith(prefix) || !names.includes(name)) {
      response.writeHead(404).end();
      return;
    }
    const size = statSync(checkpoint + name).size;
    const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? "");
    const start = range === null ? 0 : Number(range[1]);
    const end = range === null || range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    response.writeHead(range === null ? 200 : 206, {
      "accept-ranges": "bytes",
      "content-length": String(end - start + 1),
      ...(range === null ? {} : { "content-range": `bytes ${start}-${end}/${size}` }),
    });
    createReadStream(checkpoint + name, { start, end }).pipe(response);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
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
    let hub: Server;
    let cacheDir: string;

    beforeAll(async () => {
      hub = await startHub();
      cacheDir = await mkdtemp(join(tmpdir(), "webslm-node-test-"));
    });

    afterAll(async () => {
      await new Promise((resolve) => hub?.close(resolve));
      if (cacheDir !== undefined) await rm(cacheDir, { recursive: true, force: true });
    });

    it("downloads into WEBSLM_CACHE_DIR and gives the same answer", async () => {
      const { port } = hub.address() as AddressInfo;
      const output = await runScript(["hub", REPO, `http://127.0.0.1:${port}`], {
        WEBSLM_CACHE_DIR: cacheDir,
      });
      expect(output).toEqual(fromFiles);
      expect(readdirSync(cacheDir).length).toBeGreaterThan(0);
    }, 180_000);

    it("loads the pulled model again with the network off (WEBSLM_OFFLINE)", async () => {
      const { port } = hub.address() as AddressInfo;
      await new Promise((resolve) => hub.close(resolve));
      const output = await runScript(["hub", REPO, `http://127.0.0.1:${port}`], {
        WEBSLM_CACHE_DIR: cacheDir,
        WEBSLM_OFFLINE: "1",
      });
      expect(output).toEqual(fromFiles);
    }, 180_000);
  });
});
