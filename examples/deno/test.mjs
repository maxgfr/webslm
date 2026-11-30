// Runs main.ts with Deno against the fake Hub (skipped when `deno` is not
// installed). `npm:webslm` resolves to the packed tarball through a local
// registry, with a throw-away DENO_DIR.

import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { startFakeRegistry } from "../shared/fake-registry.mjs";
import { hasCommand, run, skipReason, TEST_PROMPT, testEnvironment } from "../shared/node-test-utils.mjs";

const skip = hasCommand("deno") ? skipReason() : "deno is not installed";

test("runs the simple API with Deno from npm:webslm", { skip, timeout: 300_000 }, async () => {
  const environment = await testEnvironment();
  const registry = await startFakeRegistry();
  const denoDir = mkdtempSync(join(tmpdir(), "webslm-deno-"));
  try {
    const permissions = ["--allow-env", "--allow-read", "--allow-write", "--allow-net", "--allow-sys"];
    const { code, stdout } = await run("deno", ["run", ...permissions, "--no-lock", "main.ts", TEST_PROMPT], {
      cwd: fileURLToPath(new URL(".", import.meta.url)),
      env: { ...environment.env, DENO_DIR: denoDir, NPM_CONFIG_REGISTRY: `${registry.url}/` },
    });
    assert.equal(code, 0);
    assert.match(stdout, /Paris/);
    assert.ok(stdout.trim().split("\n").length >= 2, stdout);
  } finally {
    rmSync(denoDir, { recursive: true, force: true });
    await registry.close();
    await environment.close();
  }
});
