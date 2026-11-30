// Runs index.ts with Bun against the fake Hub (skipped when `bun` is not installed).

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { hasCommand, run, skipReason, TEST_PROMPT, testEnvironment } from "../shared/node-test-utils.mjs";

const skip = hasCommand("bun") ? skipReason() : "bun is not installed";

test("runs the simple API with Bun", { skip, timeout: 300_000 }, async () => {
  const environment = await testEnvironment();
  try {
    const { code, stdout } = await run("bun", ["index.ts", TEST_PROMPT], {
      cwd: fileURLToPath(new URL(".", import.meta.url)),
      env: environment.env,
    });
    assert.equal(code, 0);
    assert.match(stdout, /Paris/);
    assert.ok(stdout.trim().split("\n").length >= 2, stdout);
  } finally {
    await environment.close();
  }
});
