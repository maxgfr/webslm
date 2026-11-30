// Starts `webslm serve` on SmolLM2-135M (downloaded from the fake Hub) and
// runs index.ts against it. The binary is WEBSLM_BIN, else the workspace's
// target/release/webslm (`cargo build --release -p webslm-cli`), else
// `webslm` on the PATH.

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  hasCommand,
  run,
  skipReason,
  startServer,
  stop,
  TEST_MODEL,
  TEST_PROMPT,
  testEnvironment,
} from "../shared/node-test-utils.mjs";

const built = fileURLToPath(new URL("../../target/release/webslm", import.meta.url));
const binary = process.env.WEBSLM_BIN ?? (existsSync(built) ? built : "webslm");
const skip = hasCommand(binary)
  ? skipReason()
  : `no webslm binary: build it with \`cargo build --release -p webslm-cli\` or set WEBSLM_BIN`;

test("the openai client talks to webslm serve", { skip, timeout: 300_000 }, async () => {
  const environment = await testEnvironment();
  const { child, url } = await startServer(
    binary,
    ["serve", TEST_MODEL, "--host", "127.0.0.1", "--port", "0", "--threads", "2", "--api-key", "test-key"],
    { env: environment.env, ready: /serving .* on (http:\/\/[\w.:-]+)/ },
  );
  try {
    const { code, stdout } = await run(process.execPath, ["index.ts", TEST_PROMPT], {
      cwd: fileURLToPath(new URL(".", import.meta.url)),
      env: { ...environment.env, OPENAI_BASE_URL: `${url}/v1`, WEBSLM_API_KEY: "test-key" },
    });
    assert.equal(code, 0);
    assert.match(stdout, /Paris/);
    assert.ok(stdout.trim().split("\n").length >= 2, stdout);

    const refused = await fetch(`${url}/v1/models`);
    assert.equal(refused.status, 401);
  } finally {
    await stop(child);
    await environment.close();
  }
});
