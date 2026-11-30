import { tmpdir } from "node:os";
import { join } from "node:path";

import { defineConfig, devices } from "@playwright/test";

/**
 * The app served by `next start` (after `next build` or `next build
 * --webpack`) or `next dev`, as E2E_NEXT_MODE says (`start` by default; see
 * scripts/test.mjs). Browsers reach huggingface.co through the fake Hub
 * (routed), and so does the server (HF_ENDPOINT), with a fresh model cache.
 */
const mode = process.env.E2E_NEXT_MODE ?? "start";
const port = 4316;

export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 300_000,
  expect: { timeout: 60_000 },
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: {
    ...devices["Desktop Chrome"],
    baseURL: `http://127.0.0.1:${port}/`,
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: `pnpm exec next ${mode === "dev" ? "dev" : "start"} --hostname 127.0.0.1 --port ${port}`,
      url: `http://127.0.0.1:${port}/`,
      timeout: 180_000,
      reuseExistingServer: false,
      stdout: "pipe",
      env: {
        HF_ENDPOINT: "http://127.0.0.1:4320",
        WEBSLM_CACHE_DIR: process.env.WEBSLM_CACHE_DIR ?? join(tmpdir(), "webslm-nextjs-e2e-cache"),
        NEXT_TELEMETRY_DISABLED: "1",
      },
    },
    {
      command: "node ../shared/fake-hub.mjs 4320",
      url: "http://127.0.0.1:4320/healthz",
      reuseExistingServer: false,
    },
  ],
});
