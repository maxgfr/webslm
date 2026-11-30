import { defineConfig, devices } from "@playwright/test";

/**
 * The production build (`webpack`, served as static files) and the dev
 * server (`webpack serve`), both cross-origin isolated, with huggingface.co
 * routed to the fake Hub.
 */
export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 300_000,
  expect: { timeout: 30_000 },
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: { ...devices["Desktop Chrome"], trace: "retain-on-failure" },
  projects: [
    { name: "build", use: { baseURL: "http://127.0.0.1:4312/" } },
    { name: "dev", use: { baseURL: "http://127.0.0.1:4313/" } },
  ],
  webServer: [
    {
      command: "node ../shared/static-server.mjs dist 4312 --isolate",
      url: "http://127.0.0.1:4312/healthz",
      reuseExistingServer: false,
    },
    {
      command: "pnpm dev --host 127.0.0.1 --port 4313 --no-open",
      url: "http://127.0.0.1:4313/",
      reuseExistingServer: false,
    },
    {
      command: "node ../shared/fake-hub.mjs 4320",
      url: "http://127.0.0.1:4320/healthz",
      reuseExistingServer: false,
    },
  ],
});
