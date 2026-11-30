import { defineConfig, devices } from "@playwright/test";

/**
 * index.html served as a static file, as is and cross-origin isolated, with
 * jsDelivr and huggingface.co routed to local stand-ins.
 */
export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 300_000,
  expect: { timeout: 30_000 },
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: { ...devices["Desktop Chrome"], trace: "retain-on-failure" },
  projects: [
    { name: "not isolated", use: { baseURL: "http://127.0.0.1:4314/" } },
    { name: "isolated", use: { baseURL: "http://127.0.0.1:4315/" } },
  ],
  webServer: [
    {
      command: "node ../shared/static-server.mjs . 4314",
      url: "http://127.0.0.1:4314/healthz",
      reuseExistingServer: false,
    },
    {
      command: "node ../shared/static-server.mjs . 4315 --isolate",
      url: "http://127.0.0.1:4315/healthz",
      reuseExistingServer: false,
    },
    {
      command: "node ../shared/fake-hub.mjs 4320",
      url: "http://127.0.0.1:4320/healthz",
      reuseExistingServer: false,
    },
  ],
});
