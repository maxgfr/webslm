import { defineConfig, devices } from "@playwright/test";

/**
 * The built page (`vite build`, served by `vite preview`) and the dev server,
 * both cross-origin isolated, with huggingface.co routed to the fake Hub.
 */
export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 300_000,
  expect: { timeout: 30_000 },
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: { ...devices["Desktop Chrome"], trace: "retain-on-failure" },
  projects: [
    { name: "preview", use: { baseURL: "http://127.0.0.1:4310/" } },
    { name: "dev", use: { baseURL: "http://127.0.0.1:4311/" } },
  ],
  webServer: [
    {
      command: "pnpm exec vite preview --host 127.0.0.1 --port 4310 --strictPort",
      url: "http://127.0.0.1:4310/",
      reuseExistingServer: false,
    },
    {
      command: "pnpm exec vite --host 127.0.0.1 --port 4311 --strictPort",
      url: "http://127.0.0.1:4311/",
      reuseExistingServer: false,
    },
    {
      command: "node ../shared/fake-hub.mjs 4320",
      url: "http://127.0.0.1:4320/healthz",
      reuseExistingServer: false,
    },
  ],
});
