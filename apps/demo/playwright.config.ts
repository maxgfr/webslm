import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests of the built demo (`pnpm build` first). Hugging Face is
 * replaced by `e2e/fixture-server.mjs`, which serves `fixtures/cache/`, so
 * no network access is needed.
 */
export default defineConfig({
  testDir: "e2e",
  // Model loads are CPU-heavy: one at a time. `pnpm test:e2e --project
  // chromium-webgpu` runs the WebGPU tests alone.
  workers: 1,
  fullyParallel: false,
  timeout: 240_000,
  expect: { timeout: 30_000 },
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: {
    baseURL: "http://127.0.0.1:4173/webslm/",
    // The preview server sends COOP/COEP itself; the service worker would hide
    // requests from `route`.
    serviceWorkers: "block",
    trace: "retain-on-failure",
  },
  projects: [
    { name: "chromium", testIgnore: /webgpu/, use: { ...devices["Desktop Chrome"] } },
    {
      // WebGPU in automated Chromium: the new headless mode (`chromium`
      // channel) with WebGPU forced on. Tests skip when no adapter shows up
      // (e.g. Linux runners without a GPU).
      name: "chromium-webgpu",
      testMatch: /webgpu/,
      use: {
        ...devices["Desktop Chrome"],
        channel: "chromium",
        launchOptions: {
          args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--ignore-gpu-blocklist"],
        },
      },
    },
  ],
  webServer: [
    {
      command: "pnpm exec vite preview --host 127.0.0.1 --port 4173 --strictPort",
      url: "http://127.0.0.1:4173/webslm/",
      reuseExistingServer: !process.env.CI,
    },
    {
      command: "node e2e/fixture-server.mjs 4180",
      url: "http://127.0.0.1:4180/healthz",
      reuseExistingServer: !process.env.CI,
    },
  ],
});
