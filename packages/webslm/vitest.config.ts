import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // The wasm smoke test loads a real model: keep one test file at a time.
    fileParallelism: false,
    testTimeout: 30_000,
  },
});
