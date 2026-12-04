import { fileURLToPath } from "node:url";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/** Cross-origin isolation headers, mirrored by coi-serviceworker on GitHub Pages. */
const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  // Served from https://maxgfr.github.io/webslm/.
  base: "/webslm/",
  plugins: [react()],
  server: { headers: isolationHeaders },
  preview: { headers: isolationHeaders },
  // Keep `new Worker(new URL("./worker.js", import.meta.url))` and
  // `new URL("*.wasm", import.meta.url)` in webslm intact so Vite emits the
  // worker and the wasm module as assets.
  optimizeDeps: { exclude: ["webslm"] },
  // The engine worker is an ES module.
  worker: { format: "es" },
  build: {
    target: "es2022",
    // The chat demo, the AI SDK example page, the image generation page and
    // the browser benchmark.
    rolldownOptions: {
      input: {
        main: fileURLToPath(new URL("index.html", import.meta.url)),
        aiSdk: fileURLToPath(new URL("ai-sdk.html", import.meta.url)),
        images: fileURLToPath(new URL("images.html", import.meta.url)),
        bench: fileURLToPath(new URL("bench.html", import.meta.url)),
      },
    },
  },
});
