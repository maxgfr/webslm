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
  // Keep `new URL("*.wasm", import.meta.url)` in the webslm bindings intact.
  optimizeDeps: { exclude: ["webslm"] },
  build: { target: "es2022" },
});
