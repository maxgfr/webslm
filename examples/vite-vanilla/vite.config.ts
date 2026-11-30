import { defineConfig } from "vite";

// Cross-origin isolation: lets webslm run its multithreaded WebAssembly build
// (SharedArrayBuffer). Without these headers it runs single-threaded.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  server: { headers: isolation },
  preview: { headers: isolation },
  // Keep webslm out of dependency pre-bundling, so that its
  // `new Worker(new URL("./worker.js", import.meta.url))` and
  // `new URL("*.wasm", import.meta.url)` stay relative to its own files.
  optimizeDeps: { exclude: ["webslm"] },
  // The engine worker is an ES module (it imports the WebAssembly bindings).
  worker: { format: "es" },
});
