# webslm with Vite

[`examples/vite-vanilla`](../examples/vite-vanilla) is a plain TypeScript page (no framework); the [demo](../apps/demo) uses React. Both are tested with `vite build` + `vite preview` and with the dev server.

```sh
npm install webslm
```

```ts
// vite.config.ts
import { defineConfig } from "vite";

const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  // Keep webslm out of dependency pre-bundling, so that its workers and
  // .wasm files stay next to its modules.
  optimizeDeps: { exclude: ["webslm"] },
  // The engine worker is an ES module.
  worker: { format: "es" },
  // Optional: cross-origin isolation, for the multithreaded CPU build.
  server: { headers: isolation },
  preview: { headers: isolation },
});
```

```ts
// src/main.ts
import { load } from "webslm";

const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct", {
  onProgress: (p) => console.log(p.phase, p.overallLoadedBytes, p.overallTotalBytes),
});
console.log(llm.info.backend); // "WebGPU (...)", or "CPU (wasm, relaxed SIMD, 8 threads)"
for await (const text of llm.stream("Write a haiku about the sea")) document.body.append(text);
```

`vite build` emits the engine worker, the thread pool's worker and the three WebAssembly builds (`simd`, `relaxed`, `threads`) as assets; each page downloads only the build its browser runs.

## Cross-origin isolation in production

The `server` and `preview` headers only apply to Vite's own servers. Where the site is hosted, send the same two headers (Netlify `_headers`, Vercel `vercel.json`, nginx `add_header`...). Hosts that cannot send headers, such as GitHub Pages, can use [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker), as the demo does. Without isolation webslm runs single-threaded on the CPU; WebGPU is not affected. `require-corp` blocks cross-origin images, scripts and iframes that do not send CORS or `Cross-Origin-Resource-Policy` headers.
