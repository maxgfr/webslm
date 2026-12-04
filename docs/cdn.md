# webslm from a CDN

A page with no build step can import webslm from [jsDelivr](https://www.jsdelivr.com/), which serves the npm package's files as published: the module, its worker and the WebAssembly builds next to it. [`examples/cdn`](../examples/cdn) is such a page.

```html
<script type="importmap">
  { "imports": { "webslm": "https://cdn.jsdelivr.net/npm/webslm@0.18/dist/index.js" } }
</script>
<script type="module">
  import { load } from "webslm";

  const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct");
  document.body.append(await llm.ask("Write a haiku about the sea"));
</script>
```

Pin an exact version (`webslm@0.18.0`) in production. `https://unpkg.com/webslm@0.18/dist/index.js` serves the same files.

Browsers refuse to start a worker from a script of another origin; webslm then starts a same-origin `blob:` worker that imports its worker script from the CDN (jsDelivr sends CORS headers), for the engine and for its thread pool alike. Cross-origin isolated pages work too, since jsDelivr also sends `Cross-Origin-Resource-Policy: cross-origin`: with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` on the page, the CPU backend runs multithreaded.

## esm.sh

[esm.sh](https://esm.sh) works too, with its default URL:

```html
<script type="importmap">
  { "imports": { "webslm": "https://esm.sh/webslm@0.18.0" } }
</script>
```

esm.sh does not serve the package's files as published: it rebuilds each module of `dist/` into `/webslm@<version>/es2022/dist/<name>.mjs`, and answers `dist/worker.js` and `dist/pool-worker.js` there with small modules that re-export the rebuilt ones. The modules keep their places relative to each other, so what webslm resolves against `import.meta.url` is still found: the worker (`./worker.js`, started through a same-origin `blob:` worker as from jsDelivr), the thread pool's worker (`./pool-worker.js`), the WebAssembly bindings (`../wasm/<flavour>/webslm_wasm.mjs`, rebuilt the same way) and the `.wasm` files next to them, which esm.sh redirects (301) to the package's own files, with CORS headers. esm.sh sends no `Cross-Origin-Resource-Policy` header, but cross-origin isolated pages still work: modules, worker imports and the `.wasm` fetch are CORS requests, which `Cross-Origin-Embedder-Policy: require-corp` accepts, so the `threads` build runs multithreaded there as well.

Do not add `?bundle` (or `?standalone`): esm.sh then serves the whole package as one file, `/webslm@<version>/es2022/webslm.bundle.mjs`, next to which there is no `worker.js`, and `load()` fails with `the webslm worker failed`. jsDelivr and unpkg serve the files as published and have no such variants.

## How it is tested

The example's test (`examples/cdn/e2e/cdn.spec.ts`) checks the package of the checkout rather than the one on npm: it serves the packed package (`npm pack`, unpacked) in place of `https://cdn.jsdelivr.net/npm/webslm@0.18/`, from that origin, so the page loads the worker and the WebAssembly from another origin exactly as it does from jsDelivr, with and without cross-origin isolation. esm.sh builds what it serves from npm, so it cannot serve the checkout: a second test answers the module the page's import map names with a re-export of `https://esm.sh/webslm@<version>` (the version the page pins), so that every other module, the workers and the WebAssembly come from esm.sh, and checks that the published package answers, with and without cross-origin isolation; it is skipped when esm.sh cannot be reached or does not have the pinned version yet (between a release commit and its publication on npm).
