# webslm from a CDN

A page with no build step can import webslm from [jsDelivr](https://www.jsdelivr.com/), which serves the npm package's files as published: the module, its worker and the WebAssembly builds next to it. [`examples/cdn`](../examples/cdn) is such a page.

```html
<script type="importmap">
  { "imports": { "webslm": "https://cdn.jsdelivr.net/npm/webslm@0.15/dist/index.js" } }
</script>
<script type="module">
  import { load } from "webslm";

  const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct");
  document.body.append(await llm.ask("Write a haiku about the sea"));
</script>
```

Pin an exact version (`webslm@0.15.0`) in production. `https://unpkg.com/webslm@0.15/dist/index.js` serves the same files.

Browsers refuse to start a worker from a script of another origin; webslm then starts a same-origin `blob:` worker that imports its worker script from the CDN (jsDelivr sends CORS headers), for the engine and for its thread pool alike. Cross-origin isolated pages work too, since jsDelivr also sends `Cross-Origin-Resource-Policy: cross-origin`: with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` on the page, the CPU backend runs multithreaded.

[esm.sh](https://esm.sh) rewrites and bundles the modules it serves, so the worker and `.wasm` files webslm loads next to its own modules may not be where it looks for them; it is not supported for now. Use jsDelivr or unpkg.

## How it is tested

The example's test (`examples/cdn/e2e/cdn.spec.ts`) checks the package of the checkout rather than the one on npm: it serves the packed package (`npm pack`, unpacked) in place of `https://cdn.jsdelivr.net/npm/webslm@0.15/`, from that origin, so the page loads the worker and the WebAssembly from another origin exactly as it does from jsDelivr, with and without cross-origin isolation.
