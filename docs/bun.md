# webslm with Bun

webslm runs in Bun as in Node: a plain script, no bundler, no setup. [`examples/bun`](../examples/bun) is tested in CI.

```sh
bun add webslm
```

```ts
// index.ts
import { ask, stream } from "webslm";

for await (const text of stream("What is the capital of France?", { model: "HuggingFaceTB/SmolLM2-135M-Instruct" })) {
  process.stdout.write(text);
}
console.log(await ask("Name one planet of the solar system."));
```

```sh
bun index.ts
```

Bun loads the native engine through its Node-API support when the platform package is installed (`bun add webslm` installs it: `CPU (native, ...)` or `GPU (native, ...)` in `info().backend`), else the WebAssembly engine runs in a worker with its thread pool (up to 8 threads, `CPU (wasm, relaxed SIMD, 8 threads)`). The cache and environment variables are those of Node: `WEBSLM_CACHE_DIR` (default `~/.cache/webslm`), `WEBSLM_OFFLINE`, `HF_ENDPOINT`; gated models take a `token` option.

For an HTTP server, the [Hono example](node-servers.md#hono) runs on Bun with `export default app` in place of `serve(...)`.
