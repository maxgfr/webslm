# webslm with Deno

Deno 2 imports webslm straight from npm, with no `package.json` and no install step. [`examples/deno`](../examples/deno) is tested in CI (with `npm:webslm` resolved from a local registry until the package is published).

```ts
// main.ts
import { ask, stream } from "npm:webslm@^0.4.0";

const encoder = new TextEncoder();
for await (const text of stream("What is the capital of France?", { model: "HuggingFaceTB/SmolLM2-135M-Instruct" })) {
  await Deno.stdout.write(encoder.encode(text));
}
console.log(await ask("Name one planet of the solar system."));
```

```sh
deno run --allow-env --allow-read --allow-write --allow-net --allow-sys main.ts
```

The permissions: `--allow-net` for the Hugging Face downloads, `--allow-read` and `--allow-write` for the model cache and webslm's own files, `--allow-env` for its settings (`WEBSLM_CACHE_DIR`, `WEBSLM_OFFLINE`, `HF_ENDPOINT`), `--allow-sys` for the CPU count (the size of the thread pool).

Deno runs the WebAssembly engine. The native engine of Node (a Node-API addon, see [the package README](../packages/webslm/README.md#native-engine-in-node)) loads in Deno with `backend: "native"` in the load options and `--allow-ffi`, when Deno installed the platform package (`nodeModulesDir`, or the default npm cache).

The example's `deno.json` sets `"nodeModulesDir": "none"`, so that Deno keeps npm packages in its global cache even when a `package.json` sits in a parent directory. For a `files` source of a few hundred megabytes, pass `worker: false` (Deno's `worker_threads` cannot copy buffers that large); Hub models are not affected.
