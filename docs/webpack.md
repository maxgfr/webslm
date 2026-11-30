# webslm with webpack 5

webpack 5 needs no configuration for webslm: it emits webslm's `new Worker(new URL("./worker.js", import.meta.url))` (and the thread pool's worker) as worker chunks and `new URL("*.wasm", import.meta.url)` as asset files. [`examples/webpack5`](../examples/webpack5) is a plain JavaScript page, tested with the production build served as static files and with `webpack serve`.

```sh
npm install webslm
```

```js
// webpack.config.mjs
import HtmlWebpackPlugin from "html-webpack-plugin";

export default {
  entry: "./src/index.js",
  plugins: [new HtmlWebpackPlugin({ template: "./src/index.html" })],
  // Optional: cross-origin isolation, for the multithreaded CPU build.
  devServer: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
};
```

```js
// src/index.js
import { load } from "webslm";

const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct");
console.log(await llm.ask("Write a haiku about the sea"));
```

As with any bundler, the production host must send the two isolation headers for the multithreaded build (see [Vite](vite.md#cross-origin-isolation-in-production)); without them webslm runs single-threaded.

Next.js with `--webpack` is covered in the [Next.js guide](nextjs.md).
