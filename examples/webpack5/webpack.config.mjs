import { fileURLToPath } from "node:url";

import HtmlWebpackPlugin from "html-webpack-plugin";

// Cross-origin isolation: lets webslm run its multithreaded WebAssembly build
// (SharedArrayBuffer). Without these headers it runs single-threaded.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/** @type {import("webpack").Configuration} */
export default {
  mode: process.env.NODE_ENV === "development" ? "development" : "production",
  entry: "./src/index.js",
  output: {
    path: fileURLToPath(new URL("dist/", import.meta.url)),
    filename: "[name].[contenthash].js",
    clean: true,
  },
  // No configuration is needed for webslm itself: webpack 5 emits
  // `new Worker(new URL("./worker.js", import.meta.url))` as a worker chunk
  // and `new URL("*.wasm", import.meta.url)` as asset files.
  plugins: [new HtmlWebpackPlugin({ template: "./src/index.html" })],
  devServer: { headers: isolation, port: 8080 },
  performance: { hints: false },
};
