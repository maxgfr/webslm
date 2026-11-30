// Runs a `wasm32-wasip1` program under Node's WASI implementation with the
// whole file system visible, so tests and benchmarks built for wasm32 read
// the same checkpoints as native builds.
//
// Usage: node scripts/wasi/run.mjs <module.wasm> [args...]
// Also used as the Cargo runner for `cargo test --target wasm32-wasip1`
// (see `cargo xtask test-wasm`).

import { readFile } from "node:fs/promises";
import process from "node:process";
import { WASI } from "node:wasi";

const [modulePath, ...args] = process.argv.slice(2);
if (!modulePath) {
  console.error("usage: run.mjs <module.wasm> [args...]");
  process.exit(2);
}

const wasi = new WASI({
  version: "preview1",
  args: [modulePath, ...args],
  env: process.env,
  preopens: { "/": "/" },
  returnOnExit: true,
});
const module = await WebAssembly.compile(await readFile(modulePath));
const instance = await WebAssembly.instantiate(module, wasi.getImportObject());
process.exitCode = wasi.start(instance);
