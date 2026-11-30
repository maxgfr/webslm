// Checks the WebAssembly builds in wasm/<flavour>/ (`cargo xtask build-wasm`).
//
//   node scripts/wasm-flavours.mjs placeholders   (part of `pnpm build`)
//
// The `simd` build is required: its bindings type the package. For every
// other flavour that was not built (`relaxed`, or `threads`, which needs a
// nightly Rust toolchain), writes a placeholder module in its place, so that
// the package compiles and bundlers (Vite, webpack, Turbopack) resolve every
// import. At run time, asking for a missing flavour fails with
// UNSUPPORTED_DEVICE and the automatic choice skips it (see
// src/wasm-flavour.ts).
//
//   node scripts/wasm-flavours.mjs check   (prepack: `pnpm pack`, publishing)
//
// Fails unless all three flavours are real builds: the published package
// always ships them.

import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export const FLAVOURS = ["simd", "relaxed", "threads"];

/** Marker in the first line of every placeholder module. */
export const PLACEHOLDER_MARKER = "webslm: placeholder for a WebAssembly build that was not built";

/** Files of a real build, relative to wasm/<flavour>/. */
const BUILD_FILES = ["webslm_wasm.js", "webslm_wasm.d.ts", "webslm_wasm_bg.wasm", "webslm_wasm_bg.wasm.d.ts"];

const BUILD_COMMAND = (flavour) => `cargo xtask build-wasm --release --flavours ${flavour}`;

/** The state of one flavour under `wasmDir`: "built", "placeholder" or "missing". */
export function flavourState(wasmDir, flavour) {
  const bindings = new URL(`${flavour}/webslm_wasm.js`, wasmDir);
  if (!existsSync(bindings)) return "missing";
  if (readFileSync(bindings, "utf8").startsWith(`// ${PLACEHOLDER_MARKER}`)) return "placeholder";
  return "built";
}

/** The placeholder module of `flavour` and its declarations. */
export function placeholderFiles(flavour) {
  const js = `// ${PLACEHOLDER_MARKER}.
// The "${flavour}" flavour was not built when this copy of webslm was
// packaged; build it with \`${BUILD_COMMAND(flavour)}\`, then
// rebuild the package. webslm detects this module (\`missingFlavour\`) and
// reports UNSUPPORTED_DEVICE, or picks another build automatically.

export const missingFlavour = ${JSON.stringify(flavour)};

export default function init() {
  return Promise.reject(
    new Error(${JSON.stringify(`the "${flavour}" WebAssembly build of webslm is not installed`)}),
  );
}
`;
  const dts = `// ${PLACEHOLDER_MARKER}.
export declare const missingFlavour: ${JSON.stringify(flavour)};
export default function init(): Promise<never>;
`;
  return { "webslm_wasm.js": js, "webslm_wasm.d.ts": dts };
}

/**
 * Writes placeholders for the flavours that were not built; returns what it
 * did, per flavour. Throws when `simd` is missing.
 */
export function writePlaceholders(wasmDir) {
  if (flavourState(wasmDir, "simd") !== "built") {
    throw new Error(
      `the "simd" WebAssembly build is missing (wasm/simd/): run \`${BUILD_COMMAND("simd")}\` ` +
        "(or `cargo xtask build-wasm --release` for all three builds) before building the package",
    );
  }
  const report = {};
  for (const flavour of FLAVOURS) {
    const state = flavourState(wasmDir, flavour);
    report[flavour] = state;
    if (state !== "missing") continue;
    const dir = new URL(`${flavour}/`, wasmDir);
    mkdirSync(dir, { recursive: true });
    for (const [file, content] of Object.entries(placeholderFiles(flavour))) {
      writeFileSync(new URL(file, dir), content);
    }
    report[flavour] = "placeholder written";
  }
  return report;
}

/** The problems that keep the package from being published (empty when none). */
export function packProblems(wasmDir) {
  const problems = [];
  for (const flavour of FLAVOURS) {
    const state = flavourState(wasmDir, flavour);
    if (state !== "built") {
      problems.push(`wasm/${flavour}/ is ${state === "missing" ? "missing" : "a placeholder"}`);
      continue;
    }
    for (const file of BUILD_FILES) {
      if (!existsSync(new URL(`${flavour}/${file}`, wasmDir))) problems.push(`wasm/${flavour}/${file} is missing`);
    }
  }
  return problems;
}

function main(command) {
  const wasmDir = new URL("../wasm/", import.meta.url);
  if (command === "placeholders") {
    const report = writePlaceholders(wasmDir);
    for (const [flavour, state] of Object.entries(report)) {
      if (state !== "built") console.warn(`webslm: wasm/${flavour}/: ${state} (not built)`);
    }
    return;
  }
  if (command === "check") {
    const problems = packProblems(wasmDir);
    if (problems.length > 0) {
      console.error(`webslm: the package must ship the three WebAssembly builds:\n  ${problems.join("\n  ")}`);
      console.error("run `cargo xtask build-wasm --release` (all three flavours), then `pnpm --filter webslm build`");
      process.exit(1);
    }
    return;
  }
  console.error("usage: node scripts/wasm-flavours.mjs placeholders|check");
  process.exit(2);
}

if (process.argv[1] !== undefined && fileURLToPath(import.meta.url) === realpathSync(process.argv[1])) {
  try {
    main(process.argv[2]);
  } catch (error) {
    console.error(`webslm: ${error instanceof Error ? error.message : String(error)}`);
    process.exit(1);
  }
}
