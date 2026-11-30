// Builds and tests the app in each mode, one after the other:
//
//   turbopack  next build, then next start (Turbopack is Next's default bundler)
//   webpack    next build --webpack, then next start
//   dev        next dev (Turbopack)
//
// NEXT_MODES=turbopack,dev limits the run. Each mode starts with an empty
// model cache, so the route handlers download the model again.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const cwd = fileURLToPath(new URL("../", import.meta.url));
const MODES = {
  turbopack: { build: ["next", "build"], serve: "start" },
  webpack: { build: ["next", "build", "--webpack"], serve: "start" },
  dev: { build: undefined, serve: "dev" },
};
const selected = (process.env.NEXT_MODES ?? Object.keys(MODES).join(",")).split(",");

function run(args, env = {}) {
  console.log(`\n$ ${args.join(" ")}`);
  const result = spawnSync("pnpm", ["exec", ...args], {
    cwd,
    stdio: "inherit",
    env: { ...process.env, NEXT_TELEMETRY_DISABLED: "1", ...env },
  });
  if (result.status !== 0) process.exit(result.status ?? 1);
}

for (const name of selected) {
  const mode = MODES[name];
  if (mode === undefined) throw new Error(`unknown mode ${name} (expected ${Object.keys(MODES).join(", ")})`);
  console.log(`\n=== Next.js: ${name} ===`);
  rmSync(join(cwd, ".next"), { recursive: true, force: true });
  if (mode.build !== undefined) run(mode.build);
  const cache = mkdtempSync(join(tmpdir(), "webslm-nextjs-cache-"));
  try {
    run(["playwright", "test"], { E2E_NEXT_MODE: mode.serve, WEBSLM_CACHE_DIR: cache });
  } finally {
    rmSync(cache, { recursive: true, force: true });
  }
}
