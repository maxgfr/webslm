// Runs every example's test, one at a time (each loads a model; never two
// at once). `node scripts/test-all.mjs express hono` runs a subset.
//
// Expects the tarballs (scripts/pack.mjs) to be installed (`pnpm install`)
// and the browsers of Playwright (`pnpm --dir vite-vanilla exec playwright
// install chromium`). Bun and Deno tests are skipped when the command is
// missing, the openai-client test when no `webslm` binary is found.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const ALL = ["express", "hono", "openai-client", "bun", "deno", "vite-vanilla", "webpack5", "cdn", "nextjs"];
const selected = process.argv.length > 2 ? process.argv.slice(2) : ALL;

const failed = [];
for (const name of selected) {
  if (!ALL.includes(name)) throw new Error(`unknown example ${name} (expected ${ALL.join(", ")})`);
  console.log(`\n=== ${name} ===`);
  const cwd = `${root}${name}`;
  // Deno's example has no package.json: it imports npm:webslm itself.
  const command = existsSync(`${cwd}/package.json`)
    ? ["pnpm", ["run", "test"]]
    : [process.execPath, ["--test", "test.mjs"]];
  const result = spawnSync(command[0], command[1], { cwd, stdio: "inherit" });
  if (result.status !== 0) failed.push(name);
}

if (failed.length > 0) {
  console.error(`\nfailed: ${failed.join(", ")}`);
  process.exit(1);
}
console.log(`\nall passed: ${selected.join(", ")}`);
