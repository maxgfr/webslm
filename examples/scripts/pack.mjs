// Packs webslm and webslm-react with `pnpm pack` into examples/.tarballs/
// (webslm.tgz, webslm-react.tgz), the files the examples install: what npm
// would publish, not the workspace sources. Also unpacks webslm into
// .tarballs/webslm/ for the CDN example, which serves it as static files.
//
// Run after `cargo xtask build-wasm --release` and building both packages
// (`pnpm --filter webslm --filter webslm-react build` at the repository root).

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../", import.meta.url));
const out = fileURLToPath(new URL("../.tarballs/", import.meta.url));

const required = [
  "packages/webslm/dist/index.js",
  "packages/webslm-react/dist/index.js",
  ...["simd", "relaxed", "threads"].map((f) => `packages/webslm/wasm/${f}/webslm_wasm_bg.wasm`),
];
const missing = required.filter((path) => !existsSync(join(root, path)));
if (missing.length > 0) {
  console.error(`missing build outputs:\n  ${missing.join("\n  ")}`);
  console.error(
    "run `cargo xtask build-wasm --release` and `pnpm --filter webslm --filter webslm-react build` first",
  );
  process.exit(1);
}

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

for (const name of ["webslm", "webslm-react"]) {
  const scratch = mkdtempSync(join(tmpdir(), "webslm-pack-"));
  execFileSync("pnpm", ["pack", "--pack-destination", scratch], {
    cwd: join(root, "packages", name),
    stdio: ["ignore", "ignore", "inherit"],
  });
  const tarball = readdirSync(scratch).find((file) => file.endsWith(".tgz"));
  if (tarball === undefined) throw new Error(`pnpm pack produced no tarball for ${name}`);
  renameSync(join(scratch, tarball), join(out, `${name}.tgz`));
  rmSync(scratch, { recursive: true, force: true });
  console.log(`packed ${name} (${tarball}) into .tarballs/${name}.tgz`);
}

// The package as a CDN serves it: the published files, unbundled.
mkdirSync(join(out, "webslm"));
execFileSync("tar", ["-xzf", join(out, "webslm.tgz"), "-C", join(out, "webslm"), "--strip-components=1"]);
