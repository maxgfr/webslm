// Packs webslm and webslm-react with `pnpm pack` into examples/.tarballs/
// (webslm.tgz, webslm-react.tgz), the files the examples install: what npm
// would publish, not the workspace sources. Also unpacks webslm into
// .tarballs/webslm/ for the CDN example, which serves it as static files.
//
// The platform packages of the native engine that were built
// (`cargo xtask build-native --release` writes
// packages/native/<platform>/webslm.<platform>.node) are packed into
// .tarballs/native/; ../.pnpmfile.cjs adds them to webslm's optional
// dependencies at install, as the published webslm lists them, so the
// examples run on the native engine in Node where one is built.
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

// The native engine's platform packages that were built.
const nativeRoot = join(root, "packages", "native");
mkdirSync(join(out, "native"));
for (const platform of existsSync(nativeRoot) ? readdirSync(nativeRoot) : []) {
  const dir = join(nativeRoot, platform);
  if (!existsSync(join(dir, `webslm.${platform}.node`))) continue;
  const scratch = mkdtempSync(join(tmpdir(), "webslm-pack-"));
  execFileSync("npm", ["pack", "--pack-destination", scratch], { cwd: dir, stdio: ["ignore", "ignore", "inherit"] });
  const tarball = readdirSync(scratch).find((file) => file.endsWith(".tgz"));
  if (tarball === undefined) throw new Error(`npm pack produced no tarball for ${platform}`);
  renameSync(join(scratch, tarball), join(out, "native", `${platform}.tgz`));
  rmSync(scratch, { recursive: true, force: true });
  console.log(`packed @webslm/native-${platform} into .tarballs/native/${platform}.tgz`);
}

// The package as a CDN serves it: the published files, unbundled.
mkdirSync(join(out, "webslm"));
execFileSync("tar", ["-xzf", join(out, "webslm.tgz"), "-C", join(out, "webslm"), "--strip-components=1"]);
