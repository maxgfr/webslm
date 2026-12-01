#!/usr/bin/env node
// Publishes webslm, then webslm-react (it peers on webslm), to npm with
// provenance. Run by the `npm` job of semantic-release.yml, after the release
// set the version, the native engine's assets were attached to its GitHub
// Release and native-manifest.mjs described them, and the WebAssembly and both
// packages were built.
//
// webslm must carry packages/webslm/native-manifest.json for its version: in
// Node it downloads the native engine of its platform from the release and
// checks it against the manifest (see packages/webslm/src/native.ts).
//
// pnpm packs each package: it runs `prepack` (webslm checks that the three
// wasm flavours are there) and rewrites `workspace:` ranges. npm publishes the
// tarball, so its trusted publishing (OIDC, npm >= 11.5.1) signs in from
// GitHub Actions without a token. A version already on npm is skipped, so a
// release that failed half-way can be finished by running this again.

import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { PACKAGES } from "./bump-version.mjs";

/** Fails unless `<pkgDir>/native-manifest.json` describes `version`. */
export function checkNativeManifest(pkgDir, version) {
  let manifest;
  try {
    manifest = JSON.parse(readFileSync(join(pkgDir, "native-manifest.json"), "utf8"));
  } catch {
    throw new Error(
      `${pkgDir}/native-manifest.json is missing: run \`node scripts/release/native-manifest.mjs ${version} --from-release\` (or --from-dir <artifacts>)`,
    );
  }
  if (manifest.version !== version) {
    throw new Error(`native-manifest.json describes ${manifest.version}, the package is ${version}`);
  }
}

const ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));

function isPublished(name, version) {
  try {
    const out = execFileSync("npm", ["view", `${name}@${version}`, "version"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    });
    return out.trim() === version;
  } catch {
    return false;
  }
}

function main() {
  const npmVersion = execFileSync("npm", ["--version"], { encoding: "utf8" }).trim();
  const [major, minor, patch] = npmVersion.split(".").map(Number);
  if (major < 11 || (major === 11 && (minor < 5 || (minor === 5 && patch < 1)))) {
    throw new Error(`npm ${npmVersion} cannot use trusted publishing: npm >= 11.5.1 is required`);
  }

  for (const dir of PACKAGES) {
    const pkgDir = join(ROOT, dir);
    const { name, version } = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));
    if (isPublished(name, version)) {
      console.log(`${name}@${version} is already on npm`);
      continue;
    }
    if (name === "webslm") checkNativeManifest(pkgDir, version);
    const out = mkdtempSync(join(tmpdir(), `${name}-`));
    try {
      execFileSync("pnpm", ["pack", "--pack-destination", out], { cwd: pkgDir, stdio: "inherit" });
      const tarballs = readdirSync(out).filter((file) => file.endsWith(".tgz"));
      if (tarballs.length !== 1) throw new Error(`pnpm pack wrote ${tarballs.length} tarballs for ${name}`);
      execFileSync("npm", ["publish", join(out, tarballs[0]), "--provenance", "--access", "public"], {
        cwd: pkgDir,
        stdio: "inherit",
      });
      console.log(`published ${name}@${version}`);
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
