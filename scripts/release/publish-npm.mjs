#!/usr/bin/env node
// Publishes webslm, then webslm-react (it peers on webslm), to npm with
// provenance. Run by semantic-release (publish step) after the prepare step
// set the version and built the WebAssembly and both packages.
//
// The published webslm lists the platform packages of the native engine
// (`@webslm/native-<platform>`, same version) as optional dependencies: they
// are added to its package.json for the pack only. The platform packages are
// published by a later job of the release workflow (publish-native.mjs);
// until they are, installing webslm skips them and it runs on WebAssembly.
//
// pnpm packs each package: it runs `prepack` (webslm checks that the three
// wasm flavours are there) and rewrites `workspace:` ranges. npm publishes the
// tarball, so its trusted publishing (OIDC, npm >= 11.5.1) signs in from
// GitHub Actions without a token. A version already on npm is skipped, so a
// release that failed half-way can be finished by running this again.

import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { PACKAGES, withNativeOptionalDependencies } from "./bump-version.mjs";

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
  const out = mkdtempSync(join(tmpdir(), `${name}-`));
  const manifest = join(pkgDir, "package.json");
  const original = readFileSync(manifest, "utf8");
  try {
    if (name === "webslm") writeFileSync(manifest, withNativeOptionalDependencies(original, version));
    execFileSync("pnpm", ["pack", "--pack-destination", out], { cwd: pkgDir, stdio: "inherit" });
    writeFileSync(manifest, original);
    const tarballs = readdirSync(out).filter((file) => file.endsWith(".tgz"));
    if (tarballs.length !== 1) throw new Error(`pnpm pack wrote ${tarballs.length} tarballs for ${name}`);
    execFileSync("npm", ["publish", join(out, tarballs[0]), "--provenance", "--access", "public"], {
      cwd: pkgDir,
      stdio: "inherit",
    });
    console.log(`published ${name}@${version}`);
  } finally {
    writeFileSync(manifest, original);
    rmSync(out, { recursive: true, force: true });
  }
}
