#!/usr/bin/env node
// Sets one version everywhere a release needs it: the Cargo workspace
// (`[workspace.package]` in Cargo.toml and the workspace crates in
// Cargo.lock), both npm packages, the platform packages of the native engine
// (`@webslm/native-<platform>`), webslm-react's peer range on webslm, and the
// versions the docs and examples pin. Plain text edits, no build.
//
// semantic-release runs it in its prepare step (.releaserc.json):
//
//   node scripts/release/bump-version.mjs 1.2.3

import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));

/** npm packages, in publishing order. */
export const PACKAGES = ["packages/webslm", "packages/webslm-react"];

/**
 * The platform packages of the native engine (`@webslm/native-<platform>`),
 * published by `publish-native.mjs` with the same version. `webslm` lists
 * them as optional dependencies in the tarball it publishes (see
 * `publish-npm.mjs`), not in the repository, whose lockfile could not
 * resolve versions that are not on npm yet.
 */
export const NATIVE_PACKAGES = [
  "packages/native/darwin-arm64",
  "packages/native/darwin-x64",
  "packages/native/linux-x64-gnu",
  "packages/native/linux-arm64-gnu",
  "packages/native/linux-x64-musl",
  "packages/native/linux-arm64-musl",
  "packages/native/win32-x64-msvc",
];

/** Docs and examples that pin a webslm version (`webslm@^1.2.3`, `webslm@1.2/`). */
export const PINNED_FILES = [
  "docs/cdn.md",
  "docs/deno.md",
  "examples/cdn/index.html",
  "examples/cdn/e2e/cdn.spec.ts",
  "examples/deno/main.ts",
  "packages/webslm/README.md",
];

/** Every file this script may change: the release commit's contents. */
export const VERSIONED_FILES = [
  "Cargo.toml",
  "Cargo.lock",
  ...PACKAGES.map((dir) => `${dir}/package.json`),
  ...NATIVE_PACKAGES.map((dir) => `${dir}/package.json`),
  ...PINNED_FILES,
];

const SEMVER = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;

/**
 * Writes `version` into every versioned file under `root` and returns the
 * files whose contents changed.
 */
export function bumpVersion(root, version) {
  if (!SEMVER.test(version)) {
    throw new Error(`not a semantic version: ${JSON.stringify(version)}`);
  }
  const changed = [];
  const edit = (file, transform) => {
    const path = join(root, file);
    const before = readFileSync(path, "utf8");
    const after = transform(before, file);
    if (after !== before) {
      writeFileSync(path, after);
      changed.push(file);
    }
  };

  edit("Cargo.toml", (text) => setWorkspaceVersion(text, version));
  const crates = workspaceCrates(root);
  edit("Cargo.lock", (text) => setLockVersions(text, crates, version));
  for (const dir of [...PACKAGES, ...NATIVE_PACKAGES]) {
    edit(`${dir}/package.json`, (text) => setPackageVersion(text, version));
  }
  for (const file of PINNED_FILES) {
    edit(file, (text) => setPinnedVersions(text, version));
  }
  return changed;
}

/** Replaces `version` in the `[workspace.package]` table. */
export function setWorkspaceVersion(text, version) {
  const header = "[workspace.package]\n";
  const start = text.indexOf(header);
  if (start === -1) throw new Error("Cargo.toml has no [workspace.package] table");
  const bodyStart = start + header.length;
  const next = text.indexOf("\n[", bodyStart);
  const bodyEnd = next === -1 ? text.length : next + 1;
  const body = text.slice(bodyStart, bodyEnd);
  const line = /^version = "[^"]*"$/m;
  if (!line.test(body)) throw new Error("[workspace.package] has no version");
  return text.slice(0, bodyStart) + body.replace(line, `version = "${version}"`) + text.slice(bodyEnd);
}

/**
 * Names of the workspace members that inherit the workspace version
 * (`version.workspace = true`), from the `members` globs of Cargo.toml.
 */
export function workspaceCrates(root) {
  const manifest = readFileSync(join(root, "Cargo.toml"), "utf8");
  const members = manifest.match(/^members = \[([^\]]*)\]/m);
  if (!members) throw new Error("Cargo.toml has no workspace members");
  const dirs = [...members[1].matchAll(/"([^"]+)"/g)].flatMap(([, member]) => {
    if (!member.endsWith("/*")) return [member];
    const parent = member.slice(0, -2);
    return readdirSync(join(root, parent), { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && existsSync(join(root, parent, entry.name, "Cargo.toml")))
      .map((entry) => `${parent}/${entry.name}`)
      .sort();
  });
  return dirs.flatMap((dir) => {
    const crate = readFileSync(join(root, dir, "Cargo.toml"), "utf8");
    if (!/^version\.workspace = true$/m.test(crate)) return [];
    const name = crate.match(/^name = "([^"]+)"$/m);
    if (!name) throw new Error(`${dir}/Cargo.toml has no package name`);
    return [name[1]];
  });
}

/** Sets the version of each named path package (no `source`) in Cargo.lock. */
export function setLockVersions(text, crates, version) {
  let out = text;
  for (const name of crates) {
    const entry = new RegExp(`(\\[\\[package\\]\\]\\nname = "${escape(name)}"\\nversion = )"[^"]*"\\n(?!source = )`, "g");
    const found = out.match(entry)?.length ?? 0;
    if (found !== 1) throw new Error(`Cargo.lock: expected one local entry for ${name}, found ${found}`);
    out = out.replace(entry, `$1"${version}"\n`);
  }
  return out;
}

/** Sets `version`, and the peer range on webslm when there is one. */
export function setPackageVersion(text, version) {
  const pkg = JSON.parse(text);
  pkg.version = version;
  if (pkg.peerDependencies?.webslm) pkg.peerDependencies.webslm = `^${version}`;
  return `${JSON.stringify(pkg, null, 2)}\n`;
}

/** Rewrites `webslm@1.2.3`, `webslm@^1.2.3` and `webslm@1.2/` references. */
export function setPinnedVersions(text, version) {
  const [major, minor] = version.split(".");
  return text
    .replace(/(webslm@\^?)\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?![\w.-])/g, `$1${version}`)
    .replace(/(webslm@)\d+\.\d+(?=\/)/g, `$1${major}.${minor}`);
}

/**
 * `webslm`'s package.json text with the platform packages as optional
 * dependencies at `version` (what `publish-npm.mjs` packs).
 */
export function withNativeOptionalDependencies(text, version, root = ROOT) {
  const pkg = JSON.parse(text);
  pkg.optionalDependencies = Object.fromEntries(
    NATIVE_PACKAGES.map((dir) => [JSON.parse(readFileSync(join(root, dir, "package.json"), "utf8")).name, version]),
  );
  return `${JSON.stringify(pkg, null, 2)}\n`;
}

function escape(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const version = process.argv[2];
  if (!version) {
    console.error("usage: node scripts/release/bump-version.mjs <version>");
    process.exit(2);
  }
  const changed = bumpVersion(ROOT, version);
  console.log(`version ${version}: ${changed.length ? changed.join(", ") : "nothing to change"}`);
}
