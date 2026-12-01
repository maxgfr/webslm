#!/usr/bin/env node
// Writes packages/webslm/native-manifest.json: for each platform, the name,
// size and SHA-256 of the native engine's asset on the GitHub Release of the
// version (`webslm-node-<version>-<platform>.node.gz`), and the SHA-256 of
// the addon inside. webslm in Node downloads the asset of its platform on
// first use and loads it only when both hashes match (src/native.ts).
//
//   node scripts/release/native-manifest.mjs <version> --from-dir <dir>
//   node scripts/release/native-manifest.mjs <version> --from-release
//
// The release workflow builds the assets (native.yml), attaches them to the
// release (release.yml), then runs this on the same artifacts (--from-dir)
// before publishing to npm, so the manifest describes the bytes on the
// release. --from-release reads them back from GitHub instead (to finish a
// release by hand). Every platform must be there.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";

const ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));

/** The platforms the native engine is built for (`NATIVE_PLATFORMS` in packages/webslm/src/native.ts). */
export const NATIVE_PLATFORMS = [
  "darwin-arm64",
  "darwin-x64",
  "linux-x64-gnu",
  "linux-arm64-gnu",
  "linux-x64-musl",
  "linux-arm64-musl",
  "win32-x64-msvc",
];

export const RELEASES = "https://github.com/maxgfr/webslm/releases/download";

/** The file name of a platform's asset on the release of `version`. */
export function assetName(version, platform) {
  return `webslm-node-${version}-${platform}.node.gz`;
}

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

/** The manifest entry of one gzipped addon. */
export function manifestEntry(file, gzipped) {
  return { file, size: gzipped.length, sha256: sha256(gzipped), nodeSha256: sha256(gunzipSync(gzipped)) };
}

/** The manifest of `version` from `assets` (platform -> gzipped bytes); every platform is required. */
export function buildManifest(version, assets) {
  const missing = NATIVE_PLATFORMS.filter((p) => !assets.has(p));
  if (missing.length > 0) throw new Error(`native assets missing for ${missing.join(", ")}`);
  return {
    version,
    assets: Object.fromEntries(
      NATIVE_PLATFORMS.map((p) => [p, manifestEntry(assetName(version, p), assets.get(p))]),
    ),
  };
}

/** Every file under `dir`, recursively. */
function filesUnder(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? filesUnder(path) : [path];
  });
}

async function main() {
  const [version, mode, dir] = process.argv.slice(2);
  if (!version || (mode !== "--from-dir" && mode !== "--from-release") || (mode === "--from-dir" && !dir)) {
    console.error("usage: native-manifest.mjs <version> --from-dir <dir> | --from-release");
    process.exit(2);
  }
  const assets = new Map();
  if (mode === "--from-dir") {
    const files = filesUnder(resolve(dir));
    for (const platform of NATIVE_PLATFORMS) {
      const path = files.find((f) => f.endsWith(`/${assetName(version, platform)}`) || f.endsWith(`\\${assetName(version, platform)}`));
      if (path !== undefined) assets.set(platform, readFileSync(path));
    }
  } else {
    for (const platform of NATIVE_PLATFORMS) {
      const url = `${RELEASES}/v${version}/${assetName(version, platform)}`;
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
      assets.set(platform, Buffer.from(await response.arrayBuffer()));
    }
  }
  const manifest = buildManifest(version, assets);
  const out = join(ROOT, "packages/webslm/native-manifest.json");
  writeFileSync(out, `${JSON.stringify(manifest, null, 2)}\n`);
  console.log(`wrote ${out} (${NATIVE_PLATFORMS.length} platforms)`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
