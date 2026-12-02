// node --test scripts/release/*.test.mjs

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { gzipSync } from "node:zlib";

import { assetName, buildManifest, NATIVE_PLATFORMS } from "./native-manifest.mjs";
import { checkNativeManifest } from "./publish-npm.mjs";

const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");

test("the manifest hashes every platform's asset and the addon inside", () => {
  const assets = new Map(NATIVE_PLATFORMS.map((p) => [p, gzipSync(Buffer.from(`addon for ${p}`))]));
  const manifest = buildManifest("1.2.3", assets);
  assert.equal(manifest.version, "1.2.3");
  assert.deepEqual(Object.keys(manifest.assets), NATIVE_PLATFORMS);
  const entry = manifest.assets["linux-x64-gnu"];
  assert.equal(entry.file, "webslm-node-1.2.3-linux-x64-gnu.node.gz");
  assert.equal(entry.sha256, sha256(assets.get("linux-x64-gnu")));
  assert.equal(entry.nodeSha256, sha256(Buffer.from("addon for linux-x64-gnu")));
  assert.equal(entry.size, assets.get("linux-x64-gnu").length);
});

test("a release without every platform's asset has no manifest", () => {
  const assets = new Map([["darwin-arm64", gzipSync(Buffer.from("x"))]]);
  assert.throws(() => buildManifest("1.2.3", assets), /missing for darwin-x64/);
});

test("the engine's loader and the release know the same platforms", () => {
  const loader = readFileSync(new URL("../../packages/webslm/src/native.ts", import.meta.url), "utf8");
  const xtask = readFileSync(new URL("../../xtask/src/native.rs", import.meta.url), "utf8");
  const workflow = readFileSync(new URL("../../.github/workflows/native.yml", import.meta.url), "utf8");
  for (const platform of NATIVE_PLATFORMS) {
    assert.ok(loader.includes(`"${platform}"`), `native.ts knows ${platform}`);
    assert.ok(xtask.includes(`"${platform}"`), `xtask knows ${platform}`);
    // A matrix row, or an artifact of the macOS job (which builds both macOS platforms).
    assert.ok(
      workflow.includes(`platform: ${platform}`) || workflow.includes(`name: webslm-native-${platform}`),
      `native.yml builds ${platform}`,
    );
  }
  assert.equal(assetName("0.4.0", "win32-x64-msvc"), "webslm-node-0.4.0-win32-x64-msvc.node.gz");
  assert.ok(JSON.parse(readFileSync(new URL("../../packages/webslm/package.json", import.meta.url), "utf8")).files.includes("native-manifest.json"));
});

test("webslm is published only with the manifest of its version", () => {
  const dir = mkdtempSync(join(tmpdir(), "webslm-manifest-"));
  try {
    assert.throws(() => checkNativeManifest(dir, "1.2.3"), /native-manifest\.json is missing/);
    writeFileSync(join(dir, "native-manifest.json"), JSON.stringify({ version: "1.2.2", assets: {} }));
    assert.throws(() => checkNativeManifest(dir, "1.2.3"), /describes 1\.2\.2/);
    writeFileSync(join(dir, "native-manifest.json"), JSON.stringify({ version: "1.2.3", assets: {} }));
    checkNativeManifest(dir, "1.2.3");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
