/**
 * Text-to-image on the native engine (the Node-API addon): the tiny pipeline
 * of `fixtures/golden/diffusion_tiny.json`, served by a local stand-in for
 * the Hub, downloaded into a temporary cache and loaded by the addon from
 * that directory, must match the image of `diffusers` within one level.
 *
 * Runs when the addon is built (`cargo xtask build-native --release` writes
 * `target/native/<platform>/webslm.node`, or set `WEBSLM_NATIVE_PATH`).
 */

import { existsSync, readdirSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { serveCheckpoint, type HubServer } from "./hub-server.js";
import { maxDiff, tinyPipeline, toRgba } from "./tiny-pipeline.js";

const REPO = "test/tiny-sd";
const SHA = "89abcdef0123456789abcdef0123456789abcdef";

/** The addon built for this machine (`target/native/<platform>/webslm.node`), if any. */
function builtAddon(): string | undefined {
  const explicit = process.env["WEBSLM_NATIVE_PATH"];
  if (explicit !== undefined && explicit !== "") return existsSync(explicit) ? explicit : undefined;
  const dir = fileURLToPath(new URL("../../../target/native/", import.meta.url));
  if (!existsSync(dir)) return undefined;
  for (const platform of readdirSync(dir)) {
    const file = join(dir, platform, "webslm.node");
    if (existsSync(file) && platform.startsWith(`${process.platform}-${process.arch}`)) return file;
  }
  return undefined;
}

const addon = builtAddon();

describe.skipIf(addon === undefined)("text-to-image on the native engine (Node)", () => {
  const { files, tinyCase } = tinyPipeline();
  let hub: HubServer;
  let checkpoint: string;
  let cacheDir: string;

  beforeAll(async () => {
    process.env["WEBSLM_NATIVE_PATH"] = addon;
    checkpoint = await mkdtemp(join(tmpdir(), "webslm-tiny-sd-"));
    for (const [name, bytes] of Object.entries(files)) {
      await mkdir(dirname(join(checkpoint, name)), { recursive: true });
      await writeFile(join(checkpoint, name), bytes);
    }
    hub = await serveCheckpoint(`${checkpoint}/`, REPO, SHA);
    cacheDir = await mkdtemp(join(tmpdir(), "webslm-image-native-test-"));
  }, 60_000);

  afterAll(async () => {
    await hub?.close();
    for (const dir of [checkpoint, cacheDir]) if (dir !== undefined) await rm(dir, { recursive: true, force: true });
  });

  it("matches diffusers on the CPU, and cancels", async () => {
    const { loadImageModel } = await import("../src/index.js");
    const model = await loadImageModel(
      { hub: REPO, revision: SHA, hubUrl: hub.url },
      { cacheDir, worker: false, backend: "native", device: "cpu", quant: "f32" },
    );
    try {
      expect(model.info()).toMatchObject({ runtime: "native", device: "cpu", decoder: "tiny", quant: "f32", repo: REPO });
      const phases: string[] = [];
      const image = await model.generate(tinyCase.prompt, {
        width: tinyCase.width,
        height: tinyCase.height,
        seed: tinyCase.seed,
        onProgress: (p) => phases.push(p.phase),
      });
      expect([image.width, image.height, image.seed]).toEqual([tinyCase.width, tinyCase.height, tinyCase.seed]);
      expect(maxDiff(image.data, toRgba(tinyCase.image))).toBeLessThanOrEqual(1);
      expect(phases).toContain("decoding");

      const controller = new AbortController();
      controller.abort();
      await expect(
        model.generate(tinyCase.prompt, { size: tinyCase.width, signal: controller.signal }),
      ).rejects.toMatchObject({ code: "ABORTED" });
    } finally {
      await model.unload();
    }
  }, 120_000);
});
