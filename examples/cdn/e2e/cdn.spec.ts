/**
 * The page imports webslm from jsDelivr. Until the package is published,
 * jsDelivr is replaced by the packed package (examples/.tarballs/webslm/,
 * from scripts/pack.mjs), still served from https://cdn.jsdelivr.net, so the
 * worker and the WebAssembly builds come from another origin than the page,
 * as they will from the real CDN.
 */

import { existsSync, readFileSync } from "node:fs";
import { extname } from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test, type BrowserContext } from "@playwright/test";

import { chatOnPlainPage } from "../../shared/browser-test.mjs";

const PACKAGE = fileURLToPath(new URL("../../.tarballs/webslm/", import.meta.url));
const CDN_PREFIX = "https://cdn.jsdelivr.net/npm/webslm@0.10/";

const TYPES: Record<string, string> = {
  ".js": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
};

async function serveCdn(context: BrowserContext): Promise<string[]> {
  const served: string[] = [];
  await context.route(`${CDN_PREFIX}**`, async (route) => {
    const path = new URL(route.request().url()).pathname.slice(new URL(CDN_PREFIX).pathname.length);
    const file = PACKAGE + path;
    if (path.includes("..") || !existsSync(file)) {
      await route.fulfill({ status: 404, headers: { "access-control-allow-origin": "*" } });
      return;
    }
    served.push(path);
    await route.fulfill({
      status: 200,
      body: readFileSync(file),
      // What jsDelivr sends: CORS, and a resource policy that cross-origin
      // isolated pages accept.
      headers: {
        "content-type": TYPES[extname(file)] ?? "application/octet-stream",
        "access-control-allow-origin": "*",
        "cross-origin-resource-policy": "cross-origin",
      },
    });
  });
  return served;
}

test("imports webslm from the CDN, runs its worker and answers", async ({ page, context }, info) => {
  const isolated = info.project.name === "isolated";
  const served = await serveCdn(context);
  const { backend } = await chatOnPlainPage({ page, context, expect, isolated });
  console.log(`backend: ${backend}`);
  expect(served).toContain("dist/worker.js");
  expect(served.some((path) => path.endsWith(".wasm"))).toBe(true);
});
