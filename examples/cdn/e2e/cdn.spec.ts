/**
 * The page imports webslm from jsDelivr. Until the package is published,
 * jsDelivr is replaced by the packed package (examples/.tarballs/webslm/,
 * from scripts/pack.mjs), still served from https://cdn.jsdelivr.net, so the
 * worker and the WebAssembly builds come from another origin than the page,
 * as they will from the real CDN.
 *
 * esm.sh builds its modules from npm and cannot serve the checkout: the
 * second test imports the published package from the real esm.sh (the
 * version of the page's import map), and is skipped when esm.sh cannot be
 * reached or does not have that version yet.
 */

import { existsSync, readFileSync } from "node:fs";
import { extname } from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test, type BrowserContext } from "@playwright/test";

import { chatOnPlainPage } from "../../shared/browser-test.mjs";

const PACKAGE = fileURLToPath(new URL("../../.tarballs/webslm/", import.meta.url));
const CDN_PREFIX = "https://cdn.jsdelivr.net/npm/webslm@0.17/";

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

const ESM_SH = "https://esm.sh/";
/** `webslm@<version>`, the version the page imports. */
const PINNED = /webslm@[^/]+/.exec(CDN_PREFIX)![0];

/**
 * Why the esm.sh test cannot run, if it cannot: no network, or the pinned
 * version is not on npm yet (between a release commit and its publication).
 */
async function esmShUnavailable(): Promise<string | undefined> {
  try {
    const response = await fetch(`${ESM_SH}${PINNED}`, { signal: AbortSignal.timeout(20_000) });
    if (response.status === 404) return `${PINNED} is not on esm.sh yet`;
    return response.ok ? undefined : `esm.sh answered HTTP ${response.status}`;
  } catch {
    return "esm.sh cannot be reached";
  }
}

test("imports the published webslm from esm.sh, runs its worker and answers", async ({ page, context }, info) => {
  const unavailable = await esmShUnavailable();
  test.skip(unavailable !== undefined, unavailable);
  const isolated = info.project.name === "isolated";
  // The page as published, with the module its import map names answered
  // by a re-export of esm.sh's (`https://esm.sh/webslm@<version>`, the
  // docs' recipe): every other module, the workers and the WebAssembly
  // then come from esm.sh.
  await context.route(`${CDN_PREFIX}dist/index.js`, async (route) => {
    await route.fulfill({
      status: 200,
      body: `export * from "${ESM_SH}${PINNED}";\n`,
      headers: {
        "content-type": "text/javascript; charset=utf-8",
        "access-control-allow-origin": "*",
        "cross-origin-resource-policy": "cross-origin",
      },
    });
  });
  const fromEsmSh: string[] = [];
  context.on("request", (request) => {
    if (request.url().startsWith(ESM_SH)) fromEsmSh.push(request.url());
  });
  const { backend } = await chatOnPlainPage({ page, context, expect, isolated });
  console.log(`backend: ${backend}`);
  // The worker and the WebAssembly come from esm.sh too.
  expect(fromEsmSh.some((url) => /\/dist\/worker\.m?js$/.test(url))).toBe(true);
  expect(fromEsmSh.some((url) => url.endsWith(".wasm"))).toBe(true);
});
