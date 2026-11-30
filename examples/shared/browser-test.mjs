// Playwright helpers shared by the browser examples: huggingface.co routed to
// the fake Hub, and the chat test of the plain pages (Vite, webpack, CDN),
// which share their element ids.

import { TEST_MODEL } from "./fake-hub.mjs";

export { TEST_MODEL };

/** Port of the fake Hub the Playwright configs start. */
export const HUB_PORT = 4320;
export const HUB_URL = `http://127.0.0.1:${HUB_PORT}`;

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "range, authorization, content-type",
};

/**
 * Sends every huggingface.co request of `context` to the fake Hub (a
 * redirect, as the Hub does to its CDN). Resolves with the list of routed
 * URLs, to check what was downloaded.
 */
export async function routeHub(context) {
  const requests = [];
  await context.route("https://huggingface.co/**", async (route) => {
    const request = route.request();
    requests.push(request.url());
    if (request.method() === "OPTIONS") {
      await route.fulfill({ status: 204, headers: CORS });
      return;
    }
    const url = new URL(request.url());
    await route.fulfill({
      status: 302,
      headers: { ...CORS, location: `${HUB_URL}${url.pathname}${url.search}` },
    });
  });
  return requests;
}

/**
 * Loads the model on a plain example page (`#load`, `#status`, `#backend`
 * with `data-flavour`, `#prompt`, `#ask`, `#answer`), asks it a question and
 * checks the answer.
 * With `isolated`, the page must be cross-origin isolated and run the
 * `threads` build.
 */
export async function chatOnPlainPage({ page, context, expect, isolated }) {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const requests = await routeHub(context);

  await page.goto("./");
  expect(await page.evaluate(() => globalThis.crossOriginIsolated)).toBe(isolated);
  await page.getByRole("button", { name: "Load" }).click();
  await expect(page.locator("#status")).toHaveText("Ready", { timeout: 180_000 });
  expect(requests.some((url) => url.includes("/resolve/"))).toBe(true);

  // `info.cpu.flavour`: the WebAssembly build the CPU backend runs (empty on WebGPU).
  const backend = await page.locator("#backend").innerText();
  const flavour = await page.locator("#backend").getAttribute("data-flavour");
  if (flavour !== "") expect(flavour).toBe(isolated ? "threads" : "relaxed");

  await page.locator("#prompt").fill("What is the capital of France?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.locator("#answer")).toContainText("Paris", { timeout: 120_000 });
  await expect(page.locator("#status")).toHaveText("Ready");
  expect(errors).toEqual([]);
  return { backend };
}
