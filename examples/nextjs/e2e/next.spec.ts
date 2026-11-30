import { expect, test, type Page } from "@playwright/test";

import { routeHub } from "../../shared/browser-test.mjs";

const PROMPT = "What is the capital of France?";

/** Fails the test on uncaught errors in the page. */
function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  return errors;
}

test("client component: the model runs in the browser", async ({ page, context }) => {
  const errors = collectErrors(page);
  const requests = await routeHub(context);

  await page.goto("browser");
  // The headers of next.config.ts make the page cross-origin isolated.
  expect(await page.evaluate(() => globalThis.crossOriginIsolated)).toBe(true);
  await page.getByRole("button", { name: "Load" }).click();
  await expect(page.locator("#status")).toHaveText("ready", { timeout: 180_000 });
  expect(requests.some((url) => url.includes("/resolve/"))).toBe(true);

  const backend = page.locator("#backend");
  console.log(`backend: ${await backend.innerText()}`);
  const flavour = await backend.getAttribute("data-flavour");
  if (flavour !== "") expect(flavour).toBe("threads");

  await page.getByRole("textbox", { name: "Prompt" }).fill(PROMPT);
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.locator(".message-assistant")).toContainText("Paris", { timeout: 120_000 });
  expect(errors).toEqual([]);
});

test("route handler: the model runs in Node and streams", async ({ page, request }) => {
  const errors = collectErrors(page);
  expect((await request.post("api/stream", { data: { prompt: "" } })).status()).toBe(400);

  await page.goto("server");
  await page.getByRole("textbox", { name: "Prompt" }).fill(PROMPT);
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.locator("#status")).toHaveText("done", { timeout: 180_000 });
  await expect(page.locator("#answer")).toContainText("Paris");
  expect(errors).toEqual([]);
});

test("AI SDK: useChat and streamText with the webslm provider", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("ai-sdk");
  await page.getByRole("textbox", { name: "Prompt" }).fill(PROMPT);
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.locator(".message-assistant")).toContainText("Paris", { timeout: 180_000 });
  await expect(page.locator("#status")).toHaveText("ready");
  expect(errors).toEqual([]);
});
