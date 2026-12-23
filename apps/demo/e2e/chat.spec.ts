/**
 * Loads SmolLM2-135M-Instruct in the built demo with huggingface.co routed
 * to the local fixture server, chats with it, then reloads the page and
 * checks the second load comes from OPFS without any Hub request.
 */

import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, test, type BrowserContext } from "@playwright/test";

const REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const SHA = "12fd25f77366fa6b3b4b768ec3050bf629380bac";
const DIR = "HuggingFaceTB__SmolLM2-135M-Instruct";
const checkpoint = fileURLToPath(new URL(`../../../fixtures/cache/${DIR}/`, import.meta.url));
const FIXTURE_SERVER = "http://127.0.0.1:4180";

const available = existsSync(`${checkpoint}model.safetensors`);

/** The revision API answer for the local checkpoint. */
function revisionInfo() {
  const files = readdirSync(checkpoint).filter((name) => statSync(checkpoint + name).isFile());
  return {
    id: REPO,
    sha: SHA,
    gated: false,
    siblings: files.map((name) => {
      const size = statSync(checkpoint + name).size;
      if (!name.endsWith(".safetensors")) return { rfilename: name, size };
      const sha256 = createHash("sha256").update(readFileSync(checkpoint + name)).digest("hex");
      return { rfilename: name, size, lfs: { sha256, size } };
    }),
  };
}

const cors = { "access-control-allow-origin": "*", "access-control-allow-headers": "range, authorization" };

/** Routes huggingface.co to the fixture server and counts the requests. */
async function routeHub(context: BrowserContext, info: ReturnType<typeof revisionInfo>) {
  const requests: string[] = [];
  await context.route("https://huggingface.co/**", async (route) => {
    const request = route.request();
    requests.push(request.url());
    if (request.method() === "OPTIONS") {
      await route.fulfill({ status: 204, headers: cors });
      return;
    }
    const url = new URL(request.url());
    if (url.pathname.startsWith(`/api/models/${REPO}/revision/`)) {
      await route.fulfill({ status: 200, headers: cors, json: info });
      return;
    }
    const resolve = `/${REPO}/resolve/${SHA}/`;
    if (url.pathname.startsWith(resolve)) {
      const file = url.pathname.slice(resolve.length);
      await route.fulfill({
        status: 302,
        headers: { ...cors, location: `${FIXTURE_SERVER}/${DIR}/${file}` },
      });
      return;
    }
    await route.fulfill({ status: 404, headers: cors, json: { error: "not found" } });
  });
  return requests;
}

test.skip(!available, `checkpoint missing: run \`cargo xtask fixtures --models smollm2 --download-only\``);

test("downloads SmolLM2, chats, and loads it again from OPFS", async ({ context, page }) => {
  const requests = await routeHub(context, revisionInfo());

  await page.goto("./");
  await expect(page.getByRole("heading", { name: "Pick a model, then load it" })).toBeVisible();
  await page.getByRole("radio", { name: /SmolLM2 135M/ }).check();
  await page.getByRole("button", { name: "Load SmolLM2 135M" }).click();
  await expect(page.getByRole("button", { name: "Loaded" })).toBeVisible({ timeout: 180_000 });
  await expect(page.getByText("Downloaded from Hugging Face")).toBeVisible();
  // The Q8_0 weights converted from the BF16 checkpoint are kept in OPFS...
  await expect(page.getByText("Converted, stored for next time")).toBeVisible();
  await expect(page.getByText(/CPU \(wasm, /).first()).toBeVisible();
  expect(requests.some((url) => url.includes("/resolve/"))).toBe(true);

  // The recommended sampling, then greedy decoding for a reproducible answer.
  const temperature = page.getByLabel("Temperature");
  await expect(temperature).toHaveValue("0.2");
  await temperature.fill("0");
  await page.getByRole("button", { name: "What is the capital of France? Answer in one sentence." }).click();
  const speed = page.getByTestId("tokens-per-second");
  await expect(speed).toBeVisible({ timeout: 120_000 });
  await expect(speed).toHaveText(/^\d+(\.\d)? tokens\/s$/);
  await expect(page.locator(".turn-assistant .answer").first()).toContainText("Paris");
  const tokensPerSecond = Number.parseFloat((await speed.textContent()) ?? "0");
  expect(tokensPerSecond).toBeGreaterThan(0);
  console.log(`browser decode speed: ${tokensPerSecond} tokens/s`);

  // The answer can be copied, and asked for again in its place.
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.getByRole("button", { name: "Copy", exact: true }).click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("Paris");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Try again" })).toBeVisible({ timeout: 120_000 });
  await expect(page.locator(".turn-user")).toHaveCount(1);
  await expect(page.locator(".turn-assistant .answer")).toHaveText([/Paris/]);

  await expect(page.getByRole("button", { name: `Delete ${REPO}` })).toBeVisible();

  // Second visit: everything comes from OPFS, no Hub request at all.
  requests.length = 0;
  await page.reload();
  await page.getByRole("radio", { name: /SmolLM2 135M/ }).check();
  await page.getByRole("button", { name: "Load SmolLM2 135M" }).click();
  await expect(page.getByRole("button", { name: "Loaded" })).toBeVisible({ timeout: 120_000 });
  await expect(page.getByText("Browser storage (no download)")).toBeVisible();
  // ... and read back instead of converting again.
  await expect(page.getByText("Read from browser storage")).toBeVisible();
  expect(requests).toEqual([]);

  // Deleting empties the cache panel.
  await page.getByRole("button", { name: `Delete ${REPO}` }).click();
  await expect(page.getByText("Nothing stored yet.", { exact: false })).toBeVisible();
});
