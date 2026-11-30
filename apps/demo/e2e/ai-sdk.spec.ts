/**
 * The AI SDK example page (`ai-sdk.html`) in the built demo: `streamText`
 * then `generateText` from `ai` on `webslm("HuggingFaceTB/SmolLM2-135M-Instruct")`,
 * with huggingface.co routed to the local fixture server.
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

/** Routes huggingface.co to the fixture server. */
async function routeHub(context: BrowserContext) {
  const info = revisionInfo();
  await context.route("https://huggingface.co/**", async (route) => {
    const request = route.request();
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
}

test.skip(!available, `checkpoint missing: run \`cargo xtask fixtures --models smollm2 --download-only\``);

test("streamText and generateText run on webslm in the page", async ({ context, page }) => {
  await routeHub(context);
  await page.goto("./ai-sdk.html");
  await expect(page.getByRole("heading", { name: "webslm with the AI SDK" })).toBeVisible();
  await page.getByLabel("Model").selectOption(REPO);
  await page.getByLabel("Temperature").fill("0");
  await page.getByLabel("Max output tokens").fill("24");

  // streamText
  await page.getByRole("button", { name: "Generate" }).click();
  await expect(page.getByRole("status")).toHaveText("Done", { timeout: 180_000 });
  const streamed = (await page.getByTestId("output").textContent()) ?? "";
  expect(streamed).toContain("Paris");
  await expect(page.getByTestId("usage")).toHaveText(/^\d+ prompt tokens, \d+ generated, finish reason: (stop|length)$/);

  // generateText: the same greedy answer, from the model already loaded.
  await page.getByRole("checkbox", { name: /Stream/ }).uncheck();
  await page.getByRole("button", { name: "Generate" }).click();
  await expect(page.getByRole("status")).toHaveText("Done", { timeout: 120_000 });
  await expect(page.getByTestId("output")).toHaveText(streamed);
});
