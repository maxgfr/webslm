// Manual check against the real huggingface.co: loads a model in headless
// Chromium from the demo served by `vite preview` (port 4173), chats once and
// prints the decode speed. Not part of CI (it downloads from the Hub).
//
// Usage: node e2e/real-hub.mjs ["Model name in the picker"]

import { chromium } from "@playwright/test";

const name = process.argv[2] ?? "SmolLM2 135M";
const browser = await chromium.launch();
const page = await browser.newPage();
page.on("console", (message) => {
  if (message.type() === "error") console.error("console:", message.text());
});
await page.goto("http://127.0.0.1:4173/webslm/");
await page.getByRole("radio", { name: new RegExp(name) }).check();
const started = Date.now();
await page.getByRole("button", { name: `Load ${name}` }).click();
await page.getByRole("button", { name: "Loaded" }).waitFor({ timeout: 600_000 });
console.log(`loaded in ${((Date.now() - started) / 1000).toFixed(1)} s`);
console.log(await page.locator(".facts").innerText());
await page.getByRole("button", { name: "Write a haiku about the sea." }).click();
const speed = page.getByTestId("tokens-per-second");
await speed.waitFor({ timeout: 300_000 });
console.log("answer:", await page.locator(".turn-assistant .answer").first().innerText());
console.log("metrics:", await page.locator(".metrics").innerText());
await page.screenshot({ path: process.env.SCREENSHOT ?? "real-hub.png", fullPage: true });
await browser.close();
