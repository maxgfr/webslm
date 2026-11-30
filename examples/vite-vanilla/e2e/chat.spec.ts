import { expect, test } from "@playwright/test";

import { chatOnPlainPage } from "../../shared/browser-test.mjs";

test("loads SmolLM2 in a worker and answers", async ({ page, context }) => {
  const { backend } = await chatOnPlainPage({ page, context, expect, isolated: true });
  console.log(`backend: ${backend}`);
});
