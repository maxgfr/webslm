// node --test scripts/release/*.test.mjs

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { REPOSITORY, setupCommands, trustCommand, WORKFLOW } from "./publish-native.mjs";

test("the trust command names the workflow that publishes", () => {
  assert.equal(
    trustCommand("@webslm/native-linux-x64-gnu"),
    "npm trust github @webslm/native-linux-x64-gnu --repo maxgfr/webslm --file semantic-release.yml --allow-publish --yes",
  );
  const workflow = readFileSync(new URL(`../../.github/workflows/${WORKFLOW}`, import.meta.url), "utf8");
  assert.match(workflow, /publish-native\.mjs/);
  assert.match(workflow, /id-token: write/);
  assert.equal(REPOSITORY, "maxgfr/webslm");
});

test("a new package is created before it is trusted", () => {
  const commands = setupCommands("@webslm/native-darwin-arm64");
  assert.match(commands.join("\n"), /npm pkg set name=@webslm\/native-darwin-arm64 version=0\.0\.0/);
  assert.equal(commands.at(-2), "npm publish --access public");
  assert.equal(commands.at(-1), trustCommand("@webslm/native-darwin-arm64"));
});
