// The test of the Express and Hono examples: start the server against the
// fake Hub, stream an answer over server-sent events, check it, then ask
// again (the model is loaded once and reused).

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  readEvents,
  skipReason,
  startServer,
  stop,
  TEST_PROMPT,
  testEnvironment,
} from "./node-test-utils.mjs";

/** Defines the tests of a server started with `node <entry>` in `cwd`. */
export function sseServerTests({ cwd, entry }) {
  test("streams an answer as server-sent events", { skip: skipReason(), timeout: 300_000 }, async () => {
    const environment = await testEnvironment();
    const { child, url } = await startServer(process.execPath, [entry], {
      cwd,
      env: { ...environment.env, PORT: "0" },
    });
    try {
      const health = await fetch(`${url}/health`);
      assert.equal(health.status, 200);

      const missing = await fetch(`${url}/api/stream`);
      assert.equal(missing.status, 400);

      for (const attempt of ["first (download and load)", "second (model kept)"]) {
        const response = await fetch(`${url}/api/stream?prompt=${encodeURIComponent(TEST_PROMPT)}`);
        assert.equal(response.status, 200, attempt);
        assert.match(response.headers.get("content-type") ?? "", /^text\/event-stream/);
        const events = await readEvents(response);
        const errors = events.filter((e) => e.event === "error");
        assert.deepEqual(errors, [], attempt);
        const text = events
          .filter((e) => e.event === "message")
          .map((e) => JSON.parse(e.data).text)
          .join("");
        assert.ok(events.filter((e) => e.event === "message").length > 1, `${attempt}: streamed in pieces`);
        assert.match(text, /Paris/, `${attempt}: ${text}`);
        assert.equal(events.at(-1)?.event, "done", attempt);
      }
    } finally {
      await stop(child);
      await environment.close();
    }
  });
}
