// Helpers for the examples' Node tests (`node --test`): a fake Hub, a fresh
// model cache, child processes that print the URL they listen on, and a
// server-sent events reader.

import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { startFakeHub, TEST_MODEL, testModelAvailable } from "./fake-hub.mjs";

export { TEST_MODEL, testModelAvailable };

/** A prompt SmolLM2-135M-Instruct answers correctly with greedy decoding. */
export const TEST_PROMPT = "What is the capital of France?";

/** Why the model tests cannot run here, or `undefined` when they can. */
export function skipReason() {
  return testModelAvailable()
    ? undefined
    : "SmolLM2-135M-Instruct is not in fixtures/cache: run `cargo xtask fixtures --models smollm2 --download-only`";
}

/** Whether `command` runs (`bun`, `deno`...). */
export function hasCommand(command) {
  return spawnSync(command, ["--version"], { stdio: "ignore" }).status === 0;
}

/**
 * Starts the fake Hub and makes an empty model cache. `env` points webslm
 * (and `webslm serve`) at both.
 */
export async function testEnvironment() {
  const hub = await startFakeHub();
  const cacheDir = mkdtempSync(join(tmpdir(), "webslm-example-cache-"));
  return {
    hub,
    cacheDir,
    env: {
      ...process.env,
      HF_ENDPOINT: hub.url,
      WEBSLM_CACHE_DIR: cacheDir,
      WEBSLM_MODEL: TEST_MODEL,
    },
    async close() {
      await hub.close();
      rmSync(cacheDir, { recursive: true, force: true });
    },
  };
}

/**
 * Runs `command` and resolves with `{ child, url }` once its output matches
 * `ready` (by default `listening on <url>`; the first group is the URL).
 */
export function startServer(command, args, { ready = /listening on (http:\/\/[\w.:-]+)/, ...options } = {}) {
  const child = spawn(command, args, { ...options, stdio: ["ignore", "pipe", "pipe"] });
  let output = "";
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`${command} did not start within 120 s:\n${output}`));
    }, 120_000);
    const onData = (chunk) => {
      output += chunk;
      // Complete lines only: a chunk may end in the middle of the URL.
      const match = ready.exec(output.slice(0, output.lastIndexOf("\n") + 1));
      if (match !== null) {
        clearTimeout(timer);
        resolve({ child, url: match[1], output: () => output });
      }
    };
    child.stdout.setEncoding("utf8").on("data", onData);
    child.stderr.setEncoding("utf8").on("data", (chunk) => {
      process.stderr.write(chunk);
      onData(chunk);
    });
    child.once("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`${command} exited with code ${code}:\n${output}`));
    });
  });
}

/** Stops a child process and waits for it to exit. */
export function stop(child) {
  if (child.exitCode !== null || child.signalCode !== null) return Promise.resolve();
  return new Promise((resolve) => {
    child.once("exit", () => resolve());
    child.kill("SIGTERM");
  });
}

/** Runs `command` to completion; resolves with its exit code and output. */
export function run(command, args, options) {
  const child = spawn(command, args, { ...options, stdio: ["ignore", "pipe", "pipe"] });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8").on("data", (chunk) => (stdout += chunk));
  child.stderr.setEncoding("utf8").on("data", (chunk) => {
    stderr += chunk;
    process.stderr.write(chunk);
  });
  return new Promise((resolve, reject) => {
    child.once("error", reject);
    child.once("exit", (code) => resolve({ code, stdout, stderr }));
  });
}

/** Reads a `text/event-stream` response into `[{ event, data }]`. */
export async function readEvents(response) {
  const events = [];
  const decoder = new TextDecoder();
  let buffer = "";
  for await (const chunk of response.body) {
    buffer += decoder.decode(chunk, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length > 0) events.push({ event, data: data.join("\n") });
    }
  }
  return events;
}
