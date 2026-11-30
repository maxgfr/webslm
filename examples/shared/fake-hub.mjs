// A stand-in for huggingface.co that serves the checkpoints downloaded into
// fixtures/cache/ (`cargo xtask fixtures --models smollm2 --download-only`),
// so the examples' tests run without network access.
//
// It answers the two routes webslm uses, with CORS and Range support:
//
//   GET /api/models/<org>/<name>/revision/<revision>   files, sizes, SHA-256
//   GET /<org>/<name>/resolve/<revision>/<file>        the file itself
//
// Node code (webslm in Node, `webslm serve`) points at it with
// `HF_ENDPOINT=http://127.0.0.1:<port>`; browser tests route huggingface.co
// to it (see `routeHub` in hub-route.mjs).
//
// Usage: node examples/shared/fake-hub.mjs [port]

import { createHash } from "node:crypto";
import { createReadStream, existsSync, readdirSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

/** Where the checkpoints are: `WEBSLM_FIXTURES`, else the repository's fixtures/cache/. */
export const FIXTURES =
  process.env.WEBSLM_FIXTURES ?? fileURLToPath(new URL("../../fixtures/cache/", import.meta.url));

/** The model every example test runs. */
export const TEST_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct";

/** Commit sha reported for every repository (any 40 hex digits will do). */
export const FAKE_SHA = "12fd25f77366fa6b3b4b768ec3050bf629380bac";

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "range, authorization, content-type",
  "access-control-expose-headers":
    "content-length, content-range, accept-ranges, etag, x-repo-commit, x-linked-etag, x-linked-size",
  "cross-origin-resource-policy": "cross-origin",
};

/** Whether the test model's checkpoint has been downloaded. */
export function testModelAvailable() {
  return existsSync(join(FIXTURES, TEST_MODEL.replace("/", "__"), "model.safetensors"));
}

const digests = new Map();

function sha256(path) {
  let digest = digests.get(path);
  if (digest === undefined) {
    // Hashed once per process; a few hundred megabytes take about a second.
    return new Promise((resolve, reject) => {
      const hash = createHash("sha256");
      createReadStream(path)
        .on("data", (chunk) => hash.update(chunk))
        .on("error", reject)
        .on("end", () => {
          digest = hash.digest("hex");
          digests.set(path, digest);
          resolve(digest);
        });
    });
  }
  return Promise.resolve(digest);
}

function repoDir(repo) {
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) return undefined;
  const dir = join(FIXTURES, repo.replace("/", "__"));
  return existsSync(dir) && statSync(dir).isDirectory() ? dir : undefined;
}

async function revisionInfo(repo, dir) {
  const files = readdirSync(dir).filter(
    (name) => !name.startsWith(".") && statSync(join(dir, name)).isFile(),
  );
  const siblings = [];
  for (const name of files) {
    const size = statSync(join(dir, name)).size;
    if (name.endsWith(".safetensors")) {
      const digest = await sha256(join(dir, name));
      siblings.push({ rfilename: name, size, lfs: { sha256: digest, size } });
    } else {
      siblings.push({ rfilename: name, size });
    }
  }
  return { id: repo, sha: FAKE_SHA, gated: false, private: false, siblings };
}

async function handle(request, response) {
  const url = new URL(request.url ?? "/", "http://hub");
  if (url.pathname === "/healthz") {
    response.writeHead(200, CORS).end("ok");
    return;
  }
  if (request.method === "OPTIONS") {
    response.writeHead(204, CORS).end();
    return;
  }
  const path = decodeURIComponent(url.pathname);

  const api = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/([^/]+)$/.exec(path);
  if (api !== null) {
    const dir = repoDir(api[1]);
    if (dir === undefined) {
      response.writeHead(404, { ...CORS, "content-type": "application/json" });
      response.end(JSON.stringify({ error: "Repository not found" }));
      return;
    }
    const body = JSON.stringify(await revisionInfo(api[1], dir));
    response.writeHead(200, { ...CORS, "content-type": "application/json" }).end(body);
    return;
  }

  const resolve = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(path);
  const dir = resolve === null ? undefined : repoDir(resolve[1]);
  const name = resolve?.[3];
  if (dir === undefined || name === undefined || name.includes("..") || name.startsWith(".")) {
    response.writeHead(404, CORS).end();
    return;
  }
  const file = join(dir, name);
  if (!existsSync(file) || !statSync(file).isFile()) {
    response.writeHead(404, { ...CORS, "x-error-code": "EntryNotFound" }).end();
    return;
  }
  const size = statSync(file).size;
  const etag = name.endsWith(".safetensors") ? await sha256(file) : `${size}-${name}`;
  const headers = { ...CORS, "accept-ranges": "bytes", etag: `"${etag}"`, "x-repo-commit": FAKE_SHA };
  const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? "");
  if (range !== null) {
    const start = Number(range[1]);
    const end = range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    if (start >= size || end < start) {
      response.writeHead(416, { ...headers, "content-range": `bytes */${size}` }).end();
      return;
    }
    response.writeHead(206, {
      ...headers,
      "content-length": String(end - start + 1),
      "content-range": `bytes ${start}-${end}/${size}`,
    });
    if (request.method === "HEAD") response.end();
    else createReadStream(file, { start, end }).pipe(response);
    return;
  }
  response.writeHead(200, { ...headers, "content-length": String(size) });
  if (request.method === "HEAD") response.end();
  else createReadStream(file).pipe(response);
}

/**
 * Starts the fake Hub on `port` (0 picks a free one).
 *
 * @returns `{ url, close }`
 */
export function startFakeHub(port = 0) {
  const server = createServer((request, response) => {
    handle(request, response).catch((error) => {
      if (!response.headersSent) response.writeHead(500, CORS);
      response.end(String(error));
    });
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () => {
      const { port: bound } = server.address();
      resolve({
        url: `http://127.0.0.1:${bound}`,
        close: () => new Promise((done) => server.close(() => done())),
      });
    });
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const hub = await startFakeHub(Number(process.argv[2] ?? 4320));
  console.log(`fake Hub on ${hub.url}, serving ${FIXTURES}`);
}
