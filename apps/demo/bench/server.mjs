// The HTTP server of the browser benchmark: the built demo (`dist/`, under
// `/webslm/`) and a stand-in for the Hugging Face Hub (under `/hub/`) that
// serves the checkpoints of `fixtures/cache/`, on one origin so that the
// page needs no CORS. `isolated` sends the cross-origin isolation headers
// (COOP/COEP): the page then runs the `threads` WebAssembly build; without
// them it runs the single-threaded `relaxed` build.

import { createReadStream, readdirSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, sep } from "node:path";

/** The commit sha the stand-in Hub reports for every repository. */
export const FAKE_SHA = "0000000000000000000000000000000000000001";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

/** Directory of a repository in `fixtures/cache/` (`org/name` → `org__name`). */
export function checkpointDir(checkpoints, repo) {
  return join(checkpoints, repo.replace("/", "__"));
}

/** The Hub's revision answer for a local checkpoint (sizes, no LFS hashes). */
export function revisionInfo(checkpoints, repo) {
  const dir = checkpointDir(checkpoints, repo);
  const siblings = readdirSync(dir)
    .filter((name) => !name.startsWith(".") && statSync(join(dir, name)).isFile())
    .map((name) => ({ rfilename: name, size: statSync(join(dir, name)).size }));
  return { id: repo, sha: FAKE_SHA, gated: false, siblings };
}

/** `path` under `root`, or `undefined` when it escapes it. */
function inside(root, path) {
  const full = normalize(join(root, path));
  const base = root.endsWith(sep) ? root : root + sep;
  return full.startsWith(base) ? full : undefined;
}

/** Sends a file, with `Range` support. */
function sendFile(request, response, path, headers) {
  let size;
  try {
    const stats = statSync(path);
    if (!stats.isFile()) throw new Error("not a file");
    size = stats.size;
  } catch {
    response.writeHead(404, headers).end();
    return;
  }
  const type = TYPES[extname(path)] ?? "application/octet-stream";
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
      "content-type": type,
      "accept-ranges": "bytes",
      "content-length": String(end - start + 1),
      "content-range": `bytes ${start}-${end}/${size}`,
    });
    createReadStream(path, { start, end }).pipe(response);
    return;
  }
  response.writeHead(200, { ...headers, "content-type": type, "accept-ranges": "bytes", "content-length": String(size) });
  if (request.method === "HEAD") response.end();
  else createReadStream(path).pipe(response);
}

/**
 * Starts a server on `127.0.0.1:port`; resolves to its `close` function.
 * `dist` is the built demo, `checkpoints` the `fixtures/cache/` directory.
 */
export function startServer({ port, isolated, dist, checkpoints }) {
  const headers = {
    "cache-control": "no-store",
    ...(isolated
      ? { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" }
      : {}),
  };
  const server = createServer((request, response) => {
    const url = new URL(request.url ?? "/", "http://x");
    const path = decodeURIComponent(url.pathname);
    const revision = /^\/hub\/api\/models\/([^/]+\/[^/]+)\/revision\/[^/]+$/.exec(path);
    if (revision !== null) {
      try {
        const body = JSON.stringify(revisionInfo(checkpoints, revision[1]));
        response.writeHead(200, { ...headers, "content-type": "application/json" }).end(body);
      } catch {
        response.writeHead(404, { ...headers, "content-type": "application/json" }).end('{"error":"not found"}');
      }
      return;
    }
    const file = /^\/hub\/([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/.exec(path);
    if (file !== null) {
      const full = inside(checkpointDir(checkpoints, file[1]), file[2]);
      if (full === undefined) response.writeHead(403, headers).end();
      else sendFile(request, response, full, headers);
      return;
    }
    if (path === "/healthz") {
      response.writeHead(200, headers).end("ok");
      return;
    }
    if (path.startsWith("/webslm/")) {
      const rel = path.slice("/webslm/".length) || "index.html";
      const full = inside(dist, rel);
      if (full === undefined) response.writeHead(403, headers).end();
      else sendFile(request, response, full, headers);
      return;
    }
    response.writeHead(404, headers).end();
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () =>
      resolve(
        () =>
          new Promise((done) => {
            server.close(() => done());
            server.closeAllConnections();
          }),
      ),
    );
  });
}
