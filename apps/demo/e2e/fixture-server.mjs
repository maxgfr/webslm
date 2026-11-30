// Serves the downloaded checkpoints of fixtures/cache/ over HTTP, with CORS
// and Range support, so the end-to-end test can stand in for huggingface.co.
//
// Usage: node e2e/fixture-server.mjs [port]

import { createReadStream, statSync } from "node:fs";
import { createServer } from "node:http";
import { join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../../fixtures/cache/", import.meta.url));
const port = Number(process.argv[2] ?? 4180);

const cors = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "range, authorization",
  "access-control-expose-headers": "content-length, content-range, accept-ranges",
  "cross-origin-resource-policy": "cross-origin",
};

createServer((request, response) => {
  if (request.url === "/healthz") {
    response.writeHead(200, cors).end("ok");
    return;
  }
  if (request.method === "OPTIONS") {
    response.writeHead(204, cors).end();
    return;
  }
  const path = normalize(join(root, decodeURIComponent(new URL(request.url ?? "/", "http://x").pathname)));
  if (!path.startsWith(root.endsWith(sep) ? root : root + sep)) {
    response.writeHead(403, cors).end();
    return;
  }
  let size;
  try {
    const stats = statSync(path);
    if (!stats.isFile()) throw new Error("not a file");
    size = stats.size;
  } catch {
    response.writeHead(404, cors).end();
    return;
  }
  const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? "");
  if (range !== null) {
    const start = Number(range[1]);
    const end = range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    if (start >= size || end < start) {
      response.writeHead(416, { ...cors, "content-range": `bytes */${size}` }).end();
      return;
    }
    response.writeHead(206, {
      ...cors,
      "accept-ranges": "bytes",
      "content-length": String(end - start + 1),
      "content-range": `bytes ${start}-${end}/${size}`,
    });
    createReadStream(path, { start, end }).pipe(response);
    return;
  }
  response.writeHead(200, { ...cors, "accept-ranges": "bytes", "content-length": String(size) });
  createReadStream(path).pipe(response);
}).listen(port, "127.0.0.1", () => {
  console.log(`fixture server on http://127.0.0.1:${port}`);
});
