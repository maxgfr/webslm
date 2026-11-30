// A static file server for the examples' tests, standing in for any web
// host or CDN.
//
// Usage: node static-server.mjs <dir> <port> [--isolate] [--cors]
//   --isolate  send Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy
//              (cross-origin isolation: webslm's multithreaded build)
//   --cors     send Access-Control-Allow-Origin: * and
//              Cross-Origin-Resource-Policy: cross-origin, as CDNs do

import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve, sep } from "node:path";

const [dir, port, ...flags] = process.argv.slice(2);
if (dir === undefined || port === undefined) {
  console.error("usage: node static-server.mjs <dir> <port> [--isolate] [--cors]");
  process.exit(1);
}
const root = resolve(dir);

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".css": "text/css; charset=utf-8",
};

const headers = {
  "cache-control": "no-store",
  ...(flags.includes("--isolate")
    ? { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" }
    : {}),
  ...(flags.includes("--cors")
    ? { "access-control-allow-origin": "*", "cross-origin-resource-policy": "cross-origin" }
    : {}),
};

createServer((request, response) => {
  const pathname = decodeURIComponent(new URL(request.url ?? "/", "http://x").pathname);
  if (pathname === "/healthz") {
    response.writeHead(200, headers).end("ok");
    return;
  }
  let path = normalize(join(root, pathname));
  if (path !== root && !path.startsWith(root + sep)) {
    response.writeHead(403, headers).end();
    return;
  }
  if (existsSync(path) && statSync(path).isDirectory()) path = join(path, "index.html");
  if (!existsSync(path) || !statSync(path).isFile()) {
    response.writeHead(404, headers).end();
    return;
  }
  response.writeHead(200, {
    ...headers,
    "content-type": TYPES[extname(path)] ?? "application/octet-stream",
    "content-length": statSync(path).size,
  });
  createReadStream(path).pipe(response);
}).listen(Number(port), "127.0.0.1", () => {
  console.log(`serving ${root} on http://127.0.0.1:${port}`);
});
