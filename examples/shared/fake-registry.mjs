// A minimal npm registry serving the packed webslm and webslm-react
// (examples/.tarballs/) under their package names, so `npm:webslm` in Deno
// resolves to the local build before it is published. Every other package
// is redirected to registry.npmjs.org.
//
// Point a client at it with `NPM_CONFIG_REGISTRY=<url>/`, and give Deno a
// throw-away `DENO_DIR` so the local build never lands in the real cache.

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const tarballs = fileURLToPath(new URL("../.tarballs/", import.meta.url));
const PUBLISHED = "2020-01-01T00:00:00.000Z";

function manifest(name) {
  const file = `${tarballs}${name}.tgz`;
  if (!existsSync(file)) return undefined;
  const bytes = readFileSync(file);
  const pkg = JSON.parse(execFileSync("tar", ["-xzOf", file, "package/package.json"], { encoding: "utf8" }));
  return { pkg, bytes };
}

/** Starts the registry on a free port; resolves with `{ url, close }`. */
export function startFakeRegistry() {
  const local = new Map();
  for (const name of ["webslm", "webslm-react"]) {
    const entry = manifest(name);
    if (entry !== undefined) local.set(name, entry);
  }
  const server = createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url ?? "/", "http://registry").pathname).slice(1);
    const tarball = /^([^/]+)\/-\/.+\.tgz$/.exec(path);
    if (tarball !== null && local.has(tarball[1])) {
      const { bytes } = local.get(tarball[1]);
      response.writeHead(200, { "content-type": "application/octet-stream", "content-length": bytes.length });
      response.end(bytes);
      return;
    }
    const entry = local.get(path);
    if (entry === undefined) {
      response.writeHead(302, { location: `https://registry.npmjs.org/${request.url?.slice(1) ?? ""}` });
      response.end();
      return;
    }
    const { pkg, bytes } = entry;
    const base = `http://${request.headers.host}`;
    const version = {
      ...pkg,
      _id: `${pkg.name}@${pkg.version}`,
      dist: {
        tarball: `${base}/${pkg.name}/-/${pkg.name}-${pkg.version}.tgz`,
        shasum: createHash("sha1").update(bytes).digest("hex"),
        integrity: `sha512-${createHash("sha512").update(bytes).digest("base64")}`,
      },
    };
    response.writeHead(200, { "content-type": "application/json" });
    response.end(
      JSON.stringify({
        name: pkg.name,
        "dist-tags": { latest: pkg.version },
        versions: { [pkg.version]: version },
        // An old date: clients holding back recent releases (Deno's and
        // pnpm's minimum release age) accept the local build.
        time: { created: PUBLISHED, modified: PUBLISHED, [pkg.version]: PUBLISHED },
      }),
    );
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({
        url: `http://127.0.0.1:${port}`,
        close: () => new Promise((done) => server.close(() => done())),
      });
    });
  });
}
