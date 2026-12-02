/** A local stand-in for huggingface.co serving a checkpoint directory. */

import { createHash } from "node:crypto";
import { createReadStream, readdirSync, readFileSync, statSync } from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { sep } from "node:path";

/** A running stand-in and its base URL (the `hubUrl` of a source). */
export interface HubServer {
  readonly server: Server;
  readonly url: string;
  close(): Promise<void>;
}

/**
 * Serves `dir` as repository `repo` at commit `sha` the way huggingface.co
 * does: the revision API, and `resolve` downloads with Range requests.
 */
export function serveCheckpoint(dir: string, repo: string, sha: string): Promise<HubServer> {
  // Files of subfolders too (a diffusers pipeline), named with `/`.
  const names = readdirSync(dir, { recursive: true, encoding: "utf8" })
    .map((name) => name.split(sep).join("/"))
    .filter((name) => statSync(dir + name).isFile());
  const revision = {
    id: repo,
    sha,
    gated: false,
    siblings: names.map((name) => {
      const size = statSync(dir + name).size;
      if (!name.endsWith(".safetensors")) return { rfilename: name, size };
      const sha256 = createHash("sha256").update(readFileSync(dir + name)).digest("hex");
      return { rfilename: name, size, lfs: { sha256, size } };
    }),
  };
  const server = createServer((request, response) => {
    const path = new URL(request.url ?? "/", "http://hub").pathname;
    if (path.startsWith(`/api/models/${repo}/revision/`)) {
      response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(revision));
      return;
    }
    const prefix = `/${repo}/resolve/${sha}/`;
    const name = decodeURIComponent(path.slice(prefix.length));
    if (!path.startsWith(prefix) || !names.includes(name)) {
      response.writeHead(404).end();
      return;
    }
    const size = statSync(dir + name).size;
    const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? "");
    const start = range === null ? 0 : Number(range[1]);
    const end = range === null || range[2] === "" ? size - 1 : Math.min(Number(range[2]), size - 1);
    response.writeHead(range === null ? 200 : 206, {
      "accept-ranges": "bytes",
      "content-length": String(end - start + 1),
      ...(range === null ? {} : { "content-range": `bytes ${start}-${end}/${size}` }),
    });
    createReadStream(dir + name, { start, end }).pipe(response);
  });
  return new Promise((resolve) =>
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address() as AddressInfo;
      resolve({
        server,
        url: `http://127.0.0.1:${port}`,
        close: () => new Promise((done) => server.close(() => done())),
      });
    }),
  );
}
