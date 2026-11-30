/** Test doubles: a fake Hugging Face Hub behind `fetch`, and a SHA-256 hasher. */

import { createHash } from "node:crypto";

import type { Hasher } from "../src/download.js";

export function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

/** `node:crypto` SHA-256 with the engine hasher's reset-on-finish behavior. */
export function nodeHasher(): Hasher {
  let hash = createHash("sha256");
  return {
    update: (bytes) => {
      hash.update(bytes);
    },
    finish: () => {
      const digest = hash.digest("hex");
      hash = createHash("sha256");
      return digest;
    },
  };
}

export interface FakeHubOptions {
  readonly repo: string;
  readonly sha: string;
  readonly files: Record<string, Uint8Array>;
  /** Files whose Hub entry carries an LFS SHA-256 (defaults to `*.safetensors`). */
  readonly lfs?: (name: string) => boolean;
  /** Override the LFS hash of a file (to simulate corruption). */
  readonly lfsSha256?: Record<string, string>;
  /** Cut the body of the first download of this file after this many bytes. */
  readonly dropAfter?: { readonly file: string; readonly bytes: number };
  /** Answer 401 to file downloads. */
  readonly gated?: boolean;
  readonly chunkSize?: number;
}

export interface FakeHub {
  readonly fetch: typeof fetch;
  /** Every requested URL with its Range header. */
  readonly requests: { url: string; range?: string }[];
}

/** Serves a repository the way huggingface.co does (revision API + resolve with Range). */
export function fakeHub(options: FakeHubOptions): FakeHub {
  const requests: { url: string; range?: string }[] = [];
  let dropped = false;
  const chunkSize = options.chunkSize ?? 7;
  const isLfs = options.lfs ?? ((name: string) => name.endsWith(".safetensors"));

  const fetchImpl = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url);
    const headers = new Headers(init?.headers);
    const range = headers.get("range") ?? undefined;
    requests.push(range === undefined ? { url: url.href } : { url: url.href, range });
    if (init?.signal?.aborted === true) throw new DOMException("aborted", "AbortError");

    const api = `/api/models/${options.repo}/revision/`;
    if (url.pathname.startsWith(api)) {
      return Response.json({
        id: options.repo,
        sha: options.sha,
        gated: options.gated === true ? "manual" : false,
        siblings: Object.entries(options.files).map(([name, bytes]) => ({
          rfilename: name,
          size: bytes.length,
          ...(isLfs(name)
            ? { lfs: { sha256: options.lfsSha256?.[name] ?? sha256(bytes), size: bytes.length } }
            : {}),
        })),
      });
    }
    const resolve = `/${options.repo}/resolve/`;
    if (url.pathname.startsWith(resolve)) {
      const rest = url.pathname.slice(resolve.length).split("/");
      const name = rest.slice(1).map(decodeURIComponent).join("/");
      if (options.gated === true) return Response.json({ error: "gated" }, { status: 401 });
      const bytes = options.files[name];
      if (bytes === undefined) return Response.json({ error: "Entry not found" }, { status: 404 });
      let start = 0;
      let end = bytes.length;
      let status = 200;
      const match = range === undefined ? null : /^bytes=(\d+)-(\d*)$/.exec(range);
      if (match !== null) {
        start = Number(match[1]);
        end = match[2] === "" ? bytes.length : Number(match[2]) + 1;
        status = 206;
      }
      let body = bytes.subarray(start, end);
      let fail = false;
      if (options.dropAfter?.file === name && !dropped) {
        dropped = true;
        body = body.subarray(0, options.dropAfter.bytes);
        fail = true;
      }
      // Chunks are pulled one at a time, so a failure comes after the bytes
      // already delivered (an errored stream drops its queued chunks).
      let offset = 0;
      const stream = new ReadableStream<Uint8Array>(
        {
          pull(controller) {
            if (offset < body.length) {
              controller.enqueue(body.slice(offset, offset + chunkSize));
              offset += chunkSize;
            } else if (fail) controller.error(new TypeError("network error"));
            else controller.close();
          },
        },
        { highWaterMark: 0 },
      );
      return new Response(stream, {
        status,
        headers: {
          "content-length": String(end - start),
          ...(status === 206 ? { "content-range": `bytes ${start}-${end - 1}/${bytes.length}` } : {}),
        },
      });
    }
    return Response.json({ error: "not found" }, { status: 404 });
  };
  return { fetch: fetchImpl as typeof fetch, requests };
}

/** A minimal single-file safetensors checkpoint. */
export function safetensorsFile(tensors: Record<string, { dtype: string; shape: number[] }>): Uint8Array {
  let offset = 0;
  const header: Record<string, unknown> = {};
  for (const [name, { dtype, shape }] of Object.entries(tensors)) {
    const size = shape.reduce((n, d) => n * d, 1) * (dtype === "F32" ? 4 : 2);
    header[name] = { dtype, shape, data_offsets: [offset, offset + size] };
    offset += size;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  for (let i = 8 + json.length; i < out.length; i++) out[i] = i % 251;
  return out;
}

export const text = (s: string) => new TextEncoder().encode(s);
