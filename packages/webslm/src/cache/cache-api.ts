/**
 * Cache API store, the fallback when OPFS is unavailable. Files are stored
 * whole as responses of the `webslm` cache, so downloads cannot resume.
 */

import {
  pathSegments,
  resolveRange,
  type CacheEntry,
  type CacheStore,
  type CacheWriter,
} from "./store.js";

/** Name of the Cache API cache. */
export const CACHE_NAME = "webslm";
/** Origin of the synthetic URLs the files are stored under. */
const BASE_URL = "https://cache.webslm.invalid/";

/** The subset of `Cache` used here. */
export interface CacheLike {
  match(request: string): Promise<Response | undefined>;
  put(request: string, response: Response): Promise<void>;
  delete(request: string): Promise<boolean>;
  keys(): Promise<readonly { readonly url: string }[]>;
}

export class CacheApiStore implements CacheStore {
  readonly kind = "cache-api";
  readonly resumable = false;
  readonly #cache: CacheLike;
  readonly #blobs = new Map<string, Blob>();

  constructor(cache: CacheLike) {
    this.#cache = cache;
  }

  /** Opens the `webslm` cache, or returns `undefined` when the Cache API is unavailable. */
  static async open(): Promise<CacheApiStore | undefined> {
    const caches = (globalThis as { caches?: { open(name: string): Promise<CacheLike> } }).caches;
    if (caches === undefined) return undefined;
    try {
      return new CacheApiStore(await caches.open(CACHE_NAME));
    } catch {
      return undefined;
    }
  }

  async #blob(path: string): Promise<Blob | undefined> {
    const url = toUrl(path);
    const known = this.#blobs.get(url);
    if (known !== undefined) return known;
    const response = await this.#cache.match(url);
    if (response === undefined) return undefined;
    const blob = await response.blob();
    this.#blobs.set(url, blob);
    return blob;
  }

  /** The size written with the file, else the size of its body: reading that takes the whole file. */
  async #storedSize(path: string): Promise<number | undefined> {
    const header = (await this.#cache.match(toUrl(path)))?.headers.get("content-length") ?? "";
    return /^\d+$/.test(header) ? Number(header) : this.size(path);
  }

  async size(path: string): Promise<number | undefined> {
    return (await this.#blob(path))?.size;
  }

  async openWriter(path: string, offset: number): Promise<CacheWriter> {
    const url = toUrl(path);
    const kept = offset === 0 ? undefined : await this.#blob(path);
    if (offset !== 0 && (kept === undefined || kept.size < offset)) {
      throw new RangeError(`cannot write "${path}" from ${offset}: it is shorter`);
    }
    const parts: BlobPart[] = kept === undefined ? [] : [kept.slice(0, offset)];
    let done = false;
    return {
      write: async (chunk) => {
        parts.push(chunk.slice());
      },
      close: async () => {
        if (done) return;
        done = true;
        const blob = new Blob(parts);
        this.#blobs.delete(url);
        await this.#cache.put(
          url,
          new Response(blob, { headers: { "content-length": String(blob.size) } }),
        );
      },
      abort: async () => {
        // Incomplete files are not stored: the Cache API cannot append.
        done = true;
      },
    };
  }

  async read(path: string, start?: number, end?: number): Promise<Uint8Array> {
    const blob = await this.#blob(path);
    if (blob === undefined) {
      const error = new Error(`"${path}" is not in the cache`);
      error.name = "NotFoundError";
      throw error;
    }
    const [s, e] = resolveRange(path, blob.size, start, end);
    return new Uint8Array(await blob.slice(s, e).arrayBuffer());
  }

  async list(prefix: string): Promise<CacheEntry[]> {
    const p = pathSegments(prefix).join("/");
    const entries: CacheEntry[] = [];
    for (const request of await this.#cache.keys()) {
      const path = fromUrl(request.url);
      if (path === undefined) continue;
      if (p === "" || path === p || path.startsWith(`${p}/`)) {
        const size = (await this.#storedSize(path)) ?? 0;
        entries.push({ path, size });
      }
    }
    return entries.sort((a, b) => a.path.localeCompare(b.path));
  }

  async remove(path: string): Promise<void> {
    const p = pathSegments(path).join("/");
    for (const request of await this.#cache.keys()) {
      const stored = fromUrl(request.url);
      if (stored === undefined) continue;
      if (p === "" || stored === p || stored.startsWith(`${p}/`)) {
        this.#blobs.delete(request.url);
        await this.#cache.delete(request.url);
      }
    }
  }

  /** Stores the response of `from` under `to` (one atomic `put`), then deletes `from`. */
  async rename(from: string, to: string): Promise<void> {
    const source = toUrl(from);
    const target = toUrl(to);
    const response = await this.#cache.match(source);
    if (response === undefined) {
      const error = new Error(`"${from}" is not in the cache`);
      error.name = "NotFoundError";
      throw error;
    }
    if (source === target) return;
    this.#blobs.delete(target);
    await this.#cache.put(target, response);
    this.#blobs.delete(source);
    await this.#cache.delete(source);
  }
}

function toUrl(path: string): string {
  return BASE_URL + pathSegments(path).map(encodeURIComponent).join("/");
}

function fromUrl(url: string): string | undefined {
  if (!url.startsWith(BASE_URL)) return undefined;
  return url.slice(BASE_URL.length).split("/").map(decodeURIComponent).join("/");
}
