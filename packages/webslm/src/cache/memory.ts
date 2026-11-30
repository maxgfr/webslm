/** In-memory cache: the last-resort fallback, and the store used by tests. */

import {
  concatChunks,
  pathSegments,
  resolveRange,
  type CacheEntry,
  type CacheStore,
  type CacheWriter,
} from "./store.js";

export class MemoryStore implements CacheStore {
  readonly kind = "memory";
  readonly resumable = true;
  readonly #files = new Map<string, Uint8Array>();

  async size(path: string): Promise<number | undefined> {
    return this.#files.get(key(path))?.length;
  }

  async openWriter(path: string, offset: number): Promise<CacheWriter> {
    const k = key(path);
    const existing = this.#files.get(k) ?? new Uint8Array(0);
    if (offset > existing.length) {
      throw new RangeError(`cannot write "${path}" from ${offset}: it holds ${existing.length} bytes`);
    }
    const chunks: Uint8Array[] = [existing.subarray(0, offset)];
    // Chunks are joined once, when the writer ends.
    const flush = () => {
      this.#files.set(k, concatChunks(chunks));
    };
    return {
      write: async (chunk) => {
        chunks.push(chunk.slice());
      },
      close: async () => flush(),
      abort: async () => flush(),
    };
  }

  async read(path: string, start?: number, end?: number): Promise<Uint8Array> {
    const file = this.#files.get(key(path));
    if (file === undefined) throw notFound(path);
    const [s, e] = resolveRange(path, file.length, start, end);
    return file.slice(s, e);
  }

  async list(prefix: string): Promise<CacheEntry[]> {
    const p = key(prefix);
    const entries: CacheEntry[] = [];
    for (const [path, bytes] of this.#files) {
      if (p === "" || path === p || path.startsWith(`${p}/`)) {
        entries.push({ path, size: bytes.length });
      }
    }
    return entries.sort((a, b) => a.path.localeCompare(b.path));
  }

  async remove(path: string): Promise<void> {
    const p = key(path);
    for (const k of [...this.#files.keys()]) {
      if (p === "" || k === p || k.startsWith(`${p}/`)) this.#files.delete(k);
    }
  }
}

function key(path: string): string {
  return pathSegments(path).join("/");
}

function notFound(path: string): Error {
  const error = new Error(`"${path}" is not in the cache`);
  error.name = "NotFoundError";
  return error;
}
