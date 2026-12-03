/**
 * Storage of the persistent prefix KV cache for the WebAssembly engine.
 *
 * The engine saves the state of a model (its KV cache, and the
 * convolution or recurrent states of hybrid models) at block boundaries of
 * a prompt, keyed by a hash of the model and of the tokens; a later prompt
 * that starts with the same tokens loads the longest stored state instead
 * of running the model over them. Entries are files `prefix-kv/<key>.kv`
 * of a {@link CacheStore}: OPFS in browsers (else the Cache API, else
 * memory), the cache directory in Node, where the native engine and the
 * command-line tool keep theirs in the same layout.
 *
 * The store is best-effort: every entry carries a checksum, the engine
 * drops one it cannot read and computes the prefix again.
 */

import { joinPath, type CacheStore } from "./store.js";

/** Directory of the entries, under the cache root. */
export const PREFIX_CACHE_DIR = "prefix-kv";

/** Default size limit of the entries: 1 GB. */
export const DEFAULT_PREFIX_CACHE_BYTES = 1_000_000_000;

const KEY = /^[0-9a-f]{64}$/;
const SUFFIX = ".kv";

/** What the prefix cache holds. */
export interface PrefixCacheUsage {
  readonly entries: number;
  readonly bytes: number;
}

/**
 * The prefix cache entries of a {@link CacheStore}, at most `maxBytes` in
 * all: past it, a write removes the entries least recently used in this
 * JavaScript realm (entries it has not touched first, oldest name first).
 * The engine calls `contains`, `get`, `put`, `remove` and `clear`.
 */
export class PrefixKvStore {
  readonly #store: CacheStore;
  readonly #maxBytes: number;
  /** Last use of each entry in this realm, for eviction. */
  readonly #used = new Map<string, number>();
  #tick = 0;

  constructor(store: CacheStore, maxBytes: number = DEFAULT_PREFIX_CACHE_BYTES) {
    this.#store = store;
    this.#maxBytes = maxBytes;
  }

  #path(key: string): string {
    if (!KEY.test(key)) throw new Error(`invalid prefix cache key "${key}"`);
    return joinPath(PREFIX_CACHE_DIR, `${key}${SUFFIX}`);
  }

  #touch(path: string): void {
    this.#used.set(path, ++this.#tick);
  }

  async contains(key: string): Promise<boolean> {
    return (await this.#store.size(this.#path(key))) !== undefined;
  }

  async get(key: string): Promise<Uint8Array | undefined> {
    const path = this.#path(key);
    if ((await this.#store.size(path)) === undefined) return undefined;
    const bytes = await this.#store.read(path);
    this.#touch(path);
    return bytes;
  }

  async put(key: string, bytes: Uint8Array): Promise<void> {
    const path = this.#path(key);
    if (bytes.byteLength > this.#maxBytes) return;
    const writer = await this.#store.openWriter(path, 0);
    try {
      await writer.write(bytes);
      await writer.close();
    } catch (error) {
      await writer.abort().catch(() => {});
      await this.#store.remove(path).catch(() => {});
      throw error;
    }
    this.#touch(path);
    await this.#evict(path);
  }

  async remove(key: string): Promise<void> {
    const path = this.#path(key);
    this.#used.delete(path);
    await this.#store.remove(path);
  }

  /** Removes every entry. */
  async clear(): Promise<void> {
    this.#used.clear();
    await this.#store.remove(PREFIX_CACHE_DIR);
  }

  async usage(): Promise<PrefixCacheUsage> {
    const entries = await this.#store.list(PREFIX_CACHE_DIR);
    return { entries: entries.length, bytes: entries.reduce((n, e) => n + e.size, 0) };
  }

  /** Removes the least recently used entries past the size limit, `kept` last. */
  async #evict(kept: string): Promise<void> {
    const entries = await this.#store.list(PREFIX_CACHE_DIR);
    let total = entries.reduce((n, e) => n + e.size, 0);
    if (total <= this.#maxBytes) return;
    const order = (path: string) => (path === kept ? Infinity : (this.#used.get(path) ?? 0));
    entries.sort((a, b) => order(a.path) - order(b.path) || a.path.localeCompare(b.path));
    for (const entry of entries) {
      if (total <= this.#maxBytes || entry.path === kept) break;
      await this.#store.remove(entry.path);
      this.#used.delete(entry.path);
      total -= entry.size;
    }
  }
}
