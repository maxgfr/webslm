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
 * Several tabs, workers or processes may share the entries, so a reader
 * never sees part of an entry:
 *
 * - Stores that can rename (the cache directory in Node, OPFS where the
 *   browser has `FileSystemHandle.move`, the Cache API, memory) get each
 *   entry written to a temporary file `<key>.<time>-<random>.tmp`, then
 *   moved onto `<key>.kv`, like the native engine's `DiskStore`.
 * - Elsewhere (OPFS without `move`), a writer first creates `<key>.pending`,
 *   writes `<key>.kv` in place, then removes the marker: readers ignore an
 *   entry whose marker exists, and an entry already stored is never
 *   written over.
 *
 * Temporary files and markers of writers that died are removed an hour
 * later, when a write lists the directory.
 *
 * Past `maxBytes`, a write removes the least recently used entries. Their
 * last use is shared by every user of the store: in Node, by the
 * modification time of the files (a read touches the file, as the native
 * engine does); in browsers, by the index `prefix-kv/index.json` (the last
 * use of each entry, written a moment after reads and after evictions) and
 * by messages on a `BroadcastChannel`, which tell the other tabs of reads,
 * writes and removals at once. The files are the truth: the index only
 * orders them, and one that lists missing entries, or cannot be parsed, is
 * repaired from the files.
 *
 * The store is best-effort: every entry also carries a checksum, the engine
 * drops one it cannot read and computes the prefix again.
 */

import { joinPath, readText, type CacheEntry, type CacheStore } from "./store.js";

/** Directory of the entries, under the cache root. */
export const PREFIX_CACHE_DIR = "prefix-kv";

/** Default size limit of the entries: 1 GB. */
export const DEFAULT_PREFIX_CACHE_BYTES = 1_000_000_000;

/** The shared index of last uses (browsers), under {@link PREFIX_CACHE_DIR}. */
export const PREFIX_INDEX_FILE = "index.json";

/** Age past which a temporary file or a pending marker belongs to a writer that died. */
export const PREFIX_STALE_MS = 3_600_000;

/** What tells the weights of a load from others, in the fingerprint its entries are keyed by. */
export function weightsIdentity(
  repo: string | undefined,
  revision: string | undefined,
  gguf: string | undefined,
  files: readonly { readonly file: string; readonly sizeBytes?: number; readonly sha256?: string }[],
): string[] {
  const known = repo !== undefined && revision !== undefined;
  // Weights read through a custom `fetch` in ranges are never hashed: nothing tells them from
  // others of the same sizes, so what they store serves this load alone.
  const unknown = !known && files.some((f) => f.sha256 === undefined);
  return [
    ...(known ? [`source=${repo}@${revision}`] : []),
    ...(unknown ? [`load=${Date.now()}-${Math.random()}`] : []),
    ...(gguf === undefined ? [] : [`gguf=${gguf}`]),
    ...files.map((f) => `file=${f.file}:${f.sizeBytes ?? "?"}:${f.sha256 ?? "?"}`),
  ];
}

const KEY = /^[0-9a-f]{64}$/;
const SUFFIX = ".kv";
const TEMP_SUFFIX = ".tmp";
const PENDING_SUFFIX = ".pending";
const ENTRY_NAME = /^([0-9a-f]{64})\.kv$/;
const PENDING_NAME = /^([0-9a-f]{64})\.pending$/;
/**
 * Temporary files: `<key>.<ms>-<random>.tmp` (or `index.`...) of this package,
 * which carry their creation time, and `<key>.<process>.<time>.tmp` of the
 * native engine.
 */
const TEMP_NAME = /^(?:[0-9a-f]{64}|index)\.(?:(\d+)-[0-9a-z]+|\d+\.\d+)\.tmp$/;
const INDEX_VERSION = 1;
const DEFAULT_FLUSH_DELAY_MS = 2_000;

/** What the prefix cache holds. */
export interface PrefixCacheUsage {
  readonly entries: number;
  readonly bytes: number;
}

/**
 * Messages between the stores of several tabs: the `BroadcastChannel`
 * subset used here.
 */
export interface RecencyChannel {
  postMessage(message: unknown): void;
  addEventListener(type: "message", listener: (event: { readonly data: unknown }) => void): void;
  close(): void;
}

export interface PrefixKvStoreOptions {
  /** Size limit of the entries, default {@link DEFAULT_PREFIX_CACHE_BYTES}. */
  readonly maxBytes?: number;
  /**
   * Where the last uses are exchanged with the other tabs. Default: a
   * `BroadcastChannel` named `webslm-prefix-kv:<store kind>` for OPFS and
   * the Cache API when the realm has one, none otherwise; `null` for none.
   * {@link PrefixKvStore.close} closes it.
   */
  readonly channel?: RecencyChannel | null;
  /** How long reads wait before they are written to the shared index, default 2 s. */
  readonly flushDelayMs?: number;
  /** Clock, in milliseconds since the epoch (tests). */
  readonly now?: () => number;
}

/** A message on the channel: last uses, removed keys, or a cleared cache. */
type RecencyMessage =
  | { readonly v: 1; readonly used: readonly (readonly [string, number])[] }
  | { readonly v: 1; readonly removed: readonly string[] }
  | { readonly v: 1; readonly cleared: true };

/**
 * The entries of a listing of {@link PREFIX_CACHE_DIR}: files `<key>.kv`
 * with no pending marker (temporary files, markers and the index left out).
 */
export function prefixEntries(files: readonly CacheEntry[]): CacheEntry[] {
  const pending = new Set<string>();
  for (const file of files) {
    const match = PENDING_NAME.exec(childName(file.path) ?? "");
    if (match !== null) pending.add(match[1]!);
  }
  return files.filter((file) => {
    const match = ENTRY_NAME.exec(childName(file.path) ?? "");
    return match !== null && !pending.has(match[1]!);
  });
}

/** The name of a file directly under {@link PREFIX_CACHE_DIR}, `undefined` for anything else. */
function childName(path: string): string | undefined {
  const prefix = `${PREFIX_CACHE_DIR}/`;
  if (!path.startsWith(prefix)) return undefined;
  const name = path.slice(prefix.length);
  return name.includes("/") ? undefined : name;
}

/**
 * Removes the entries, and the index, markers and temporary files of their
 * writers. Anything else in the directory is not ours, and stays.
 */
export async function clearPrefixEntries(store: CacheStore): Promise<void> {
  for (const { path } of await store.list(PREFIX_CACHE_DIR)) {
    const name = childName(path);
    if (name === undefined) continue;
    const own = name === PREFIX_INDEX_FILE || [ENTRY_NAME, PENDING_NAME, TEMP_NAME].some((r) => r.test(name));
    if (own) await store.remove(path);
  }
}

function keyOf(path: string): string | undefined {
  return ENTRY_NAME.exec(childName(path) ?? "")?.[1];
}

let lastTime = 0;
/** `Date.now()`, made strictly increasing within the realm so that uses never tie. */
function monotonicNow(): number {
  const time = Date.now();
  lastTime = time > lastTime ? time : lastTime + 1;
  return lastTime;
}

function defaultChannel(store: CacheStore): RecencyChannel | undefined {
  if (store.kind !== "opfs" && store.kind !== "cache-api") return undefined;
  const Channel = (globalThis as { BroadcastChannel?: new (name: string) => RecencyChannel })
    .BroadcastChannel;
  if (typeof Channel !== "function") return undefined;
  try {
    return new Channel(`webslm-prefix-kv:${store.kind}`);
  } catch {
    return undefined;
  }
}

/**
 * The prefix cache entries of a {@link CacheStore}, at most `maxBytes` in
 * all: past it, a write removes the entries least recently used by any tab
 * or process sharing the store (see the module documentation). The engine
 * calls `contains`, `get`, `put`, `remove` and `clear`; {@link close}
 * releases the channel and writes the last reads to the index.
 */
export class PrefixKvStore {
  readonly #store: CacheStore;
  readonly #maxBytes: number;
  readonly #now: () => number;
  readonly #flushDelayMs: number;
  readonly #channel: RecencyChannel | undefined;
  /** Writes go to a temporary file renamed into place (else: pending markers). */
  readonly #atomic: boolean;
  /** Last uses live in the shared index (else: in the files' modification times). */
  readonly #indexed: boolean;
  /** Last use of each entry known here: reads and writes of this store, and of the other tabs. */
  readonly #used = new Map<string, number>();
  /** Whether reads of this store are not in the index yet. */
  #dirty = false;
  #timer: ReturnType<typeof setTimeout> | undefined;
  #closed = false;

  constructor(store: CacheStore, options: number | PrefixKvStoreOptions = {}) {
    const opts: PrefixKvStoreOptions = typeof options === "number" ? { maxBytes: options } : options;
    this.#store = store;
    this.#maxBytes = opts.maxBytes ?? DEFAULT_PREFIX_CACHE_BYTES;
    this.#now = opts.now ?? monotonicNow;
    this.#flushDelayMs = opts.flushDelayMs ?? DEFAULT_FLUSH_DELAY_MS;
    this.#atomic = typeof store.rename === "function";
    this.#indexed = typeof store.touch !== "function";
    this.#channel = opts.channel === null ? undefined : (opts.channel ?? defaultChannel(store));
    if (this.#channel !== undefined) {
      this.#channel.addEventListener("message", (event) => this.#receive(event.data));
    }
  }

  #path(key: string): string {
    if (!KEY.test(key)) throw new Error(`invalid prefix cache key "${key}"`);
    return joinPath(PREFIX_CACHE_DIR, `${key}${SUFFIX}`);
  }

  async contains(key: string): Promise<boolean> {
    if ((await this.#store.size(this.#path(key))) === undefined) return false;
    return this.#atomic || (await this.#pendingSince(key)) === undefined;
  }

  async get(key: string): Promise<Uint8Array | undefined> {
    if (!(await this.contains(key))) return undefined;
    const path = this.#path(key);
    const bytes = await this.#store.read(path);
    await this.#markUsed(key, path);
    return bytes;
  }

  async put(key: string, bytes: Uint8Array): Promise<void> {
    const path = this.#path(key);
    if (bytes.byteLength > this.#maxBytes) return;
    if (this.#atomic) {
      const temp = joinPath(
        PREFIX_CACHE_DIR,
        `${key}.${this.#now()}-${Math.random().toString(36).slice(2, 10)}${TEMP_SUFFIX}`,
      );
      try {
        await this.#write(temp, bytes);
        await this.#store.rename!(temp, path);
      } catch (error) {
        await this.#store.remove(temp).catch(() => {});
        throw error;
      }
    } else {
      // An entry is never written over in place: a reader may be in it.
      if (await this.contains(key)) {
        await this.#markUsed(key, path);
        return;
      }
      const since = await this.#pendingSince(key);
      // Another writer is storing it.
      if (since !== undefined && this.#now() - since <= PREFIX_STALE_MS) return;
      const pending = this.#pendingPath(key);
      await this.#write(pending, new TextEncoder().encode(String(this.#now())));
      try {
        await this.#write(path, bytes);
      } catch (error) {
        // The entry goes first: readers see the marker until it is gone.
        await this.#store.remove(path).catch(() => {});
        await this.#store.remove(pending).catch(() => {});
        throw error;
      }
      await this.#store.remove(pending);
    }
    const time = this.#now();
    this.#used.set(key, time);
    this.#post({ v: 1, used: [[key, time]] });
    await this.#evict(key);
  }

  async remove(key: string): Promise<void> {
    const path = this.#path(key);
    this.#used.delete(key);
    await this.#store.remove(path);
    this.#post({ v: 1, removed: [key] });
  }

  /** Removes every entry (and the index, and the files of writes in progress). */
  async clear(): Promise<void> {
    this.#used.clear();
    this.#dirty = false;
    await clearPrefixEntries(this.#store);
    this.#post({ v: 1, cleared: true });
  }

  async usage(): Promise<PrefixCacheUsage> {
    const entries = prefixEntries(await this.#store.list(PREFIX_CACHE_DIR));
    return { entries: entries.length, bytes: entries.reduce((n, e) => n + e.size, 0) };
  }

  /**
   * Writes the reads not yet in the shared index to it (merged with what
   * the other tabs wrote, without entries that are gone). Reads call it a
   * moment later on their own.
   */
  async flush(): Promise<void> {
    if (this.#timer !== undefined) {
      clearTimeout(this.#timer);
      this.#timer = undefined;
    }
    if (!this.#indexed || !this.#dirty) return;
    this.#dirty = false;
    const entries = prefixEntries(await this.#store.list(PREFIX_CACHE_DIR));
    await this.#writeIndex(entries, await this.#readIndex());
  }

  /** Writes pending reads to the index and closes the channel. */
  async close(): Promise<void> {
    if (this.#closed) return;
    this.#closed = true;
    try {
      await this.flush();
    } finally {
      this.#channel?.close();
    }
  }

  #pendingPath(key: string): string {
    return joinPath(PREFIX_CACHE_DIR, `${key}${PENDING_SUFFIX}`);
  }

  /** When the pending marker of `key` was created, `undefined` without one. */
  async #pendingSince(key: string): Promise<number | undefined> {
    const path = this.#pendingPath(key);
    if ((await this.#store.size(path)) === undefined) return undefined;
    const text = await readText(this.#store, path).catch(() => undefined);
    const time = Number(text);
    // A marker being written (empty) counts as fresh.
    return text !== undefined && text !== "" && Number.isFinite(time) ? time : this.#now();
  }

  async #write(path: string, bytes: Uint8Array): Promise<void> {
    const writer = await this.#store.openWriter(path, 0);
    try {
      await writer.write(bytes);
      await writer.close();
    } catch (error) {
      await writer.abort().catch(() => {});
      throw error;
    }
  }

  /** Records a read: in the file's modification time, or in the index and on the channel. */
  async #markUsed(key: string, path: string): Promise<void> {
    const time = this.#now();
    this.#used.set(key, time);
    this.#post({ v: 1, used: [[key, time]] });
    if (!this.#indexed) {
      await this.#store.touch?.(path).catch(() => {});
      return;
    }
    this.#dirty = true;
    if (this.#timer === undefined && !this.#closed) {
      this.#timer = setTimeout(() => {
        this.#timer = undefined;
        this.flush().catch(() => {});
      }, this.#flushDelayMs);
      (this.#timer as { unref?: () => void }).unref?.();
    }
  }

  #post(message: RecencyMessage): void {
    if (this.#channel === undefined || this.#closed) return;
    try {
      this.#channel.postMessage(message);
    } catch {
      // A closed channel: the others learn from the index.
    }
  }

  #receive(data: unknown): void {
    if (typeof data !== "object" || data === null || (data as { v?: unknown }).v !== 1) return;
    const message = data as Record<string, unknown>;
    if (Array.isArray(message.used)) {
      for (const item of message.used as unknown[]) {
        if (!Array.isArray(item)) continue;
        const [key, time] = item as unknown[];
        if (typeof key !== "string" || !KEY.test(key)) continue;
        if (typeof time !== "number" || !Number.isFinite(time)) continue;
        if (time > (this.#used.get(key) ?? -Infinity)) this.#used.set(key, time);
      }
    } else if (Array.isArray(message.removed)) {
      for (const key of message.removed as unknown[]) {
        if (typeof key === "string") this.#used.delete(key);
      }
    } else if (message.cleared === true) {
      this.#used.clear();
    }
  }

  /** The shared index: last use of each key, empty when absent or unreadable. */
  async #readIndex(): Promise<Map<string, number>> {
    const used = new Map<string, number>();
    let parsed: unknown;
    try {
      const text = await readText(this.#store, joinPath(PREFIX_CACHE_DIR, PREFIX_INDEX_FILE));
      if (text === undefined) return used;
      parsed = JSON.parse(text);
    } catch {
      return used;
    }
    const index = parsed as { version?: unknown; used?: unknown } | null;
    if (index?.version !== INDEX_VERSION || typeof index.used !== "object" || index.used === null) {
      return used;
    }
    for (const [key, time] of Object.entries(index.used as Record<string, unknown>)) {
      if (KEY.test(key) && typeof time === "number" && Number.isFinite(time)) used.set(key, time);
    }
    return used;
  }

  /**
   * Writes the index for `entries` (the files: other keys are dropped),
   * each with its latest use in `shared` and in this store.
   */
  async #writeIndex(entries: readonly CacheEntry[], shared: ReadonlyMap<string, number>): Promise<void> {
    const used: Record<string, number> = {};
    for (const entry of entries) {
      const key = keyOf(entry.path);
      if (key === undefined) continue;
      const time = Math.max(shared.get(key) ?? -Infinity, this.#used.get(key) ?? -Infinity);
      if (Number.isFinite(time)) used[key] = time;
    }
    const bytes = new TextEncoder().encode(JSON.stringify({ version: INDEX_VERSION, used }));
    const path = joinPath(PREFIX_CACHE_DIR, PREFIX_INDEX_FILE);
    if (!this.#atomic) {
      // Read whole or not at all: a torn index fails to parse and is rebuilt.
      await this.#write(path, bytes);
      return;
    }
    const temp = joinPath(
      PREFIX_CACHE_DIR,
      `index.${this.#now()}-${Math.random().toString(36).slice(2, 10)}${TEMP_SUFFIX}`,
    );
    try {
      await this.#write(temp, bytes);
      await this.#store.rename!(temp, path);
    } catch (error) {
      await this.#store.remove(temp).catch(() => {});
      throw error;
    }
  }

  /** Age of a temporary file or a marker, `undefined` when unknown. */
  async #age(file: CacheEntry, now: number): Promise<number | undefined> {
    if (file.modified !== undefined) return now - file.modified;
    const name = childName(file.path) ?? "";
    const created = TEMP_NAME.exec(name)?.[1];
    if (created !== undefined) return now - Number(created);
    const pending = PENDING_NAME.exec(name);
    if (pending !== null) return now - ((await this.#pendingSince(pending[1]!)) ?? now);
    return undefined;
  }

  /** Removes temporary files and markers of writers that died over {@link PREFIX_STALE_MS} ago. */
  async #sweep(files: readonly CacheEntry[]): Promise<CacheEntry[]> {
    const now = this.#now();
    const gone = new Set<string>();
    for (const file of files) {
      const name = childName(file.path);
      if (name === undefined) continue;
      const pending = PENDING_NAME.exec(name);
      if (!TEMP_NAME.test(name) && pending === null) continue;
      const age = await this.#age(file, now);
      if (age === undefined || age <= PREFIX_STALE_MS) continue;
      if (pending !== null) {
        // The entry it guarded was never finished.
        const entry = this.#path(pending[1]!);
        await this.#store.remove(entry).catch(() => {});
        gone.add(entry);
      }
      await this.#store.remove(file.path).catch(() => {});
      gone.add(file.path);
    }
    return files.filter((file) => !gone.has(file.path));
  }

  /** Removes the least recently used entries past the size limit, `kept` last. */
  async #evict(kept: string): Promise<void> {
    const files = await this.#sweep(await this.#store.list(PREFIX_CACHE_DIR));
    const entries = prefixEntries(files);
    let total = entries.reduce((n, e) => n + e.size, 0);
    if (total <= this.#maxBytes) return;
    const shared = this.#indexed ? await this.#readIndex() : new Map<string, number>();
    const lastUse = (entry: CacheEntry): number => {
      const key = keyOf(entry.path)!;
      if (key === kept) return Infinity;
      return Math.max(this.#used.get(key) ?? 0, shared.get(key) ?? 0, entry.modified ?? 0);
    };
    const order = new Map(entries.map((e) => [e.path, lastUse(e)]));
    entries.sort((a, b) => order.get(a.path)! - order.get(b.path)! || a.path.localeCompare(b.path));
    const removed: string[] = [];
    const left: CacheEntry[] = [];
    for (const entry of entries) {
      const key = keyOf(entry.path)!;
      if (total <= this.#maxBytes || key === kept) {
        left.push(entry);
        continue;
      }
      await this.#store.remove(entry.path);
      this.#used.delete(key);
      removed.push(key);
      total -= entry.size;
    }
    if (removed.length > 0) this.#post({ v: 1, removed });
    if (this.#indexed) {
      // The index of the entries left: reads not written yet go in too.
      this.#dirty = false;
      await this.#writeIndex(left, shared);
    }
  }
}
