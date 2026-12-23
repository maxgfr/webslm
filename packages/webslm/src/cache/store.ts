/**
 * Storage for downloaded checkpoints.
 *
 * Paths are relative to the cache root and use `/`:
 * `{repo}/{sha}/{file}` for files, `{repo}/{sha}/.webslm.json` for the
 * manifest and `{repo}/refs/{revision}` for resolved revisions. Each backend
 * places that tree somewhere of its own: the `webslm/` directory of OPFS, a
 * Cache API cache, a directory in Node, or memory.
 */

/** A file being written, appended to from the offset it was opened at. */
export interface CacheWriter {
  write(chunk: Uint8Array): Promise<void>;
  /**
   * Flushes and commits the file. When it rejects, the writer is closed all
   * the same and the bytes stored cannot be trusted.
   */
  close(): Promise<void>;
  /**
   * Discards a writer that will not be closed (the bytes written so far may
   * stay, unless it rejects: see {@link CacheWriter.close}).
   */
  abort(): Promise<void>;
}

/** A stored file and its size. */
export interface CacheEntry {
  readonly path: string;
  readonly size: number;
  /** Last modification, in milliseconds since the epoch, when the store knows it. */
  readonly modified?: number;
}

export interface CacheStore {
  /** `"opfs"`, `"cache-api"`, `"memory"` or `"fs"`. */
  readonly kind: string;
  /** Whether a partial file can be extended (resumable downloads). */
  readonly resumable: boolean;
  /** Size of a stored file, `undefined` when absent. */
  size(path: string): Promise<number | undefined>;
  /**
   * Opens `path` for writing from byte `offset`: bytes after it are dropped,
   * bytes before it are kept (`offset` must not exceed the current size).
   */
  openWriter(path: string, offset: number): Promise<CacheWriter>;
  /** Reads bytes `[start, end)` of a stored file, or the whole file. */
  read(path: string, start?: number, end?: number): Promise<Uint8Array>;
  /** Every stored file under `prefix` (a directory path, `""` for all). */
  list(prefix: string): Promise<CacheEntry[]>;
  /** Removes a file or a directory tree. Missing paths are ignored. */
  remove(path: string): Promise<void>;
  /**
   * Moves the file `from` onto `to`, replacing it, so that a reader of `to`
   * sees the old file or the new one whole, never part of it. Absent from
   * stores that cannot do it (OPFS without `FileSystemHandle.move`).
   */
  rename?(from: string, to: string): Promise<void>;
  /**
   * Sets the modification time of a file to now (its last use, for
   * eviction). Absent from stores that cannot do it cheaply.
   */
  touch?(path: string): Promise<void>;
}

/** Splits a cache path into its segments, refusing anything that could escape the root. */
export function pathSegments(path: string): string[] {
  const segments = path.split("/").filter((s) => s !== "");
  for (const segment of segments) {
    if (segment === "." || segment === ".." || segment.includes("\\")) {
      throw new Error(`invalid cache path "${path}"`);
    }
  }
  return segments;
}

/** Joins path segments with `/`. */
export function joinPath(...parts: string[]): string {
  return parts
    .flatMap((p) => p.split("/"))
    .filter((p) => p !== "")
    .join("/");
}

/** Reads a stored UTF-8 text file, `undefined` when absent. */
export async function readText(store: CacheStore, path: string): Promise<string | undefined> {
  if ((await store.size(path)) === undefined) return undefined;
  return new TextDecoder().decode(await store.read(path));
}

/** Writes a whole UTF-8 text file. */
export async function writeText(store: CacheStore, path: string, text: string): Promise<void> {
  const writer = await store.openWriter(path, 0);
  try {
    await writer.write(new TextEncoder().encode(text));
    await writer.close();
  } catch (error) {
    // The first failure is the one to report.
    await writer.abort().catch(() => {});
    throw error;
  }
}

/** Concatenates chunks into one array. */
export function concatChunks(chunks: readonly Uint8Array[], total?: number): Uint8Array {
  const length = total ?? chunks.reduce((n, c) => n + c.length, 0);
  const out = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

/** Validates a `[start, end)` range against a file size and returns it resolved. */
export function resolveRange(
  path: string,
  size: number,
  start?: number,
  end?: number,
): [number, number] {
  const s = start ?? 0;
  const e = end ?? size;
  if (!Number.isInteger(s) || !Number.isInteger(e) || s < 0 || e < s || e > size) {
    throw new RangeError(`range ${s}..${e} is outside "${path}" (${size} bytes)`);
  }
  return [s, e];
}
