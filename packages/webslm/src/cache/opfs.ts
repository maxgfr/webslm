/**
 * Origin Private File System store.
 *
 * Files live under the `webslm/` directory of OPFS. In a dedicated worker,
 * writes go through synchronous access handles (fast, and the only writable
 * API in Safari); on the main thread through writable streams. Reads take a
 * `File` snapshot and slice it, which never locks the file. Where the
 * browser has `FileSystemHandle.move` (Chromium), {@link OpfsStore.rename}
 * moves a file into place; elsewhere the store has no `rename`.
 */

import {
  pathSegments,
  resolveRange,
  type CacheEntry,
  type CacheStore,
  type CacheWriter,
} from "./store.js";

/** The subset of `FileSystemSyncAccessHandle` used here. */
export interface SyncAccessHandle {
  write(buffer: Uint8Array, options?: { at?: number }): number;
  truncate(size: number): void;
  getSize(): number;
  flush(): void;
  close(): void;
}

/** The subset of `FileSystemWritableFileStream` used here. */
export interface WritableFileStream {
  write(data: Uint8Array): Promise<void>;
  seek(position: number): Promise<void>;
  truncate(size: number): Promise<void>;
  close(): Promise<void>;
}

/** The subset of `FileSystemFileHandle` used here. */
export interface FileHandle {
  readonly kind: "file";
  readonly name: string;
  getFile(): Promise<Blob & { readonly lastModified?: number }>;
  createSyncAccessHandle?: () => Promise<SyncAccessHandle>;
  createWritable?: (options?: { keepExistingData?: boolean }) => Promise<WritableFileStream>;
  /** `FileSystemHandle.move` (Chromium): renames the file, or moves it to another directory. */
  move?: (destination: DirectoryHandle, name: string) => Promise<void>;
}

/** The subset of `FileSystemDirectoryHandle` used here. */
export interface DirectoryHandle {
  readonly kind: "directory";
  readonly name: string;
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<DirectoryHandle>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<FileHandle>;
  removeEntry(name: string, options?: { recursive?: boolean }): Promise<void>;
  entries(): AsyncIterable<[string, DirectoryHandle | FileHandle]>;
  /** Present when the browser has `FileSystemHandle.move`. */
  move?: unknown;
}

/** Name of the directory holding the cache at the root of OPFS. */
export const OPFS_DIRECTORY = "webslm";

/** Returns the OPFS root, or `undefined` when OPFS is not available. */
export async function opfsRoot(): Promise<DirectoryHandle | undefined> {
  const storage = (
    globalThis as { navigator?: { storage?: { getDirectory?: () => Promise<unknown> } } }
  ).navigator?.storage;
  if (typeof storage?.getDirectory !== "function") return undefined;
  try {
    return (await storage.getDirectory()) as DirectoryHandle;
  } catch {
    return undefined;
  }
}

export class OpfsStore implements CacheStore {
  readonly kind = "opfs";
  readonly resumable = true;
  readonly #root: DirectoryHandle;
  /** Set when the browser can move files (`FileSystemHandle.move`). */
  readonly rename?: (from: string, to: string) => Promise<void>;

  /** `root` is the directory holding the cache (`webslm/` in OPFS). */
  constructor(root: DirectoryHandle) {
    this.#root = root;
    if (typeof root.move === "function") this.rename = (from, to) => this.#move(from, to);
  }

  /** Opens the cache in OPFS, or returns `undefined` when OPFS is unavailable. */
  static async open(): Promise<OpfsStore | undefined> {
    const root = await opfsRoot();
    if (root === undefined) return undefined;
    try {
      return new OpfsStore(await root.getDirectoryHandle(OPFS_DIRECTORY, { create: true }));
    } catch {
      return undefined;
    }
  }

  async #directory(segments: readonly string[], create: boolean): Promise<DirectoryHandle> {
    let dir = this.#root;
    for (const segment of segments) dir = await dir.getDirectoryHandle(segment, { create });
    return dir;
  }

  async #file(path: string, create: boolean): Promise<FileHandle> {
    const segments = pathSegments(path);
    const name = segments.pop();
    if (name === undefined) throw new Error("empty cache path");
    const dir = await this.#directory(segments, create);
    return dir.getFileHandle(name, { create });
  }

  async size(path: string): Promise<number | undefined> {
    try {
      return (await (await this.#file(path, false)).getFile()).size;
    } catch (error) {
      if (isMissing(error)) return undefined;
      throw error;
    }
  }

  async openWriter(path: string, offset: number): Promise<CacheWriter> {
    const handle = await this.#file(path, true);
    if (typeof handle.createSyncAccessHandle === "function") {
      const access = await handle.createSyncAccessHandle();
      try {
        if (offset > access.getSize()) {
          throw new RangeError(`cannot write "${path}" from ${offset}: it is shorter`);
        }
        access.truncate(offset);
      } catch (error) {
        access.close();
        throw error;
      }
      let position = offset;
      let closed = false;
      const finish = async () => {
        if (closed) return;
        closed = true;
        try {
          access.flush();
        } finally {
          access.close();
        }
      };
      return {
        write: async (chunk) => {
          let done = 0;
          while (done < chunk.length) {
            const written = access.write(chunk.subarray(done), { at: position });
            if (written <= 0) throw new Error(`short write to "${path}"`);
            done += written;
            position += written;
          }
        },
        close: finish,
        abort: finish,
      };
    }
    if (typeof handle.createWritable === "function") {
      if (offset > (await handle.getFile()).size) {
        throw new RangeError(`cannot write "${path}" from ${offset}: it is shorter`);
      }
      const stream = await handle.createWritable({ keepExistingData: true });
      try {
        await stream.truncate(offset);
        await stream.seek(offset);
      } catch (error) {
        await stream.close().catch(() => {});
        throw error;
      }
      let closed = false;
      let failed = false;
      const finish = async () => {
        if (closed) return;
        closed = true;
        await stream.close();
      };
      return {
        write: async (chunk) => {
          try {
            await stream.write(chunk);
          } catch (error) {
            failed = true;
            throw error;
          }
        },
        close: finish,
        // Closing commits what was written, so a later download can resume.
        // After a failed write the stream commits nothing: the file is as it
        // was, still the start of the download.
        abort: () => (failed ? finish().catch(() => {}) : finish()),
      };
    }
    throw new Error("this browser cannot write to the Origin Private File System");
  }

  async read(path: string, start?: number, end?: number): Promise<Uint8Array> {
    const file = await (await this.#file(path, false)).getFile();
    const [s, e] = resolveRange(path, file.size, start, end);
    return new Uint8Array(await file.slice(s, e).arrayBuffer());
  }

  async list(prefix: string): Promise<CacheEntry[]> {
    const segments = pathSegments(prefix);
    let dir: DirectoryHandle;
    try {
      dir = await this.#directory(segments, false);
    } catch (error) {
      if (isMissing(error)) return [];
      throw error;
    }
    const entries: CacheEntry[] = [];
    const walk = async (handle: DirectoryHandle, base: string) => {
      for await (const [name, child] of handle.entries()) {
        const path = base === "" ? name : `${base}/${name}`;
        if (child.kind === "directory") await walk(child, path);
        else {
          let file: Awaited<ReturnType<FileHandle["getFile"]>>;
          try {
            file = await child.getFile();
          } catch (error) {
            // Removed or moved by another tab since the listing.
            if (isMissing(error)) continue;
            throw error;
          }
          entries.push({
            path,
            size: file.size,
            ...(typeof file.lastModified === "number" ? { modified: file.lastModified } : {}),
          });
        }
      }
    };
    await walk(dir, segments.join("/"));
    return entries.sort((a, b) => a.path.localeCompare(b.path));
  }

  async remove(path: string): Promise<void> {
    const segments = pathSegments(path);
    const name = segments.pop();
    try {
      if (name === undefined) {
        for await (const [child] of this.#root.entries()) {
          await this.#root.removeEntry(child, { recursive: true });
        }
        return;
      }
      const dir = await this.#directory(segments, false);
      await dir.removeEntry(name, { recursive: true });
    } catch (error) {
      if (!isMissing(error)) throw error;
    }
  }

  async #move(from: string, to: string): Promise<void> {
    const handle = await this.#file(from, false);
    if (typeof handle.move !== "function") {
      const error = new Error("this browser cannot move files in the Origin Private File System");
      error.name = "NotSupportedError";
      throw error;
    }
    const segments = pathSegments(to);
    const name = segments.pop();
    if (name === undefined) throw new Error("empty cache path");
    const dir = await this.#directory(segments, true);
    try {
      await handle.move(dir, name);
    } catch (error) {
      // Versions of Chromium that refuse to replace a file: remove it, then
      // move again (a reader sees no file in between, never part of one).
      let exists = true;
      try {
        await dir.getFileHandle(name, { create: false });
      } catch {
        exists = false;
      }
      if (!exists) throw error;
      await dir.removeEntry(name);
      await handle.move(dir, name);
    }
  }
}

/** OPFS reports missing entries as `NotFoundError` (and wrong kinds as `TypeMismatchError`). */
function isMissing(error: unknown): boolean {
  const name = (error as { name?: unknown } | null)?.name;
  return name === "NotFoundError" || name === "TypeMismatchError";
}
