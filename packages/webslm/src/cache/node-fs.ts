/**
 * Directory store for Node.js, in the command-line tool's cache directory
 * (see {@link resolveCacheDir}).
 */

import { importNode } from "../runtime.js";
import {
  pathSegments,
  resolveRange,
  type CacheEntry,
  type CacheStore,
  type CacheWriter,
} from "./store.js";

interface Stats {
  size: number;
  mtimeMs: number;
  isDirectory(): boolean;
}
interface FileHandle {
  write(buffer: Uint8Array, offset: number, length: number, position: number): Promise<{ bytesWritten: number }>;
  read(buffer: Uint8Array, offset: number, length: number, position: number): Promise<{ bytesRead: number }>;
  truncate(length: number): Promise<void>;
  sync(): Promise<void>;
  close(): Promise<void>;
  stat(): Promise<Stats>;
}
interface Dirent {
  name: string;
  isDirectory(): boolean;
  isFile(): boolean;
}
interface FsPromises {
  open(path: string, flags: string): Promise<FileHandle>;
  stat(path: string): Promise<Stats>;
  mkdir(path: string, options: { recursive: true }): Promise<unknown>;
  readdir(path: string, options: { withFileTypes: true }): Promise<Dirent[]>;
  rm(path: string, options: { recursive: true; force: true }): Promise<void>;
  rename(from: string, to: string): Promise<void>;
  utimes(path: string, atime: Date, mtime: Date): Promise<void>;
}
interface PathModule {
  join(...parts: string[]): string;
  dirname(path: string): string;
  isAbsolute(path: string): boolean;
}
interface OsModule {
  homedir(): string;
  platform(): string;
}

/** What the default cache directory depends on. */
export interface CacheDirEnvironment {
  /** `process.platform`: `"darwin"`, `"win32"`, `"linux"`... */
  readonly platform: string;
  readonly env: Readonly<Record<string, string | undefined>>;
  /** The home directory; `undefined` or `""` when unknown. */
  readonly homedir: string | undefined;
}

/**
 * The cache directory, by the command-line tool's rules (`Cache::from_env`
 * in crates/webslm-hub/src/cache.rs), so that both share one cache:
 * `$WEBSLM_CACHE_DIR`, else `~/Library/Caches/webslm` on macOS,
 * `%LOCALAPPDATA%\webslm\cache` on Windows, `$XDG_CACHE_HOME/webslm` (an
 * absolute `XDG_CACHE_HOME`) or `~/.cache/webslm` elsewhere. `path` is the
 * platform's path module (`node:path`, or its `win32`/`posix` flavour).
 */
export function resolveCacheDir(
  environment: CacheDirEnvironment,
  path: Pick<PathModule, "join" | "isAbsolute">,
): string {
  const { platform, env } = environment;
  const custom = env.WEBSLM_CACHE_DIR;
  if (custom) return custom;
  const home = environment.homedir || undefined;
  const noHome = () => new Error("cannot find the home directory; set WEBSLM_CACHE_DIR");
  if (platform === "darwin") {
    if (home === undefined) throw noHome();
    return path.join(home, "Library", "Caches", "webslm");
  }
  const localAppData = env.LOCALAPPDATA;
  if (platform === "win32" && localAppData) return path.join(localAppData, "webslm", "cache");
  const xdg = env.XDG_CACHE_HOME;
  if (xdg && path.isAbsolute(xdg)) return path.join(xdg, "webslm");
  if (home === undefined) throw noHome();
  return path.join(home, ".cache", "webslm");
}

/** The default cache directory in Node (see {@link resolveCacheDir}). */
export async function defaultCacheDir(): Promise<string> {
  const env =
    (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env ?? {};
  const path = await importNode<PathModule>("path");
  if (env.WEBSLM_CACHE_DIR) return env.WEBSLM_CACHE_DIR;
  const os = await importNode<OsModule>("os");
  let homedir: string | undefined;
  try {
    homedir = os.homedir();
  } catch {
    homedir = undefined;
  }
  return resolveCacheDir({ platform: os.platform(), env, homedir }, path);
}

export class NodeFsStore implements CacheStore {
  readonly kind = "fs";
  readonly resumable = true;
  readonly root: string;
  readonly #fs: FsPromises;
  readonly #path: PathModule;

  private constructor(root: string, fs: FsPromises, path: PathModule) {
    this.root = root;
    this.#fs = fs;
    this.#path = path;
  }

  /** Opens (and creates) the cache directory `root` (default {@link defaultCacheDir}). */
  static async open(root?: string): Promise<NodeFsStore> {
    const fs = await importNode<FsPromises>("fs/promises");
    const path = await importNode<PathModule>("path");
    const dir = root ?? (await defaultCacheDir());
    await fs.mkdir(dir, { recursive: true });
    return new NodeFsStore(dir, fs, path);
  }

  #resolve(path: string): string {
    return this.#path.join(this.root, ...pathSegments(path));
  }

  async size(path: string): Promise<number | undefined> {
    try {
      const stats = await this.#fs.stat(this.#resolve(path));
      return stats.isDirectory() ? undefined : stats.size;
    } catch (error) {
      if (isMissing(error)) return undefined;
      throw error;
    }
  }

  async openWriter(path: string, offset: number): Promise<CacheWriter> {
    const file = this.#resolve(path);
    await this.#fs.mkdir(this.#path.dirname(file), { recursive: true });
    const size = (await this.size(path)) ?? 0;
    if (offset > size) throw new RangeError(`cannot write "${path}" from ${offset}: it is shorter`);
    const handle = await this.#fs.open(file, size === 0 ? "w" : "r+");
    try {
      await handle.truncate(offset);
    } catch (error) {
      await handle.close();
      throw error;
    }
    let position = offset;
    let closed = false;
    const finish = async () => {
      if (closed) return;
      closed = true;
      try {
        await handle.sync();
      } finally {
        await handle.close();
      }
    };
    return {
      write: async (chunk) => {
        // A write may take only part of the bytes (a disk almost full).
        let done = 0;
        while (done < chunk.length) {
          const { bytesWritten } = await handle.write(chunk, done, chunk.length - done, position);
          if (bytesWritten === 0) throw new Error(`cannot write "${path}": no byte was written`);
          done += bytesWritten;
          position += bytesWritten;
        }
      },
      close: finish,
      abort: finish,
    };
  }

  async read(path: string, start?: number, end?: number): Promise<Uint8Array> {
    let handle: FileHandle;
    try {
      handle = await this.#fs.open(this.#resolve(path), "r");
    } catch (error) {
      if (isMissing(error)) {
        const missing = new Error(`"${path}" is not in the cache`);
        missing.name = "NotFoundError";
        throw missing;
      }
      throw error;
    }
    try {
      const { size } = await handle.stat();
      const [s, e] = resolveRange(path, size, start, end);
      const out = new Uint8Array(e - s);
      let done = 0;
      while (done < out.length) {
        const { bytesRead } = await handle.read(out, done, out.length - done, s + done);
        if (bytesRead === 0) throw new Error(`unexpected end of "${path}"`);
        done += bytesRead;
      }
      return out;
    } finally {
      await handle.close();
    }
  }

  async list(prefix: string): Promise<CacheEntry[]> {
    const segments = pathSegments(prefix);
    const entries: CacheEntry[] = [];
    const walk = async (dir: string, base: string) => {
      let children: Dirent[];
      try {
        children = await this.#fs.readdir(dir, { withFileTypes: true });
      } catch (error) {
        if (isMissing(error)) return;
        throw error;
      }
      for (const child of children) {
        const path = base === "" ? child.name : `${base}/${child.name}`;
        const full = this.#path.join(dir, child.name);
        if (child.isDirectory()) await walk(full, path);
        else if (child.isFile()) {
          let stats: Stats;
          try {
            stats = await this.#fs.stat(full);
          } catch (error) {
            // Removed (or renamed) by another process since the listing.
            if (isMissing(error)) continue;
            throw error;
          }
          entries.push({ path, size: stats.size, modified: stats.mtimeMs });
        }
      }
    };
    await walk(this.#path.join(this.root, ...segments), segments.join("/"));
    return entries.sort((a, b) => a.path.localeCompare(b.path));
  }

  async remove(path: string): Promise<void> {
    const segments = pathSegments(path);
    if (segments.length === 0) {
      for (const child of await this.#fs.readdir(this.root, { withFileTypes: true })) {
        await this.#fs.rm(this.#path.join(this.root, child.name), { recursive: true, force: true });
      }
      return;
    }
    await this.#fs.rm(this.#resolve(path), { recursive: true, force: true });
  }

  /** `rename(2)`: atomic within the cache directory. */
  async rename(from: string, to: string): Promise<void> {
    const target = this.#resolve(to);
    await this.#fs.mkdir(this.#path.dirname(target), { recursive: true });
    await this.#fs.rename(this.#resolve(from), target);
  }

  async touch(path: string): Promise<void> {
    const now = new Date();
    await this.#fs.utimes(this.#resolve(path), now, now);
  }
}

function isMissing(error: unknown): boolean {
  const code = (error as { code?: unknown } | null)?.code;
  return code === "ENOENT" || code === "ENOTDIR";
}
