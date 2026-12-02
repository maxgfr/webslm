/** Listing and removing cached models, and reporting storage use. */

import { openAllStores } from "./cache/index.js";
import {
  cacheBytesIn,
  checkRepoId,
  deleteCachedModelIn,
  listCachedModelsIn,
  type CachedModel,
} from "./cache/models.js";
import { toWebslmError, WebslmError } from "./errors.js";

export type { CachedModel, CachedRevision } from "./cache/models.js";

export interface CacheOptions {
  /** Cache directory in Node (default `WEBSLM_CACHE_DIR`, else the command-line tool's: `~/Library/Caches/webslm` on macOS, `~/.cache/webslm` on Linux). */
  readonly cacheDir?: string;
}

/** Models downloaded into the cache (OPFS and Cache API in browsers, the cache directory in Node). */
export async function listCachedModels(options: CacheOptions = {}): Promise<CachedModel[]> {
  try {
    const stores = await openAllStores(options);
    const lists = await Promise.all(stores.map((s) => listCachedModelsIn(s)));
    return lists.flat().sort((a, b) => a.repo.localeCompare(b.repo));
  } catch (error) {
    throw toWebslmError(error, "CACHE");
  }
}

/** Removes every cached revision of `repo`. Resolves even when it was not cached. */
export async function deleteCachedModel(repo: string, options: CacheOptions = {}): Promise<void> {
  let id: string;
  try {
    id = checkRepoId(repo);
  } catch (error) {
    throw new WebslmError("INVALID_ARGUMENT", (error as Error).message);
  }
  try {
    for (const store of await openAllStores(options)) await deleteCachedModelIn(store, id);
  } catch (error) {
    throw toWebslmError(error, "CACHE");
  }
}

/** Storage used by webslm and, in browsers, the origin's usage and quota. */
export interface CacheUsage {
  /** Bytes held by webslm's cache. */
  readonly usedBytes: number;
  /** Bytes used by the whole origin (browsers), from `navigator.storage.estimate()`. */
  readonly originUsageBytes?: number;
  /** Bytes the origin may use (browsers). */
  readonly quotaBytes?: number;
  /** Whether the browser granted persistent storage. */
  readonly persisted?: boolean;
}

export async function cacheUsage(options: CacheOptions = {}): Promise<CacheUsage> {
  let usedBytes = 0;
  try {
    for (const store of await openAllStores(options)) usedBytes += await cacheBytesIn(store);
  } catch (error) {
    throw toWebslmError(error, "CACHE");
  }
  const storage = (
    globalThis as {
      navigator?: {
        storage?: {
          estimate?: () => Promise<{ usage?: number; quota?: number }>;
          persisted?: () => Promise<boolean>;
        };
      };
    }
  ).navigator?.storage;
  const usage: { -readonly [K in keyof CacheUsage]: CacheUsage[K] } = { usedBytes };
  try {
    const estimate = await storage?.estimate?.();
    if (estimate?.usage !== undefined) usage.originUsageBytes = estimate.usage;
    if (estimate?.quota !== undefined) usage.quotaBytes = estimate.quota;
    const persisted = await storage?.persisted?.();
    if (persisted !== undefined) usage.persisted = persisted;
  } catch {
    // Estimates are best effort.
  }
  return usage;
}
