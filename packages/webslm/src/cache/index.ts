/** Picks the cache store of the current environment. */

import { isNode } from "../runtime.js";
import { CacheApiStore } from "./cache-api.js";
import { MemoryStore } from "./memory.js";
import { NodeFsStore } from "./node-fs.js";
import { OpfsStore } from "./opfs.js";
import type { CacheStore } from "./store.js";

export type { CacheEntry, CacheStore, CacheWriter } from "./store.js";

let memory: MemoryStore | undefined;

/** The shared in-memory store (per JavaScript realm). */
export function memoryStore(): MemoryStore {
  memory ??= new MemoryStore();
  return memory;
}

/**
 * The store downloads go to: a directory in Node, else OPFS, else the Cache
 * API, else memory.
 */
export async function openStore(options: { cacheDir?: string } = {}): Promise<CacheStore> {
  if (isNode()) {
    return NodeFsStore.open(options.cacheDir);
  }
  return (await OpfsStore.open()) ?? (await CacheApiStore.open()) ?? memoryStore();
}

/**
 * Every persistent store that may hold models in this environment (OPFS and
 * the Cache API in browsers, the cache directory in Node), for listing and
 * deleting.
 */
export async function openAllStores(options: { cacheDir?: string } = {}): Promise<CacheStore[]> {
  if (isNode()) {
    return [await NodeFsStore.open(options.cacheDir)];
  }
  const stores: CacheStore[] = [];
  const opfs = await OpfsStore.open();
  if (opfs !== undefined) stores.push(opfs);
  const cacheApi = await CacheApiStore.open();
  if (cacheApi !== undefined) stores.push(cacheApi);
  if (memory !== undefined) stores.push(memory);
  return stores;
}
