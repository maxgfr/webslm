import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, it } from "vitest";

import { MemoryStore } from "../src/cache/memory.js";
import { NodeFsStore } from "../src/cache/node-fs.js";
import { PREFIX_CACHE_DIR, PrefixKvStore } from "../src/cache/prefix.js";
import { clearPrefixCache, prefixCacheUsage } from "../src/index.js";

const key = (n: number) => n.toString(16).padStart(64, "0");
const bytes = (n: number, fill: number) => new Uint8Array(n).fill(fill);

describe("PrefixKvStore", () => {
  it("stores, reads and removes entries", async () => {
    const store = new PrefixKvStore(new MemoryStore());
    expect(await store.contains(key(1))).toBe(false);
    expect(await store.get(key(1))).toBeUndefined();
    await store.put(key(1), bytes(10, 7));
    expect(await store.contains(key(1))).toBe(true);
    expect(await store.get(key(1))).toEqual(bytes(10, 7));
    expect(await store.usage()).toEqual({ entries: 1, bytes: 10 });
    await store.remove(key(1));
    expect(await store.contains(key(1))).toBe(false);
    await store.put(key(2), bytes(4, 1));
    await store.put(key(3), bytes(4, 2));
    await store.clear();
    expect(await store.usage()).toEqual({ entries: 0, bytes: 0 });
  });

  it("refuses keys that are not hashes", async () => {
    const store = new PrefixKvStore(new MemoryStore());
    await expect(store.put("../models", bytes(1, 0))).rejects.toThrow(/invalid prefix cache key/);
    await expect(store.get("ABC")).rejects.toThrow(/invalid prefix cache key/);
  });

  it("evicts the least recently used entries past its size limit", async () => {
    const memory = new MemoryStore();
    const store = new PrefixKvStore(memory, 25);
    await store.put(key(1), bytes(10, 1));
    await store.put(key(2), bytes(10, 2));
    // Reading the first makes the second the least recently used.
    await store.get(key(1));
    await store.put(key(3), bytes(10, 3));
    expect(await store.contains(key(1))).toBe(true);
    expect(await store.contains(key(2))).toBe(false);
    expect(await store.contains(key(3))).toBe(true);
    // An entry larger than the limit is not stored.
    await store.put(key(4), bytes(30, 4));
    expect(await store.contains(key(4))).toBe(false);
    expect((await store.usage()).bytes).toBeLessThanOrEqual(25);
    // Entries of other files under the cache root are left alone.
    expect((await memory.list(PREFIX_CACHE_DIR)).every((e) => e.path.startsWith(`${PREFIX_CACHE_DIR}/`))).toBe(true);
  });
});

describe("clearPrefixCache", () => {
  const dirs: string[] = [];
  afterAll(async () => {
    for (const dir of dirs) await rm(dir, { recursive: true, force: true });
  });

  it("reports and removes the entries of the cache directory, and nothing else", async () => {
    const cacheDir = await mkdtemp(join(tmpdir(), "webslm-prefix-"));
    dirs.push(cacheDir);
    await mkdir(join(cacheDir, PREFIX_CACHE_DIR), { recursive: true });
    await writeFile(join(cacheDir, PREFIX_CACHE_DIR, `${key(1)}.kv`), bytes(12, 0));
    await writeFile(join(cacheDir, PREFIX_CACHE_DIR, `${key(2)}.kv`), bytes(8, 0));
    await mkdir(join(cacheDir, "org", "model", "abc"), { recursive: true });
    await writeFile(join(cacheDir, "org", "model", "abc", "config.json"), "{}");

    expect(await prefixCacheUsage({ cacheDir })).toEqual({ entries: 2, bytes: 20 });
    await clearPrefixCache({ cacheDir });
    expect(await prefixCacheUsage({ cacheDir })).toEqual({ entries: 0, bytes: 0 });
    const left = await (await NodeFsStore.open(cacheDir)).list("");
    expect(left.map((e) => e.path)).toEqual(["org/model/abc/config.json"]);
  });
});
