import { mkdir, mkdtemp, readdir, rm, stat, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, it } from "vitest";

import { MemoryStore } from "../src/cache/memory.js";
import { NodeFsStore } from "../src/cache/node-fs.js";
import { OpfsStore } from "../src/cache/opfs.js";
import {
  PREFIX_CACHE_DIR,
  PREFIX_INDEX_FILE,
  PREFIX_STALE_MS,
  PrefixKvStore,
  type PrefixKvStoreOptions,
  type RecencyChannel,
  weightsIdentity,
} from "../src/cache/prefix.js";
import { readText, writeText, type CacheStore, type CacheWriter } from "../src/cache/store.js";
import { clearPrefixCache, prefixCacheUsage } from "../src/index.js";
import { FakeDirectory } from "./fake-opfs.js";

const key = (n: number) => n.toString(16).padStart(64, "0");
const bytes = (n: number, fill: number) => new Uint8Array(n).fill(fill);
const entryPath = (n: number) => `${PREFIX_CACHE_DIR}/${key(n)}.kv`;
const indexPath = `${PREFIX_CACHE_DIR}/${PREFIX_INDEX_FILE}`;
const names = async (store: CacheStore) =>
  (await store.list(PREFIX_CACHE_DIR)).map((e) => e.path.slice(PREFIX_CACHE_DIR.length + 1));

const dirs: string[] = [];
afterAll(async () => {
  for (const dir of dirs) await rm(dir, { recursive: true, force: true });
});

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "webslm-prefix-"));
  dirs.push(dir);
  return dir;
}

/** A clock shared by the tabs of a test and by their files. */
function testClock(start = 1_000_000) {
  let time = start;
  return {
    now: () => ++time,
    advance: (ms: number) => {
      time += ms;
    },
  };
}

/**
 * A view of `inner` whose writers to the paths `match` accepts write half
 * of their first chunk, then wait for `release` (or fail, with `crash`).
 */
function pausing(inner: CacheStore, match: (path: string) => boolean, crash = false) {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => (release = resolve));
  let reached!: () => void;
  const paused = new Promise<void>((resolve) => (reached = resolve));
  const store: CacheStore = {
    kind: inner.kind,
    resumable: inner.resumable,
    size: (path) => inner.size(path),
    read: (path, start, end) => inner.read(path, start, end),
    list: (prefix) => inner.list(prefix),
    remove: (path) => inner.remove(path),
    ...(inner.rename === undefined ? {} : { rename: (from: string, to: string) => inner.rename!(from, to) }),
    ...(inner.touch === undefined ? {} : { touch: (path: string) => inner.touch!(path) }),
    openWriter: async (path, offset): Promise<CacheWriter> => {
      const writer = await inner.openWriter(path, offset);
      if (!match(path)) return writer;
      return {
        write: async (chunk) => {
          const half = chunk.length >> 1;
          await writer.write(chunk.subarray(0, half));
          reached();
          if (crash) throw new Error("the writer died");
          await gate;
          await writer.write(chunk.subarray(half));
        },
        close: () => writer.close(),
        abort: () => writer.abort(),
      };
    },
  };
  return { store, paused, release: () => release() };
}

/** Lets messages of `BroadcastChannel`s arrive. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 20));

const backends: [string, (clock: () => number) => Promise<CacheStore>][] = [
  ["memory", async () => new MemoryStore()],
  ["opfs with move", async (clock) => new OpfsStore(new FakeDirectory("webslm", "sync", { move: true, clock }))],
  ["opfs without move", async (clock) => new OpfsStore(new FakeDirectory("webslm", "sync", { clock }))],
  ["fs", async () => NodeFsStore.open(await tempDir())],
];

describe("what the entries are keyed by", () => {
  const files = [{ file: "model.safetensors", sizeBytes: 1000 }];

  it("tells apart the loads of weights nothing identifies", () => {
    // Two custom `fetch` sources read in ranges: same names and sizes, no hash.
    expect(weightsIdentity(undefined, undefined, undefined, files)).not.toEqual(
      weightsIdentity(undefined, undefined, undefined, files),
    );
  });

  it("is the same for every load of weights with a commit or a hash", () => {
    const hashed = [{ ...files[0]!, sha256: key(1) }];
    expect(weightsIdentity(undefined, undefined, undefined, hashed)).toEqual([`file=model.safetensors:1000:${key(1)}`]);
    expect(weightsIdentity("org/m", "main", "m.gguf", files)).toEqual([
      "source=org/m@main",
      "gguf=m.gguf",
      "file=model.safetensors:1000:?",
    ]);
  });
});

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
    await store.close();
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
    await store.close();
  });
});

describe.each(backends)("atomic prefix cache writes (%s)", (name, open) => {
  const ours = (path: string) => path.includes(key(1)) && !path.endsWith(".pending");

  it("never shows an entry being written to another tab", async () => {
    const clock = testClock();
    const backing = await open(clock.now);
    const { store, paused, release } = pausing(backing, ours);
    const writer = new PrefixKvStore(store, { now: clock.now, channel: null });
    const reader = new PrefixKvStore(backing, { now: clock.now, channel: null });

    const put = writer.put(key(1), bytes(64, 9));
    await paused;
    expect(await reader.contains(key(1))).toBe(false);
    expect(await reader.get(key(1))).toBeUndefined();
    expect(await reader.usage()).toEqual({ entries: 0, bytes: 0 });
    if (name === "opfs without move") {
      // Written in place, behind its pending marker.
      expect(await names(backing)).toEqual([`${key(1)}.kv`, `${key(1)}.pending`]);
    } else {
      // Only a temporary file (none yet in memory, which writes on close).
      const files = await names(backing);
      expect(files.length).toBe(name === "memory" ? 0 : 1);
      for (const file of files) expect(file).toMatch(new RegExp(`^${key(1)}\\.\\d+-[0-9a-z]+\\.tmp$`));
    }
    release();
    await put;
    expect(await reader.get(key(1))).toEqual(bytes(64, 9));
    expect(await names(backing)).toEqual([`${key(1)}.kv`]);
  });

  it("leaves nothing behind when a write fails", async () => {
    const clock = testClock();
    const backing = await open(clock.now);
    const { store } = pausing(backing, ours, true);
    const writer = new PrefixKvStore(store, { now: clock.now, channel: null });
    await expect(writer.put(key(1), bytes(64, 9))).rejects.toThrow(/died/);
    expect(await new PrefixKvStore(backing, { channel: null }).contains(key(1))).toBe(false);
    expect(await names(backing)).toEqual([]);
  });

  it("keeps an entry whole while it is written again", async () => {
    const clock = testClock();
    const backing = await open(clock.now);
    const reader = new PrefixKvStore(backing, { now: clock.now, channel: null });
    await reader.put(key(1), bytes(64, 1));
    const { store, paused, release } = pausing(backing, ours);
    const writer = new PrefixKvStore(store, { now: clock.now, channel: null });
    const put = writer.put(key(1), bytes(64, 2));
    // Without `rename`, a stored entry is not written again at all.
    const settled = await Promise.race([paused.then(() => "paused"), put.then(() => "done")]);
    expect(await reader.get(key(1))).toEqual(bytes(64, 1));
    release();
    await put;
    if (name === "opfs without move") expect(settled).toBe("done");
    const after = await reader.get(key(1));
    expect(after).toEqual(name === "opfs without move" ? bytes(64, 1) : bytes(64, 2));
  });
});

describe("abandoned prefix cache writes", () => {
  it("are swept an hour later, and fresh ones are kept", async () => {
    const clock = testClock();
    const backing = new OpfsStore(new FakeDirectory("webslm", "sync", { clock: clock.now }));
    // A tab that dies in the middle of a write: its marker and half its entry stay.
    const { store, paused } = pausing(backing, (path) => path.endsWith(".kv"));
    const dying = new PrefixKvStore(store, { now: clock.now, channel: null });
    void dying.put(key(1), bytes(64, 1));
    await paused;
    // A temporary file of a writer that died (this package's name, and the native engine's).
    await writeText(backing, `${PREFIX_CACHE_DIR}/${key(2)}.${clock.now()}-abc.tmp`, "x");
    await writeText(backing, `${PREFIX_CACHE_DIR}/${key(3)}.1234.5678.tmp`, "x");
    clock.advance(PREFIX_STALE_MS + 1);
    // Fresh ones: a write in progress elsewhere.
    await writeText(backing, `${PREFIX_CACHE_DIR}/${key(4)}.pending`, String(clock.now()));
    await writeText(backing, `${PREFIX_CACHE_DIR}/${key(4)}.kv`, "half");
    await writeText(backing, `${PREFIX_CACHE_DIR}/${key(5)}.${clock.now()}-def.tmp`, "x");

    const tab = new PrefixKvStore(backing, { now: clock.now, channel: null });
    expect(await tab.contains(key(1))).toBe(false);
    expect(await tab.contains(key(4))).toBe(false);
    await tab.put(key(6), bytes(8, 6));
    expect((await names(backing)).sort()).toEqual([
      `${key(4)}.kv`,
      `${key(4)}.pending`,
      expect.stringMatching(new RegExp(`^${key(5)}\\.\\d+-def\\.tmp$`)),
      `${key(6)}.kv`,
    ]);
    expect(await tab.usage()).toEqual({ entries: 1, bytes: 8 });
    // A writer may take over a key whose marker is stale.
    clock.advance(PREFIX_STALE_MS + 1);
    await tab.put(key(4), bytes(8, 4));
    expect(await tab.get(key(4))).toEqual(bytes(8, 4));
  });
});

describe.each([
  ["with move", true],
  ["without move", false],
] as const)("least recent use across tabs (opfs %s)", (_name, move) => {
  function tabs(options: Partial<PrefixKvStoreOptions> & { channels?: [RecencyChannel, RecencyChannel] } = {}) {
    const clock = testClock();
    const root = new FakeDirectory("webslm", "sync", { move, clock: clock.now });
    const make = (channel: RecencyChannel | null) =>
      new PrefixKvStore(new OpfsStore(root), { maxBytes: 25, now: clock.now, flushDelayMs: 1e9, channel, ...options });
    return {
      a: make(options.channels?.[0] ?? null),
      b: make(options.channels?.[1] ?? null),
      backing: new OpfsStore(root),
      clock,
    };
  }

  it("evicts by this tab's own uses alone without the index or a channel", async () => {
    const { a, b } = tabs();
    await a.put(key(1), bytes(10, 1));
    await a.put(key(2), bytes(10, 2));
    await b.get(key(1));
    await a.put(key(3), bytes(10, 3));
    // Tab A never heard of B's read: entry 1 was the oldest it knew.
    expect(await a.contains(key(1))).toBe(false);
    expect(await a.contains(key(2))).toBe(true);
  });

  it("shares reads through the index", async () => {
    const { a, b, backing } = tabs();
    await a.put(key(1), bytes(10, 1));
    await a.put(key(2), bytes(10, 2));
    await b.get(key(1));
    await b.flush();
    const index = JSON.parse((await readText(backing, indexPath))!);
    expect(index.version).toBe(1);
    expect(Object.keys(index.used)).toEqual([key(1)]);
    await a.put(key(3), bytes(10, 3));
    expect(await a.contains(key(1))).toBe(true);
    expect(await a.contains(key(2))).toBe(false);
    expect(await a.contains(key(3))).toBe(true);
    // The eviction wrote the index of what is left.
    const after = JSON.parse((await readText(backing, indexPath))!);
    expect(Object.keys(after.used).sort()).toEqual([key(1), key(3)]);
    expect(await a.usage()).toEqual({ entries: 2, bytes: 20 });
  });

  it("writes reads to the index on its own a moment later", async () => {
    const { a, backing } = tabs({ flushDelayMs: 5 });
    await a.put(key(1), bytes(10, 1));
    expect(await readText(backing, indexPath)).toBeUndefined();
    await a.get(key(1));
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(Object.keys(JSON.parse((await readText(backing, indexPath))!).used)).toEqual([key(1)]);
    await a.close();
  });

  it("shares reads, writes and removals through a BroadcastChannel", async () => {
    const name = `webslm-test-${Math.random()}`;
    const { a, b, backing } = tabs({ channels: [new BroadcastChannel(name), new BroadcastChannel(name)] });
    try {
      await a.put(key(1), bytes(10, 1));
      await a.put(key(2), bytes(10, 2));
      await b.get(key(1));
      await settle();
      // Nothing in the index: A knows of the read from the channel.
      expect(await readText(backing, indexPath)).toBeUndefined();
      await a.put(key(3), bytes(10, 3));
      expect(await a.contains(key(1))).toBe(true);
      expect(await a.contains(key(2))).toBe(false);
      // B's own write evicts by the same shared order.
      await settle();
      await b.get(key(1));
      await settle();
      await b.put(key(4), bytes(10, 4));
      expect(await b.contains(key(3))).toBe(false);
      expect(await b.contains(key(1))).toBe(true);
      expect(await b.contains(key(4))).toBe(true);
    } finally {
      await a.close();
      await b.close();
    }
  });

  it("repairs an index that disagrees with the files", async () => {
    const { a, b, backing, clock } = tabs();
    await a.put(key(1), bytes(10, 1));
    await a.put(key(2), bytes(10, 2));
    // An index naming a missing entry, and entry 1 as the latest used.
    const future = clock.now() + 1_000;
    await writeText(
      backing,
      indexPath,
      JSON.stringify({ version: 1, used: { [key(1)]: future, [key(9)]: future, junk: 1 } }),
    );
    await b.put(key(3), bytes(10, 3));
    expect(await b.contains(key(1))).toBe(true);
    expect(await b.contains(key(2))).toBe(false);
    const repaired = JSON.parse((await readText(backing, indexPath))!);
    expect(Object.keys(repaired.used).sort()).toEqual([key(1), key(3)]);
    expect(repaired.used[key(1)]).toBe(future);

    // An index that cannot be parsed is rebuilt from the files.
    await writeText(backing, indexPath, '{"version": 1, "used": {');
    await b.put(key(4), bytes(10, 4));
    expect(await b.usage()).toEqual({ entries: 2, bytes: 20 });
    const rebuilt = JSON.parse((await readText(backing, indexPath))!);
    expect(Object.keys(rebuilt.used).sort()).toEqual(
      (await names(backing)).filter((n) => n.endsWith(".kv")).map((n) => n.slice(0, 64)).sort(),
    );
  });
});

describe("prefix cache directory in Node", () => {
  it("writes through a temporary file and orders eviction by modification time", async () => {
    const dir = await tempDir();
    const a = new PrefixKvStore(await NodeFsStore.open(dir), 25);
    const b = new PrefixKvStore(await NodeFsStore.open(dir), 25);
    const files = join(dir, PREFIX_CACHE_DIR);
    await a.put(key(1), bytes(10, 1));
    await a.put(key(2), bytes(10, 2));
    // Older files, as if written by another process an hour ago (1) and a minute ago (2).
    const now = Date.now() / 1000;
    await utimes(join(files, `${key(1)}.kv`), now - 3600, now - 3600);
    await utimes(join(files, `${key(2)}.kv`), now - 60, now - 60);
    // B's read touches the file, which A sees.
    await b.get(key(1));
    expect((await stat(join(files, `${key(1)}.kv`))).mtimeMs).toBeGreaterThan((now - 60) * 1000);
    const c = new PrefixKvStore(await NodeFsStore.open(dir), 25);
    await c.put(key(3), bytes(10, 3));
    expect(await c.contains(key(1))).toBe(true);
    expect(await c.contains(key(2))).toBe(false);
    // No index: the native engine and the command-line tool order by modification time too.
    expect((await readdir(files)).sort()).toEqual([`${key(1)}.kv`, `${key(3)}.kv`]);
    await Promise.all([a.close(), b.close(), c.close()]);
  });

  it("sweeps temporary files of writers that died, the native engine's too", async () => {
    const dir = await tempDir();
    const files = join(dir, PREFIX_CACHE_DIR);
    await mkdir(files, { recursive: true });
    const old = Date.now() / 1000 - 2 * 3600;
    await writeFile(join(files, `${key(2)}.4242.1700000000000000000.tmp`), "x");
    await utimes(join(files, `${key(2)}.4242.1700000000000000000.tmp`), old, old);
    await writeFile(join(files, `${key(3)}.4242.1800000000000000000.tmp`), "x");
    const store = new PrefixKvStore(await NodeFsStore.open(dir));
    await store.put(key(1), bytes(4, 1));
    expect((await readdir(files)).sort()).toEqual([`${key(1)}.kv`, `${key(3)}.4242.1800000000000000000.tmp`]);
  });
});

describe("files of others in the prefix cache directory", () => {
  it("are neither counted, swept nor removed", async () => {
    const dir = await tempDir();
    const files = join(dir, PREFIX_CACHE_DIR);
    await mkdir(join(files, "drafts"), { recursive: true });
    const old = Date.now() / 1000 - 2 * 3600;
    const theirs = [
      "notes.tmp",
      "export.123-abc.tmp",
      "table.kv",
      `${key(1)}.draft.tmp`,
      `${key(1)}.kv.bak`,
      "index.json.tmp",
      join("drafts", `${key(1)}.kv`),
    ];
    for (const name of theirs) {
      await writeFile(join(files, name), "mine");
      await utimes(join(files, name), old, old);
    }
    const left = async () =>
      (await (await NodeFsStore.open(files)).list("")).map((e) => e.path).sort();
    const expected = theirs.map((name) => name.split("\\").join("/")).sort();

    const store = new PrefixKvStore(await NodeFsStore.open(dir), 10);
    await store.put(key(2), bytes(8, 2));
    await store.put(key(3), bytes(8, 3));
    expect(await store.usage()).toEqual({ entries: 1, bytes: 8 });
    await store.clear();
    expect(await left()).toEqual(expected);
    await store.put(key(2), bytes(8, 2));
    await store.close();
    await clearPrefixCache({ cacheDir: dir });
    expect(await left()).toEqual(expected);
  });
});

describe("clearPrefixCache", () => {
  it("reports and removes the entries of the cache directory, and nothing else", async () => {
    const cacheDir = await tempDir();
    await mkdir(join(cacheDir, PREFIX_CACHE_DIR), { recursive: true });
    await writeFile(join(cacheDir, PREFIX_CACHE_DIR, `${key(1)}.kv`), bytes(12, 0));
    await writeFile(join(cacheDir, PREFIX_CACHE_DIR, `${key(2)}.kv`), bytes(8, 0));
    // Not entries: a write in progress and an index.
    await writeFile(join(cacheDir, PREFIX_CACHE_DIR, `${key(3)}.123-abc.tmp`), bytes(5, 0));
    await writeFile(join(cacheDir, PREFIX_CACHE_DIR, PREFIX_INDEX_FILE), "{}");
    await mkdir(join(cacheDir, "org", "model", "abc"), { recursive: true });
    await writeFile(join(cacheDir, "org", "model", "abc", "config.json"), "{}");

    expect(await prefixCacheUsage({ cacheDir })).toEqual({ entries: 2, bytes: 20 });
    await clearPrefixCache({ cacheDir });
    expect(await prefixCacheUsage({ cacheDir })).toEqual({ entries: 0, bytes: 0 });
    const left = await (await NodeFsStore.open(cacheDir)).list("");
    expect(left.map((e) => e.path)).toEqual(["org/model/abc/config.json"]);
  });
});
