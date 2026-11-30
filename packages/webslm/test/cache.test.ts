import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, it } from "vitest";

import { CacheApiStore, type CacheLike } from "../src/cache/cache-api.js";
import { MemoryStore } from "../src/cache/memory.js";
import {
  cacheBytesIn,
  checkRepoId,
  deleteCachedModelIn,
  listCachedModelsIn,
  readManifest,
  readRef,
  writeManifest,
  writeRef,
} from "../src/cache/models.js";
import { NodeFsStore } from "../src/cache/node-fs.js";
import { OpfsStore } from "../src/cache/opfs.js";
import { pathSegments, readText, writeText, type CacheStore } from "../src/cache/store.js";
import { FakeDirectory } from "./fake-opfs.js";
import { text } from "./helpers.js";

/** A Cache API double backed by a map. */
class FakeCache implements CacheLike {
  readonly entries = new Map<string, Response>();
  async match(url: string) {
    return this.entries.get(url)?.clone();
  }
  async put(url: string, response: Response) {
    // Store a buffered copy, like a real cache.
    this.entries.set(url, new Response(await response.arrayBuffer(), { headers: response.headers }));
  }
  async delete(url: string) {
    return this.entries.delete(url);
  }
  async keys() {
    return [...this.entries.keys()].map((url) => ({ url }));
  }
}

const tempDirs: string[] = [];
afterAll(() => {
  for (const dir of tempDirs) rmSync(dir, { recursive: true, force: true });
});

const stores: [string, () => Promise<CacheStore>][] = [
  ["memory", async () => new MemoryStore()],
  ["opfs (sync access handles)", async () => new OpfsStore(new FakeDirectory("webslm", "sync"))],
  ["opfs (writable streams)", async () => new OpfsStore(new FakeDirectory("webslm", "writable"))],
  ["cache-api", async () => new CacheApiStore(new FakeCache())],
  [
    "fs",
    async () => {
      const dir = mkdtempSync(join(tmpdir(), "webslm-cache-"));
      tempDirs.push(dir);
      return NodeFsStore.open(dir);
    },
  ],
];

describe.each(stores)("%s store", (_name, open) => {
  it("writes, reads ranges and reports sizes", async () => {
    const store = await open();
    expect(await store.size("a/b/file.bin")).toBeUndefined();
    const writer = await store.openWriter("a/b/file.bin", 0);
    await writer.write(text("hello "));
    await writer.write(text("world"));
    await writer.close();
    expect(await store.size("a/b/file.bin")).toBe(11);
    expect(new TextDecoder().decode(await store.read("a/b/file.bin"))).toBe("hello world");
    expect(new TextDecoder().decode(await store.read("a/b/file.bin", 6, 11))).toBe("world");
    await expect(store.read("a/b/file.bin", 4, 20)).rejects.toThrow(/outside/);
    await expect(store.read("a/b/missing.bin")).rejects.toMatchObject({ name: "NotFoundError" });
  });

  it("resumes from an offset when it can", async () => {
    const store = await open();
    await writeText(store, "f", "0123456789");
    if (store.resumable) {
      const writer = await store.openWriter("f", 4);
      await writer.write(text("abc"));
      await writer.close();
      expect(await readText(store, "f")).toBe("0123abc");
    }
    await expect(store.openWriter("f", 999)).rejects.toThrow();
  });

  it("lists and removes trees", async () => {
    const store = await open();
    await writeText(store, "org/model/sha/config.json", "{}");
    await writeText(store, "org/model/sha/model.safetensors", "1234");
    await writeText(store, "org/other/sha/config.json", "{}");
    const listed = await store.list("org/model");
    expect(listed).toEqual([
      { path: "org/model/sha/config.json", size: 2 },
      { path: "org/model/sha/model.safetensors", size: 4 },
    ]);
    expect((await store.list("")).length).toBe(3);
    expect(await store.list("nope")).toEqual([]);
    await store.remove("org/model");
    expect((await store.list("")).map((e) => e.path)).toEqual(["org/other/sha/config.json"]);
    await store.remove("does/not/exist");
    await store.remove("");
    expect(await store.list("")).toEqual([]);
  });
});

describe("cache paths", () => {
  it("refuses paths escaping the root", () => {
    expect(() => pathSegments("a/../b")).toThrow();
    expect(() => pathSegments("a\\b")).toThrow();
    expect(pathSegments("/a//b/")).toEqual(["a", "b"]);
  });

  it("checks repository ids", () => {
    expect(checkRepoId(" org/name ")).toBe("org/name");
    expect(checkRepoId("gpt2")).toBe("gpt2");
    for (const bad of ["", "a/b/c", "../x", "a/..", "a b/c"]) expect(() => checkRepoId(bad)).toThrow();
  });
});

describe("cached models", () => {
  it("lists repositories with their revisions, refs and sizes, and deletes them", async () => {
    const store = new MemoryStore();
    const sha = "a".repeat(40);
    await writeText(store, `org/model/${sha}/config.json`, "{}");
    await writeText(store, `org/model/${sha}/model.safetensors`, "12345678");
    await writeManifest(store, {
      version: 1,
      repo: "org/model",
      sha,
      files: {
        "config.json": { size: 2, complete: true },
        "model.safetensors": { size: 8, complete: true },
      },
      complete: true,
      updatedAt: new Date(0).toISOString(),
    });
    await writeRef(store, "org/model", "main", sha);
    await writeText(store, "other/thing/x", "zz");

    expect(await readRef(store, "org/model", "main")).toBe(sha);
    expect((await readManifest(store, "org/model", sha))?.complete).toBe(true);
    expect(await readManifest(store, "org/model", "b".repeat(40))).toBeUndefined();

    const models = await listCachedModelsIn(store);
    expect(models).toEqual([
      {
        repo: "org/model",
        storage: "memory",
        sizeBytes: 10,
        revisions: [
          {
            sha,
            refs: ["main"],
            complete: true,
            sizeBytes: 10,
            files: [
              { name: "config.json", sizeBytes: 2 },
              { name: "model.safetensors", sizeBytes: 8 },
            ],
          },
        ],
      },
    ]);
    expect(await cacheBytesIn(store)).toBeGreaterThan(10);

    await deleteCachedModelIn(store, "org/model");
    expect(await listCachedModelsIn(store)).toEqual([]);
    expect((await store.list("")).map((e) => e.path)).toEqual(["other/thing/x"]);
  });
});
