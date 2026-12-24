import { mkdtempSync, rmSync } from "node:fs";
import { open } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, posix, win32 } from "node:path";

import { afterAll, describe, expect, it, vi } from "vitest";

import { CacheApiStore, type CacheLike } from "../src/cache/cache-api.js";
import { MemoryStore } from "../src/cache/memory.js";
import {
  CLI_MANIFEST_FILE,
  cacheBytesIn,
  checkRepoId,
  deleteCachedModelIn,
  listCachedModelsIn,
  readCliManifest,
  readManifest,
  readRef,
  writeCliManifest,
  writeManifest,
  writeRef,
} from "../src/cache/models.js";
import { NodeFsStore, resolveCacheDir, type CacheDirEnvironment } from "../src/cache/node-fs.js";
import { OpfsStore } from "../src/cache/opfs.js";
import { prepareHubCheckpoint } from "../src/download.js";
import { pathSegments, readText, writeText, type CacheStore } from "../src/cache/store.js";
import { FakeDirectory } from "./fake-opfs.js";
import { fakeHub, text } from "./helpers.js";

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
  ["opfs (with move)", async () => new OpfsStore(new FakeDirectory("webslm", "sync", { move: true }))],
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

it("keeps the file of an OPFS writable stream whose write fails", async () => {
  const store = new OpfsStore(new FakeDirectory("webslm", "writable", { quota: 6 }));
  await writeText(store, "f", "0123");
  const writer = await store.openWriter("f", 4);
  await writer.write(text("45"));
  await expect(writer.write(text("67"))).rejects.toMatchObject({ name: "QuotaExceededError" });
  await writer.abort();
  expect(await readText(store, "f")).toBe("0123");
});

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
    const listed = (await store.list("org/model")).map(({ path, size }) => ({ path, size }));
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

  it("renames files over others when it can", async () => {
    const store = await open();
    if (store.rename === undefined) {
      expect(store.kind).toBe("opfs");
      return;
    }
    await writeText(store, "d/a.tmp", "new");
    await writeText(store, "d/b", "old!");
    await store.rename("d/a.tmp", "d/b");
    expect(await readText(store, "d/b")).toBe("new");
    expect(await store.size("d/a.tmp")).toBeUndefined();
    await store.rename("d/b", "e/c");
    expect(await readText(store, "e/c")).toBe("new");
    expect((await store.list("")).map((e) => e.path)).toEqual(["e/c"]);
    await expect(store.rename("d/missing", "d/b")).rejects.toThrow();
  });
});

describe("CacheApiStore", () => {
  it("lists the files without reading them", async () => {
    const cache = new FakeCache();
    const store = new CacheApiStore(cache);
    const writer = await store.openWriter("org/m/model.safetensors", 0);
    await writer.write(new Uint8Array(1000));
    await writer.close();
    // Stored without its length.
    await cache.put("https://cache.webslm.invalid/org/m/config.json", new Response("{}"));
    const read: string[] = [];
    const counting = new CacheApiStore({
      match: async (url) => {
        const response = await cache.match(url);
        const blob = response?.blob.bind(response);
        if (response !== undefined && blob !== undefined) {
          response.blob = () => {
            read.push(url);
            return blob();
          };
        }
        return response;
      },
      put: (url, response) => cache.put(url, response),
      delete: (url) => cache.delete(url),
      keys: () => cache.keys(),
    });
    expect(await counting.list("")).toEqual([
      { path: "org/m/config.json", size: 2 },
      { path: "org/m/model.safetensors", size: 1000 },
    ]);
    expect(read).toEqual(["https://cache.webslm.invalid/org/m/config.json"]);
  });
});

describe("NodeFsStore", () => {
  it("finishes writes the system cuts short", async () => {
    const dir = mkdtempSync(join(tmpdir(), "webslm-short-"));
    try {
      const store = await NodeFsStore.open(dir);
      const probe = await open(join(dir, "probe"), "w");
      const prototype = Object.getPrototypeOf(probe) as typeof probe;
      await probe.close();
      const write = prototype.write;
      const lengths: number[] = [];
      const spy = vi.spyOn(prototype, "write").mockImplementation(function (
        this: typeof probe,
        bytes: unknown,
        offset?: unknown,
        length?: unknown,
        position?: unknown,
      ) {
        const part = Math.min(3, length as number);
        lengths.push(part);
        return Reflect.apply(write, this, [bytes, offset, part, position]);
      } as typeof write);
      try {
        const writer = await store.openWriter("a/b", 0);
        await writer.write(new TextEncoder().encode("0123456789"));
        await writer.write(new TextEncoder().encode("ab"));
        await writer.close();
      } finally {
        spy.mockRestore();
      }
      expect(lengths).toEqual([3, 3, 3, 1, 2]);
      expect(await readText(store, "a/b")).toBe("0123456789ab");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("a cache that cannot sync", () => {
  /** Runs `task` with `FileHandle.sync` failing, and checks that each handle was closed. */
  async function withFailingSync(task: (dir: string) => Promise<void>): Promise<void> {
    const dir = mkdtempSync(join(tmpdir(), "webslm-sync-"));
    const probe = await open(join(dir, "probe"), "w");
    const prototype = Object.getPrototypeOf(probe) as typeof probe;
    await probe.close();
    const handles: (typeof probe)[] = [];
    const sync = vi.spyOn(prototype, "sync").mockImplementation(async function (this: typeof probe) {
      handles.push(this);
      throw Object.assign(new Error("EIO: i/o error, fsync"), { code: "EIO" });
    });
    try {
      await task(dir);
      expect(handles.length).toBeGreaterThan(0);
      expect(handles.map((handle) => handle.fd)).toEqual(handles.map(() => -1));
    } finally {
      sync.mockRestore();
      for (const handle of handles) await handle.close().catch(() => {});
      rmSync(dir, { recursive: true, force: true });
    }
  }

  it("fails the write and closes the file", async () => {
    await withFailingSync(async (dir) => {
      const store = await NodeFsStore.open(dir);
      for (const end of ["close", "abort"] as const) {
        const writer = await store.openWriter("a", 0);
        await writer.write(text("abcd"));
        await expect(writer[end]()).rejects.toThrow("EIO");
      }
      await expect(writeText(store, "b", "text")).rejects.toThrow("EIO");
    });
  });

  it("fails a download, which is not listed", async () => {
    for (const [name, content] of [["m-Q8_0.gguf", text("GGUF")], ["empty.gguf", text("")]] as const) {
      await withFailingSync(async (dir) => {
        const store = await NodeFsStore.open(dir);
        const hub = fakeHub({ repo: "org/m", sha: "a".repeat(40), files: { [name]: content } });
        const load = prepareHubCheckpoint("org/m", undefined, { store, fetch: hub.fetch, retries: 2 });
        await expect(load).rejects.toMatchObject({ code: "CACHE", message: expect.stringContaining("EIO") });
        // One attempt: the connection is not the problem.
        expect(hub.requests.filter((r) => r.url.includes("/resolve/")).length).toBe(content.length === 0 ? 0 : 1);
        expect((await listCachedModelsIn(store)).filter((m) => m.revisions.some((r) => r.complete))).toEqual([]);
      });
    }
  });

  it("does not keep bytes that may not be on disk", async () => {
    await withFailingSync(async (dir) => {
      const store = await NodeFsStore.open(dir);
      const hub = fakeHub({
        repo: "org/m",
        sha: "a".repeat(40),
        files: { "m.gguf": text("GGUF 0123456789") },
        dropAfter: { file: "m.gguf", bytes: 7 },
      });
      const load = prepareHubCheckpoint("org/m", undefined, { store, fetch: hub.fetch, retries: 2 });
      await expect(load).rejects.toMatchObject({ code: "CACHE" });
      expect(await store.size(`org/m/${"a".repeat(40)}/m.gguf`)).toBeUndefined();
    });
  });

  it("closes the file in OPFS too", async () => {
    let closed = 0;
    const access = {
      getSize: () => 0,
      truncate: () => {},
      write: (bytes: Uint8Array) => bytes.length,
      flush: () => {
        throw new Error("flush failed");
      },
      close: () => {
        closed += 1;
      },
    };
    const root = { getFileHandle: async () => ({ kind: "file", createSyncAccessHandle: async () => access }) };
    const store = new OpfsStore(root as unknown as ConstructorParameters<typeof OpfsStore>[0]);
    await expect((await store.openWriter("a", 0)).close()).rejects.toThrow("flush failed");
    expect(closed).toBe(1);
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

describe("one repository among others", () => {
  const sha = "a".repeat(40);

  /** A complete snapshot of `repo` with a ref and converted weights. */
  async function addModel(store: CacheStore, repo: string): Promise<void> {
    await writeText(store, `${repo}/${sha}/config.json`, "{}");
    await writeText(store, `${repo}/${sha}/quantized/q8_0/weights.webslmq`, "q");
    await writeManifest(store, {
      version: 1,
      repo,
      sha,
      files: { "config.json": { size: 2, complete: true } },
      complete: true,
      updatedAt: new Date(0).toISOString(),
    });
    await writeRef(store, repo, "main", sha);
  }

  const repos = async (store: CacheStore) => (await listCachedModelsIn(store)).map((m) => m.repo);

  it("is removed alone: a name is not the owner of the same name", async () => {
    for (const [, open] of stores) {
      const store = await open();
      for (const repo of ["group/a", "group/b", "other/x"]) await addModel(store, repo);
      const before = (await store.list("")).map((e) => e.path);
      await deleteCachedModelIn(store, "group");
      expect((await store.list("")).map((e) => e.path)).toEqual(before);

      // A repository without an owner, next to those of the owner of that name.
      await addModel(store, "group");
      await deleteCachedModelIn(store, "group");
      expect(await repos(store)).toEqual(["group/a", "group/b", "other/x"]);
      expect((await store.list("")).map((e) => e.path)).toEqual(before);
      await addModel(store, "group");
      await deleteCachedModelIn(store, "group/a");
      await deleteCachedModelIn(store, "/group/b/");
      expect(await repos(store)).toEqual(["group", "other/x"]);
      await deleteCachedModelIn(store, "group");
      expect((await store.list("group")).length).toBe(0);
      expect(await repos(store)).toEqual(["other/x"]);
    }
  });

  it("is complete only while its files are", async () => {
    const complete = async (store: CacheStore) => (await listCachedModelsIn(store))[0]?.revisions[0]?.complete;
    for (const [, open] of stores) {
      const store = await open();
      await addModel(store, "org/m");
      const manifest = (await readManifest(store, "org/m", sha))!;
      await writeCliManifest(store, manifest, "main");
      expect(await complete(store)).toBe(true);
      await writeText(store, `org/m/${sha}/config.json`, "{");
      expect(await complete(store)).toBe(false);
      await store.remove(`org/m/${sha}/config.json`);
      expect(await complete(store)).toBe(false);
      await writeText(store, `org/m/${sha}/config.json`, "{}");
      expect(await complete(store)).toBe(true);
    }
  });
});

describe("cache directory in Node (the command-line tool's)", () => {
  const resolve = (environment: CacheDirEnvironment) =>
    resolveCacheDir(environment, environment.platform === "win32" ? win32 : posix);

  it("uses WEBSLM_CACHE_DIR everywhere", () => {
    for (const platform of ["darwin", "linux", "win32"]) {
      const env = { WEBSLM_CACHE_DIR: "/data/models", XDG_CACHE_HOME: "/xdg", LOCALAPPDATA: "C:\\Local" };
      expect(resolve({ platform, env, homedir: "/home/me" })).toBe("/data/models");
    }
    // Empty means unset.
    expect(resolve({ platform: "linux", env: { WEBSLM_CACHE_DIR: "" }, homedir: "/home/me" })).toBe(
      "/home/me/.cache/webslm",
    );
  });

  it("uses ~/Library/Caches on macOS, whatever XDG_CACHE_HOME says", () => {
    expect(resolve({ platform: "darwin", env: {}, homedir: "/Users/me" })).toBe("/Users/me/Library/Caches/webslm");
    expect(resolve({ platform: "darwin", env: { XDG_CACHE_HOME: "/Users/me/.cache" }, homedir: "/Users/me" })).toBe(
      "/Users/me/Library/Caches/webslm",
    );
  });

  it("uses an absolute XDG_CACHE_HOME, else ~/.cache, on Linux", () => {
    expect(resolve({ platform: "linux", env: {}, homedir: "/home/me" })).toBe("/home/me/.cache/webslm");
    expect(resolve({ platform: "linux", env: { XDG_CACHE_HOME: "/var/cache/me" }, homedir: "/home/me" })).toBe(
      "/var/cache/me/webslm",
    );
    expect(resolve({ platform: "linux", env: { XDG_CACHE_HOME: "relative" }, homedir: "/home/me" })).toBe(
      "/home/me/.cache/webslm",
    );
    expect(resolve({ platform: "freebsd", env: {}, homedir: "/home/me" })).toBe("/home/me/.cache/webslm");
  });

  it("uses %LOCALAPPDATA%\\webslm\\cache on Windows", () => {
    const homedir = "C:\\Users\\me";
    const local = { LOCALAPPDATA: "C:\\Users\\me\\AppData\\Local" };
    expect(resolve({ platform: "win32", env: local, homedir })).toBe("C:\\Users\\me\\AppData\\Local\\webslm\\cache");
    // Without LOCALAPPDATA, as elsewhere.
    expect(resolve({ platform: "win32", env: {}, homedir })).toBe("C:\\Users\\me\\.cache\\webslm");
    expect(resolve({ platform: "win32", env: { XDG_CACHE_HOME: "D:\\cache" }, homedir })).toBe("D:\\cache\\webslm");
    // LOCALAPPDATA means nothing elsewhere.
    expect(resolve({ platform: "linux", env: local, homedir: "/home/me" })).toBe("/home/me/.cache/webslm");
  });

  it("asks for WEBSLM_CACHE_DIR without a home directory", () => {
    expect(() => resolve({ platform: "darwin", env: {}, homedir: undefined })).toThrow(/WEBSLM_CACHE_DIR/);
    expect(() => resolve({ platform: "linux", env: {}, homedir: "" })).toThrow(/WEBSLM_CACHE_DIR/);
    expect(resolve({ platform: "linux", env: { XDG_CACHE_HOME: "/xdg" }, homedir: undefined })).toBe("/xdg/webslm");
  });
});

describe("snapshots of the command-line tool", () => {
  it("are listed as complete with their refs, without the manifests", async () => {
    const store = new MemoryStore();
    const sha = "c".repeat(40);
    await writeText(store, `org/pulled/${sha}/config.json`, "{}");
    await writeText(store, `org/pulled/${sha}/model.safetensors`, "1234");
    await writeText(
      store,
      `org/pulled/${sha}/${CLI_MANIFEST_FILE}`,
      JSON.stringify({
        repo: "org/pulled",
        revision: "main",
        sha,
        files: [
          { name: "config.json", size: 2, sha256: null, blob_id: null },
          { name: "model.safetensors", size: 4, sha256: "ab", blob_id: null },
        ],
        created_unix: 0,
      }),
    );
    await writeText(store, "org/pulled/refs/main", `${sha}\n`);
    await writeText(store, `org/pulled/refs/refs/pr/1`, sha);

    expect(await readRef(store, "org/pulled", "main")).toBe(sha);
    expect(await readRef(store, "org/pulled", "refs/pr/1")).toBe(sha);
    const manifest = await readCliManifest(store, "org/pulled", sha);
    expect(manifest).toMatchObject({
      complete: true,
      files: { "config.json": { size: 2, complete: true }, "model.safetensors": { size: 4, sha256: "ab" } },
    });

    const [model] = await listCachedModelsIn(store);
    expect(model?.repo).toBe("org/pulled");
    expect(model?.revisions).toEqual([
      {
        sha,
        refs: ["main", "refs/pr/1"],
        complete: true,
        sizeBytes: 6,
        files: [
          { name: "config.json", sizeBytes: 2 },
          { name: "model.safetensors", sizeBytes: 4 },
        ],
      },
    ]);

    // A file of another size: not usable, listed as incomplete.
    await writeText(store, `org/pulled/${sha}/model.safetensors`, "12");
    expect(await readCliManifest(store, "org/pulled", sha)).toBeUndefined();
    expect((await listCachedModelsIn(store))[0]?.revisions[0]?.complete).toBe(false);
  });

  it("get the command-line tool's manifest written once", async () => {
    const store = new MemoryStore();
    const sha = "d".repeat(40);
    await writeText(store, `org/m/${sha}/config.json`, "{}");
    const manifest = {
      version: 1 as const,
      repo: "org/m",
      sha,
      files: { "config.json": { size: 2, complete: true, sha256: "ff" } },
      complete: true,
      updatedAt: new Date(0).toISOString(),
    };
    await writeCliManifest(store, { ...manifest, complete: false }, "main");
    expect(await store.size(`org/m/${sha}/${CLI_MANIFEST_FILE}`)).toBeUndefined();
    await writeCliManifest(store, manifest, "main");
    const written = await readText(store, `org/m/${sha}/${CLI_MANIFEST_FILE}`);
    expect(JSON.parse(written!)).toMatchObject({
      repo: "org/m",
      revision: "main",
      sha,
      files: [{ name: "config.json", size: 2, sha256: "ff", blob_id: null }],
    });
    // An existing one (the command-line tool's, with blob ids) keeps its
    // entries and gains the files it lacks (another GGUF file of the commit).
    const cli = {
      repo: "org/m",
      revision: "main",
      sha,
      files: [{ name: "config.json", size: 2, sha256: null, blob_id: "b1" }],
      created_unix: 5,
    };
    await writeText(store, `org/m/${sha}/${CLI_MANIFEST_FILE}`, JSON.stringify(cli));
    await writeCliManifest(store, manifest, "main");
    expect(JSON.parse((await readText(store, `org/m/${sha}/${CLI_MANIFEST_FILE}`))!)).toEqual(cli);
    await writeCliManifest(
      store,
      { ...manifest, files: { ...manifest.files, "m-Q4_K_M.gguf": { size: 3, complete: true } } },
      "main",
    );
    expect(JSON.parse((await readText(store, `org/m/${sha}/${CLI_MANIFEST_FILE}`))!)).toEqual({
      ...cli,
      files: [...cli.files, { name: "m-Q4_K_M.gguf", size: 3, sha256: null, blob_id: null }],
    });
    // One it cannot read is left alone.
    await writeText(store, `org/m/${sha}/${CLI_MANIFEST_FILE}`, "kept");
    await writeCliManifest(store, manifest, "main");
    expect(await readText(store, `org/m/${sha}/${CLI_MANIFEST_FILE}`)).toBe("kept");
  });
});
