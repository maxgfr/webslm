import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { afterAll, afterEach, describe, expect, it, vi } from "vitest";

import { MemoryStore } from "../src/cache/memory.js";
import { CLI_MANIFEST_FILE, filePath, readManifest } from "../src/cache/models.js";
import { NodeFsStore } from "../src/cache/node-fs.js";
import { CacheApiStore } from "../src/cache/cache-api.js";
import { prepareHubCheckpoint } from "../src/download.js";
import { WebslmError } from "../src/errors.js";
import type { LoadProgress } from "../src/types.js";
import { fakeHub, nodeHasher, safetensorsFile, sha256, text } from "./helpers.js";

const REPO = "org/tiny";
const SHA = "0123456789abcdef0123456789abcdef01234567";

function repoFiles(): Record<string, Uint8Array> {
  return {
    "config.json": text('{"model_type":"llama"}'),
    "tokenizer.json": text('{"model":{}}'),
    "tokenizer_config.json": text('{"chat_template":"{{ messages }}"}'),
    "README.md": text("# tiny"),
    "model.safetensors": safetensorsFile({ "model.embed_tokens.weight": { dtype: "BF16", shape: [8, 4] } }),
  };
}

describe("prepareHubCheckpoint", () => {
  it("downloads the needed files once, then reads offline", async () => {
    const files = repoFiles();
    const hub = fakeHub({ repo: REPO, sha: SHA, files });
    const store = new MemoryStore();
    const progress: LoadProgress[] = [];

    const first = await prepareHubCheckpoint(REPO, undefined, {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
      onProgress: (p) => progress.push(p),
    });
    expect(first.sha).toBe(SHA);
    expect(first.fromCache).toBe(false);
    // README is not a checkpoint file.
    expect([...first.files].sort()).toEqual(
      ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"].sort(),
    );
    expect(first.info["model.safetensors"]?.sha256).toBe(sha256(files["model.safetensors"]!));
    expect(await first.read("model.safetensors", 0, 8)).toEqual(files["model.safetensors"]!.subarray(0, 8));
    expect(await first.read("generation_config.json")).toBeNull();
    expect(hub.requests.some((r) => r.url.includes("README"))).toBe(false);

    const downloads = progress.filter((p) => p.phase === "download");
    const total = Object.entries(files)
      .filter(([name]) => name !== "README.md")
      .reduce((n, [, b]) => n + b.length, 0);
    expect(downloads.at(-1)).toMatchObject({ overallLoadedBytes: total, overallTotalBytes: total });
    expect(progress[0]?.phase).toBe("resolve");

    // Second load: the cached ref and manifest are enough, no request at all.
    const offline = fakeHub({ repo: REPO, sha: SHA, files: {} });
    const failingFetch = (async () => {
      throw new TypeError("offline");
    }) as typeof fetch;
    const second = await prepareHubCheckpoint(REPO, "main", { store, fetch: failingFetch });
    expect(second.fromCache).toBe(true);
    expect(offline.requests).toEqual([]);
    expect(await second.read("config.json")).toEqual(files["config.json"]);

    // A sha revision is served from the cache as well.
    const bySha = await prepareHubCheckpoint(REPO, SHA, { store, fetch: failingFetch });
    expect(bySha.fromCache).toBe(true);
  });

  describe("with Web Locks", () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    /** `navigator.locks` with the lock held by another tab until `release`. */
    function heldLocks() {
      let release = () => {};
      const held = new Promise<void>((resolve) => {
        release = resolve;
      });
      const request = async (_name: string, options: { signal?: AbortSignal }, task: () => Promise<unknown>) => {
        await new Promise<void>((resolve, reject) => {
          void held.then(resolve);
          options.signal?.addEventListener("abort", () => reject(options.signal?.reason));
        });
        return task();
      };
      vi.stubGlobal("navigator", { locks: { request } });
      return () => release();
    }

    it("stops waiting for the download of another tab when aborted", async () => {
      heldLocks();
      const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
      const controller = new AbortController();
      const load = prepareHubCheckpoint(REPO, undefined, {
        store: new MemoryStore(),
        fetch: hub.fetch,
        signal: controller.signal,
      });
      const settled = vi.fn();
      load.catch(settled);
      await vi.waitFor(() => expect(hub.requests.length).toBe(1));
      controller.abort(new Error("stop"));
      await vi.waitFor(() => expect(settled).toHaveBeenCalled());
      await expect(load).rejects.toMatchObject({ code: "ABORTED", message: "stop" });
    });

    it("downloads once the lock is free", async () => {
      const release = heldLocks();
      const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
      const load = prepareHubCheckpoint(REPO, undefined, { store: new MemoryStore(), fetch: hub.fetch });
      await vi.waitFor(() => expect(hub.requests.length).toBe(1));
      release();
      expect((await load).sha).toBe(SHA);
    });

    it("downloads without a lock in documents that cannot have one", async () => {
      const request = async () => {
        throw new DOMException("Access to the Locks API is denied in this context.", "SecurityError");
      };
      vi.stubGlobal("navigator", { locks: { request } });
      const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
      const checkpoint = await prepareHubCheckpoint(REPO, undefined, { store: new MemoryStore(), fetch: hub.fetch });
      expect(checkpoint.sha).toBe(SHA);
    });
  });

  describe("offline mode (WEBSLM_OFFLINE)", () => {
    afterEach(() => {
      vi.unstubAllEnvs();
    });

    it("loads a pulled model without any request, and refuses to download", async () => {
      const files = repoFiles();
      const hub = fakeHub({ repo: REPO, sha: SHA, files });
      const store = new MemoryStore();
      await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch, createHasher: nodeHasher });
      const before = hub.requests.length;

      vi.stubEnv("WEBSLM_OFFLINE", "1");
      const cached = await prepareHubCheckpoint(REPO, "main", { store, fetch: hub.fetch });
      expect(cached.fromCache).toBe(true);
      expect(await cached.read("config.json")).toEqual(files["config.json"]);
      expect(hub.requests.length).toBe(before);

      // Not pulled: no request either, a NETWORK error that says why.
      await expect(
        prepareHubCheckpoint("org/other", "main", { store: new MemoryStore(), fetch: hub.fetch }),
      ).rejects.toMatchObject({ code: "NETWORK", message: expect.stringContaining("offline mode") });
      expect(hub.requests.length).toBe(before);

      vi.stubEnv("WEBSLM_OFFLINE", "");
      vi.stubEnv("HF_HUB_OFFLINE", "true");
      await expect(
        prepareHubCheckpoint("org/other", "main", { store: new MemoryStore(), fetch: hub.fetch }),
      ).rejects.toMatchObject({ code: "NETWORK" });
    });
  });

  it("resumes an interrupted download with a Range request", async () => {
    const files = repoFiles();
    const weights = files["model.safetensors"]!;
    const hub = fakeHub({
      repo: REPO,
      sha: SHA,
      files,
      dropAfter: { file: "model.safetensors", bytes: 50 },
      chunkSize: 10,
    });
    const store = new MemoryStore();
    const checkpoint = await prepareHubCheckpoint(REPO, "main", {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
      retries: 3,
    });
    const weightRequests = hub.requests.filter((r) => r.url.endsWith("model.safetensors"));
    expect(weightRequests).toHaveLength(2);
    expect(weightRequests[0]?.range).toBeUndefined();
    expect(weightRequests[1]?.range).toBe("bytes=50-");
    expect(await checkpoint.read("model.safetensors")).toEqual(weights);
    expect(checkpoint.info["model.safetensors"]?.sha256).toBe(sha256(weights));
  });

  it("resumes a partial file left by an earlier session", async () => {
    const files = repoFiles();
    const weights = files["model.safetensors"]!;
    const store = new MemoryStore();
    const writer = await store.openWriter(filePath(REPO, SHA, "model.safetensors"), 0);
    await writer.write(weights.subarray(0, 30));
    await writer.close();
    const hub = fakeHub({ repo: REPO, sha: SHA, files });
    const checkpoint = await prepareHubCheckpoint(REPO, "main", {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
    });
    const request = hub.requests.find((r) => r.url.endsWith("model.safetensors"));
    expect(request?.range).toBe("bytes=30-");
    expect(checkpoint.info["model.safetensors"]?.sha256).toBe(sha256(weights));
    expect((await readManifest(store, REPO, SHA))?.complete).toBe(true);
  });

  it("restarts from zero when the store cannot append", async () => {
    const files = repoFiles();
    const cache = new Map<string, Response>();
    const store = new CacheApiStore({
      match: async (url) => cache.get(url)?.clone(),
      put: async (url, response) => {
        cache.set(url, new Response(await response.arrayBuffer()));
      },
      delete: async (url) => cache.delete(url),
      keys: async () => [...cache.keys()].map((url) => ({ url })),
    });
    const hub = fakeHub({
      repo: REPO,
      sha: SHA,
      files,
      dropAfter: { file: "model.safetensors", bytes: 20 },
    });
    const checkpoint = await prepareHubCheckpoint(REPO, "main", {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
    });
    const ranges = hub.requests.filter((r) => r.url.endsWith("model.safetensors")).map((r) => r.range);
    expect(ranges).toEqual([undefined, undefined]);
    expect(await checkpoint.read("model.safetensors")).toEqual(files["model.safetensors"]);
  });

  it("rejects a file whose SHA-256 does not match the Hub", async () => {
    const hub = fakeHub({
      repo: REPO,
      sha: SHA,
      files: repoFiles(),
      lfsSha256: { "model.safetensors": "f".repeat(64) },
    });
    const store = new MemoryStore();
    const error = await prepareHubCheckpoint(REPO, "main", {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
    }).catch((e: unknown) => e);
    expect(WebslmError.is(error, "INTEGRITY")).toBe(true);
    expect(await store.size(filePath(REPO, SHA, "model.safetensors"))).toBeUndefined();
  });

  it("downloads only the shards named by the index", async () => {
    const shard = safetensorsFile({ a: { dtype: "F32", shape: [2] } });
    const files: Record<string, Uint8Array> = {
      "config.json": text("{}"),
      "model.safetensors.index.json": text(
        JSON.stringify({ weight_map: { a: "model-00001-of-00002.safetensors", b: "model-00002-of-00002.safetensors" } }),
      ),
      "model-00001-of-00002.safetensors": shard,
      "model-00002-of-00002.safetensors": shard,
      "consolidated.safetensors": shard,
    };
    const hub = fakeHub({ repo: REPO, sha: SHA, files });
    const checkpoint = await prepareHubCheckpoint(REPO, "main", { store: new MemoryStore(), fetch: hub.fetch });
    expect([...checkpoint.files].sort()).toEqual(
      [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
      ].sort(),
    );
    expect(hub.requests.some((r) => r.url.includes("consolidated"))).toBe(false);
  });

  it("maps Hub failures to typed errors", async () => {
    const gated = fakeHub({ repo: REPO, sha: SHA, files: repoFiles(), gated: true });
    await expect(
      prepareHubCheckpoint(REPO, "main", { store: new MemoryStore(), fetch: gated.fetch }),
    ).rejects.toMatchObject({ code: "UNAUTHORIZED" });

    const missing = fakeHub({ repo: "org/other", sha: SHA, files: {} });
    await expect(
      prepareHubCheckpoint(REPO, "main", { store: new MemoryStore(), fetch: missing.fetch }),
    ).rejects.toMatchObject({ code: "NOT_FOUND" });

    const noWeights = fakeHub({ repo: REPO, sha: SHA, files: { "config.json": text("{}") } });
    await expect(
      prepareHubCheckpoint(REPO, "main", { store: new MemoryStore(), fetch: noWeights.fetch }),
    ).rejects.toMatchObject({ code: "UNSUPPORTED_MODEL" });

    const controller = new AbortController();
    controller.abort();
    const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
    await expect(
      prepareHubCheckpoint(REPO, "main", {
        store: new MemoryStore(),
        fetch: hub.fetch,
        signal: controller.signal,
      }),
    ).rejects.toMatchObject({ code: "ABORTED" });
  });

  it("sends the token to the Hub only", async () => {
    const seen: { url: string; auth: string | null }[] = [];
    const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
    const spy = (async (input: RequestInfo | URL, init?: RequestInit) => {
      seen.push({ url: String(input), auth: new Headers(init?.headers).get("authorization") });
      return hub.fetch(input, init);
    }) as typeof fetch;
    await prepareHubCheckpoint(REPO, "main", { store: new MemoryStore(), fetch: spy, token: "hf_x" });
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.every((s) => s.auth === "Bearer hf_x")).toBe(true);

  });

  it("downloads one GGUF file of a repository", async () => {
    const files = {
      "README.md": text("# gguf"),
      "m-Q4_K_M.gguf": text("GGUF q4"),
      "m-Q8_0.gguf": text("GGUF q8"),
    };
    const hub = fakeHub({ repo: REPO, sha: SHA, files });
    const store = new MemoryStore();
    // No safetensors: the preferred GGUF file, and no config.json needed.
    const picked = await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch, createHasher: nodeHasher });
    expect([...picked.files]).toEqual(["m-Q8_0.gguf"]);
    expect(hub.requests.some((r) => r.url.includes("Q4_K_M"))).toBe(false);
    // A named file is downloaded even when another is cached.
    const named = await prepareHubCheckpoint(REPO, SHA, {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
      file: "m-Q4_K_M.gguf",
    });
    expect([...named.files]).toEqual(["m-Q4_K_M.gguf"]);
    expect(await named.read("m-Q4_K_M.gguf")).toEqual(files["m-Q4_K_M.gguf"]);
    await expect(
      prepareHubCheckpoint(REPO, SHA, { store, fetch: hub.fetch, file: "missing.gguf" }),
    ).rejects.toMatchObject({ code: "UNSUPPORTED_MODEL" });
  });
});

describe("the GGUF file of a repository when none is named", () => {
  const files = { "m-Q4_K_M.gguf": text("GGUF q4"), "m-Q8_0.gguf": text("GGUF q8") };
  const failingFetch = (async () => {
    throw new TypeError("offline");
  }) as typeof fetch;
  const dirs: string[] = [];
  afterAll(() => {
    for (const dir of dirs) rmSync(dir, { recursive: true, force: true });
  });
  const stores = {
    memory: async () => new MemoryStore(),
    fs: async () => {
      dirs.push(mkdtempSync(join(tmpdir(), "webslm-default-")));
      return NodeFsStore.open(dirs.at(-1));
    },
  };

  for (const [kind, open] of Object.entries(stores)) {
    it(`does not depend on the ones downloaded before (${kind})`, async () => {
      const store = await open();
      const hub = fakeHub({ repo: REPO, sha: SHA, files });
      const load = (file?: string, fetch: typeof globalThis.fetch = hub.fetch) =>
        prepareHubCheckpoint(REPO, undefined, { store, fetch, ...(file === undefined ? {} : { file }) });
      expect([...(await load("m-Q4_K_M.gguf")).files]).toEqual(["m-Q4_K_M.gguf"]);
      // Offline: the cached file, and what is known of the other one.
      const offline = await load(undefined, failingFetch);
      expect([...offline.files]).toEqual(["m-Q4_K_M.gguf"]);
      expect(offline.fromCache).toBe(true);
      expect(offline.fileNote).toMatch(/runs m-Q4_K_M\.gguf, .*not m-Q8_0\.gguf, its default .*offline/);

      const picked = await load();
      expect([...picked.files]).toEqual(["m-Q8_0.gguf"]);
      expect(picked.fileNote).toBeUndefined();
      // Both are there now, whichever was last, without a request.
      const before = hub.requests.length;
      for (const file of [undefined, "m-Q4_K_M.gguf", undefined, "m-Q8_0.gguf", undefined]) {
        for (const fetch of [hub.fetch, failingFetch]) {
          const loaded = await load(file, fetch);
          expect([...loaded.files]).toEqual([file ?? "m-Q8_0.gguf"]);
          expect(loaded.fromCache).toBe(true);
          expect(loaded.fileNote).toBeUndefined();
        }
      }
      expect(hub.requests.length).toBe(before);
    });
  }

  it("is asked once to the Hub, for the commit in the cache", async () => {
    const store = new MemoryStore();
    const hub = fakeHub({ repo: REPO, sha: SHA, files: { "m-Q4_K_M.gguf": files["m-Q4_K_M.gguf"] } });
    await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch, file: "m-Q4_K_M.gguf" });
    // A cache from before the default was recorded.
    await store.remove(`${REPO}/defaults`);
    const offline = await prepareHubCheckpoint(REPO, undefined, { store, fetch: failingFetch });
    expect(offline.fileNote).toMatch(/runs m-Q4_K_M\.gguf, .*may be another file/);
    const before = hub.requests.length;
    for (let i = 0; i < 2; i++) {
      const loaded = await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch });
      expect(loaded.fromCache).toBe(true);
      expect(loaded.fileNote).toBeUndefined();
    }
    expect(hub.requests.slice(before).map((r) => new URL(r.url).pathname)).toEqual([
      `/api/models/${REPO}/revision/${SHA}`,
    ]);
  });

  it("is not waited for when the network hangs", async () => {
    const store = new MemoryStore();
    const hub = fakeHub({ repo: REPO, sha: SHA, files });
    await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch, file: "m-Q4_K_M.gguf" });
    const hanging = ((_url: unknown, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
      })) as typeof fetch;
    vi.useFakeTimers();
    try {
      const loading = prepareHubCheckpoint(REPO, undefined, { store, fetch: hanging });
      await vi.advanceTimersByTimeAsync(10_000);
      const loaded = await loading;
      expect([...loaded.files]).toEqual(["m-Q4_K_M.gguf"]);
      expect(loaded.fileNote).toMatch(/not m-Q8_0\.gguf, its default .*did not answer/);
      const controller = new AbortController();
      const stopped = prepareHubCheckpoint(REPO, undefined, { store, fetch: hanging, signal: controller.signal });
      const refused = expect(stopped).rejects.toMatchObject({ code: "ABORTED" });
      await vi.advanceTimersByTimeAsync(1);
      controller.abort();
      await refused;
    } finally {
      vi.useRealTimers();
    }
  });

  it("is not used by a repository that also has safetensors", async () => {
    const store = new MemoryStore();
    const all = { ...repoFiles(), "m-Q4_K_M.gguf": files["m-Q4_K_M.gguf"] };
    const hub = fakeHub({ repo: REPO, sha: SHA, files: all });
    const load = (file?: string) =>
      prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch, ...(file === undefined ? {} : { file }) });
    expect((await load("m-Q4_K_M.gguf")).files).toContain("m-Q4_K_M.gguf");
    for (let i = 0; i < 2; i++) {
      const loaded = await load();
      expect(loaded.files).toContain("model.safetensors");
      expect(loaded.files).not.toContain("m-Q4_K_M.gguf");
    }
    const named = await load("m-Q4_K_M.gguf");
    expect(named.fromCache).toBe(true);
    expect(named.files).toContain("config.json");
    expect(named.files).not.toContain("model.safetensors");
  });

  it("stays usable offline while another checkpoint of the commit is not whole", async () => {
    const store = new MemoryStore();
    const hub = fakeHub({
      repo: REPO,
      sha: SHA,
      files: {
        "config.json": text("{}"),
        "tokenizer.json": text("{}"),
        "model.safetensors.index.json": text('{"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}'),
        "a.safetensors": text("the first weights"),
        "b.safetensors": text("the second weights"),
        "m-Q8_0.gguf": files["m-Q8_0.gguf"],
      },
      dropAfter: { file: "b.safetensors", bytes: 7 },
      lfs: () => false,
    });
    const options = { store, fetch: hub.fetch, retries: 1 };
    await prepareHubCheckpoint(REPO, undefined, { ...options, file: "m-Q8_0.gguf" });
    await expect(prepareHubCheckpoint(REPO, undefined, options)).rejects.toMatchObject({ code: "NETWORK" });
    const named = { store, fetch: failingFetch, file: "m-Q8_0.gguf" };
    const offline = await prepareHubCheckpoint(REPO, undefined, named);
    expect(await offline.read("m-Q8_0.gguf")).toEqual(files["m-Q8_0.gguf"]);
    // The other one goes on, and both are there afterwards.
    expect((await prepareHubCheckpoint(REPO, undefined, options)).files).toContain("b.safetensors");
    expect((await prepareHubCheckpoint(REPO, undefined, named)).fromCache).toBe(true);
  });

  it("is the one whole file when another download was interrupted", async () => {
    const store = new MemoryStore();
    const sharded = {
      "config.json": text("{}"),
      "tokenizer.json": text("{}"),
      "model.safetensors": text("weights of 27 bytes or more"),
      "m-Q8_0.gguf": files["m-Q8_0.gguf"],
    };
    const hub = fakeHub({
      repo: REPO,
      sha: SHA,
      files: sharded,
      dropAfter: { file: "model.safetensors", bytes: 7 },
      lfs: () => false,
    });
    const options = { store, fetch: hub.fetch, retries: 1 };
    await expect(prepareHubCheckpoint(REPO, undefined, options)).rejects.toMatchObject({ code: "NETWORK" });
    await prepareHubCheckpoint(REPO, undefined, { ...options, file: "m-Q8_0.gguf" });
    const manifest = await readManifest(store, REPO, SHA);
    expect(Object.keys(manifest!.files)).not.toContain("model.safetensors");
    const loaded = await prepareHubCheckpoint(REPO, undefined, options);
    expect(await loaded.read("model.safetensors")).toEqual(sharded["model.safetensors"]);
  });
});

describe("sharing the command-line tool's cache", () => {
  const dirs: string[] = [];
  afterAll(() => {
    for (const dir of dirs) rmSync(dir, { recursive: true, force: true });
  });
  const tempCache = () => {
    const dir = mkdtempSync(join(tmpdir(), "webslm-shared-"));
    dirs.push(dir);
    return dir;
  };
  const failingFetch = (async () => {
    throw new TypeError("offline");
  }) as typeof fetch;
  const checkpoint = () => {
    const files = repoFiles();
    delete files["README.md"];
    return files;
  };

  /** What `webslm pull org/tiny` leaves in `root` (crates/webslm-hub/src/cache.rs). */
  function cliPull(root: string, files: Record<string, Uint8Array>, refs: Record<string, string> = { main: SHA }) {
    for (const [name, bytes] of Object.entries(files)) {
      const path = join(root, REPO, SHA, name);
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, bytes);
    }
    for (const [revision, sha] of Object.entries(refs)) {
      const path = join(root, REPO, "refs", ...revision.split("/"));
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, sha);
    }
    const manifest = {
      repo: REPO,
      revision: "main",
      sha: SHA,
      files: Object.entries(files).map(([name, bytes]) => ({
        name,
        size: bytes.length,
        sha256: sha256(bytes),
        blob_id: "0".repeat(40),
      })),
      created_unix: 1_700_000_000,
    };
    writeFileSync(join(root, REPO, SHA, CLI_MANIFEST_FILE), JSON.stringify(manifest, null, 2));
  }

  it("loads a model pulled by the command-line tool without a request", async () => {
    const root = tempCache();
    const files = checkpoint();
    cliPull(root, files, { main: SHA, "refs/pr/1": SHA });
    const store = await NodeFsStore.open(root);

    const loaded = await prepareHubCheckpoint(REPO, undefined, { store, fetch: failingFetch });
    expect(loaded.fromCache).toBe(true);
    expect([...loaded.files].sort()).toEqual(Object.keys(files).sort());
    expect(loaded.info["model.safetensors"]?.sha256).toBe(sha256(files["model.safetensors"]!));
    expect(await loaded.read("config.json")).toEqual(files["config.json"]);
    // A branch with `/`, stored as directories by the command-line tool.
    expect((await prepareHubCheckpoint(REPO, "refs/pr/1", { store, fetch: failingFetch })).sha).toBe(SHA);
    // A sha needs no ref.
    expect((await prepareHubCheckpoint(REPO, SHA, { store, fetch: failingFetch })).fromCache).toBe(true);
  });

  it("downloads only what a pulled snapshot lacks", async () => {
    const root = tempCache();
    const files = checkpoint();
    // Pulled by sha: no `main` ref, so the revision is resolved online.
    cliPull(root, files, {});
    const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
    const store = await NodeFsStore.open(root);
    const loaded = await prepareHubCheckpoint(REPO, "main", { store, fetch: hub.fetch });
    expect(loaded.fromCache).toBe(true);
    expect(hub.requests.filter((r) => r.url.includes("/resolve/"))).toEqual([]);
  });

  it("ignores a pulled snapshot whose files do not match its manifest", async () => {
    const root = tempCache();
    const files = checkpoint();
    cliPull(root, files);
    rmSync(join(root, REPO, SHA, "tokenizer.json"));
    const store = await NodeFsStore.open(root);
    await expect(prepareHubCheckpoint(REPO, undefined, { store, fetch: failingFetch })).rejects.toThrow();
    // Online, the files already there of the right size are kept.
    const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
    const loaded = await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch });
    expect(await loaded.read("tokenizer.json")).toEqual(files["tokenizer.json"]);
    expect(hub.requests.filter((r) => r.url.includes("/resolve/")).map((r) => r.url.split("/").pop())).toEqual([
      "tokenizer.json",
    ]);
  });

  it("writes the command-line tool's manifest after a download", async () => {
    const root = tempCache();
    const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
    const store = await NodeFsStore.open(root);
    await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch, createHasher: nodeHasher });

    const cli = JSON.parse(readFileSync(join(root, REPO, SHA, CLI_MANIFEST_FILE), "utf8")) as {
      repo: string;
      revision: string;
      sha: string;
      files: { name: string; size: number; sha256: string | null; blob_id: null }[];
      created_unix: number;
    };
    const files = checkpoint();
    expect(cli).toMatchObject({ repo: REPO, revision: "main", sha: SHA });
    expect(Number.isInteger(cli.created_unix)).toBe(true);
    expect(cli.files.map((f) => f.name).sort()).toEqual(Object.keys(files).sort());
    for (const file of cli.files) {
      expect(file.size).toBe(files[file.name]!.length);
      expect(file.sha256).toBe(sha256(files[file.name]!));
      expect(file.blob_id).toBeNull();
    }
    expect(readFileSync(join(root, REPO, "refs", "main"), "utf8").trim()).toBe(SHA);
  });

  it("shares GGUF files both ways", async () => {
    const root = tempCache();
    const gguf = { "m-Q8_0.gguf": text("GGUF q8"), "m-Q4_K_M.gguf": text("GGUF q4") };
    // `webslm pull org/tiny` of a GGUF repository: its Q8_0 file only.
    cliPull(root, { "m-Q8_0.gguf": gguf["m-Q8_0.gguf"] });
    const store = await NodeFsStore.open(root);
    for (const file of [undefined, "m-Q8_0.gguf"]) {
      const loaded = await prepareHubCheckpoint(REPO, undefined, {
        store,
        fetch: failingFetch,
        ...(file === undefined ? {} : { file }),
      });
      expect(loaded.fromCache).toBe(true);
      expect([...loaded.files]).toEqual(["m-Q8_0.gguf"]);
    }
    // Another file of the commit is downloaded, and the command-line tool's
    // manifest gains it, keeping its own entries.
    const hub = fakeHub({ repo: REPO, sha: SHA, files: gguf });
    const q4 = await prepareHubCheckpoint(REPO, undefined, {
      store,
      fetch: hub.fetch,
      createHasher: nodeHasher,
      file: "m-Q4_K_M.gguf",
    });
    expect([...q4.files]).toEqual(["m-Q4_K_M.gguf"]);
    const cli = JSON.parse(readFileSync(join(root, REPO, SHA, CLI_MANIFEST_FILE), "utf8")) as {
      files: { name: string; blob_id: string | null }[];
    };
    expect(cli.files.map((f) => [f.name, f.blob_id])).toEqual([
      ["m-Q8_0.gguf", "0".repeat(40)],
      ["m-Q4_K_M.gguf", null],
    ]);
  });

  it("leaves browser stores alone", async () => {
    const store = new MemoryStore();
    const hub = fakeHub({ repo: REPO, sha: SHA, files: repoFiles() });
    await prepareHubCheckpoint(REPO, undefined, { store, fetch: hub.fetch });
    expect(await store.size(`${REPO}/${SHA}/${CLI_MANIFEST_FILE}`)).toBeUndefined();
  });
});
