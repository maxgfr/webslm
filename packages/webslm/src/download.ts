/**
 * Downloads a Hub checkpoint into the cache, then serves reads from it.
 *
 * The first load resolves the revision to a commit sha, downloads every
 * needed file fully (resuming partial files with `Range`), hashes it and
 * checks the Hub's SHA-256 for LFS files. Later loads of the same revision
 * read from the cache without any network request: a revision given as a
 * commit sha, or a branch already resolved once (the cached ref is reused;
 * delete the cached model to pick up new commits). One exception: a snapshot
 * that holds a GGUF file someone named does not say which one the repository
 * runs by default, so a load without a name asks the Hub, once per commit.
 *
 * In a directory store (Node) a snapshot the command-line tool pulled is used
 * as is, and a completed download also writes the command-line tool's
 * manifest, so `webslm pull` and the package share the files.
 */

import {
  checkRepoId,
  filePath,
  manifestFor,
  readCliManifest,
  readDefault,
  readManifest,
  readRef,
  recordDefault,
  writeCliManifest,
  writeManifest,
  writeRef,
  type CacheManifest,
  type CachedFileInfo,
} from "./cache/models.js";
import type { CacheStore, CacheWriter } from "./cache/store.js";
import { WebslmError, abortError, isAborted, toWebslmError } from "./errors.js";
import {
  SAFETENSORS_INDEX,
  fetchRevision,
  fileUrl,
  hubFetch,
  isAdapterListing,
  isGgufFile,
  isImagePipelineListing,
  isDecisionListing,
  pickGgufFile,
  selectCheckpointFiles,
  type HubOptions,
} from "./hub.js";
import type { LoadProgress } from "./types.js";

/** Incremental hash (the engine's SHA-256, or `node:crypto` in tests). */
export interface Hasher {
  update(bytes: Uint8Array): void;
  /** Lowercase hex digest of everything fed so far; resets the hasher. */
  finish(): string;
}

export interface HubDownloadOptions extends HubOptions {
  readonly store: CacheStore;
  readonly onProgress?: (progress: LoadProgress) => void;
  readonly createHasher?: () => Hasher;
  /** Attempts per file when the connection drops (default 4). */
  readonly retries?: number;
  /** Minimum delay between two progress events of the same file, in ms (default 50). */
  readonly progressIntervalMs?: number;
  /**
   * A GGUF file of the repository to download as the weights (a repository
   * without safetensors weights gets its preferred one anyway).
   */
  readonly file?: string;
}

/** A checkpoint ready to be read from the cache. */
export interface CachedCheckpoint {
  readonly repo: string;
  readonly sha: string;
  /** Files of the checkpoint, as the engine names them. */
  readonly files: readonly string[];
  readonly info: Readonly<Record<string, CachedFileInfo>>;
  /** Whether nothing had to be downloaded. */
  readonly fromCache: boolean;
  /**
   * Set when the repository runs another GGUF file than the cached one that
   * is used, or may: which one, and why (no network).
   */
  readonly fileNote?: string;
  /** Reads a file or a range of it; `null` for files the checkpoint does not have. */
  read(file: string, start?: number, end?: number): Promise<Uint8Array | null>;
}

const SHA_PATTERN = /^[0-9a-f]{40}$/;

/** Makes `repo@revision` available in `options.store` and returns a reader over it. */
export async function prepareHubCheckpoint(
  repoId: string,
  revision: string | undefined,
  options: HubDownloadOptions,
): Promise<CachedCheckpoint> {
  const repo = checkRepoId(repoId);
  const rev = revision ?? "main";
  const { store } = options;
  const emit = options.onProgress ?? (() => {});

  const resolving = () =>
    emit({ phase: "resolve", loadedBytes: 0, totalBytes: 0, overallLoadedBytes: 0, overallTotalBytes: 0 });

  // Offline path: a known sha whose files are all complete.
  const knownSha = SHA_PATTERN.test(rev) ? rev : await readRef(store, repo, rev);
  let known: Awaited<ReturnType<typeof fetchRevision>> | undefined;
  if (knownSha !== undefined) {
    const manifests = await cachedManifests(store, repo, knownSha, options.file);
    const use = async (manifest: CacheManifest, note?: string) => {
      await shareWithCli(store, manifest, rev);
      emitCachedProgress(manifest, emit);
      return reader(store, manifest, true, note);
    };
    // The snapshot that holds what a fresh cache would download.
    const certain = async () => {
      const recorded = await readDefault(store, repo, knownSha);
      return manifests.find((m) => options.file !== undefined || runsDefault(m, recorded));
    };
    const manifest = await certain();
    if (manifest !== undefined) return use(manifest);
    const other = manifests[0];
    if (other !== undefined) {
      resolving();
      try {
        // Of the same commit: a newer one is not looked for.
        known = await fetchRevisionSoon(repo, knownSha, options);
      } catch (error) {
        if (isAborted(options.signal)) throw abortError(options.signal);
        return use(other, otherFileNote(other, await readDefault(store, repo, knownSha), error));
      }
      await recordListing(store, repo, knownSha, known.files);
      const confirmed = await certain();
      if (confirmed !== undefined) return use(confirmed);
    }
  }

  if (known === undefined) resolving();
  const revisionInfo = known ?? (await fetchRevision(repo, rev, options));
  const { sha } = revisionInfo;
  await recordListing(store, repo, sha, revisionInfo.files);
  const hubFiles = new Map(revisionInfo.files.map((f) => [f.name, f]));
  const names = revisionInfo.files.map((f) => f.name);

  return withLock(`webslm:${repo}@${sha}`, options.signal, async () => {
    const previous = await readManifest(store, repo, sha);
    // Files the command-line tool pulled count as downloaded.
    const pulled = await readCliManifest(store, repo, sha);
    const done: Record<string, CachedFileInfo> = { ...previous?.files, ...pulled?.files };
    let downloaded = false;

    const download = async (file: string, progress: (loaded: number) => void) => {
      const hubFile = hubFiles.get(file);
      const known = done[file];
      const path = filePath(repo, sha, file);
      if (known?.complete === true && (await store.size(path)) === known.size) {
        progress(known.size);
        return;
      }
      downloaded = true;
      const expected: { size?: number; sha256?: string } = {};
      if (hubFile?.size !== undefined) expected.size = hubFile.size;
      if (hubFile?.lfsSha256 !== undefined) expected.sha256 = hubFile.lfsSha256;
      const result = await downloadFile(fileUrl(repo, sha, file, options.hubUrl), path, expected, options, progress);
      const entry: { size: number; complete: boolean; sha256?: string } = {
        size: result.size,
        complete: true,
      };
      if (result.sha256 !== undefined) entry.sha256 = result.sha256;
      done[file] = entry;
      // The files of a checkpoint that is already whole stay usable until this one is too: the
      // marks of an unfinished download would hide them.
      if (previous?.complete !== true) await writeManifest(store, manifestOf(repo, sha, done, false));
    };

    // The index decides which shards are needed: fetch it first.
    let index: { weight_map?: Record<string, string> } | undefined;
    if (names.includes(SAFETENSORS_INDEX)) {
      await download(SAFETENSORS_INDEX, () => {});
      const bytes = await store.read(filePath(repo, sha, SAFETENSORS_INDEX));
      try {
        index = JSON.parse(new TextDecoder().decode(bytes)) as typeof index;
      } catch (error) {
        throw new WebslmError("INVALID_CHECKPOINT", `invalid ${SAFETENSORS_INDEX}`, { cause: error });
      }
    }
    const selected = selectCheckpointFiles(names, index, options.file);
    if (selected.weights.length === 0) {
      throw new WebslmError(
        "UNSUPPORTED_MODEL",
        options.file === undefined
          ? `${repo}@${rev} has no safetensors weights or GGUF files`
          : `${repo}@${rev} has no ${options.file}`,
      );
    }
    const ggufWeights = selected.weights.some(isGgufFile);
    if (!names.includes("config.json") && !isAdapterListing(names) && !isImagePipelineListing(names) && !isDecisionListing(names) && !ggufWeights) {
      throw new WebslmError("INVALID_CHECKPOINT", `${repo}@${rev} has no config.json`);
    }
    const files = [...selected.side, ...(selected.index ? [selected.index] : []), ...selected.weights];
    const sizes = files.map((f) => hubFiles.get(f)?.size ?? 0);
    const overallTotal = sizes.reduce((a, b) => a + b, 0);
    let finished = 0;
    const interval = options.progressIntervalMs ?? 50;

    for (const [i, file] of files.entries()) {
      const total = sizes[i] ?? 0;
      let last = 0;
      const wasCached = done[file]?.complete === true;
      const report = (loaded: number, force = false) => {
        const t = Date.now();
        if (!force && t - last < interval && loaded < total) return;
        last = t;
        emit({
          phase: "download",
          file,
          loadedBytes: loaded,
          totalBytes: total,
          overallLoadedBytes: finished + loaded,
          overallTotalBytes: overallTotal,
          cached: wasCached,
        });
      };
      report(0, true);
      await download(file, (loaded) => report(loaded));
      report(total, true);
      finished += total;
    }

    // The files of this checkpoint, and those of the complete ones the
    // snapshot already held (another GGUF file).
    const manifestFiles: Record<string, CachedFileInfo> = {};
    for (const file of files) {
      const info = done[file];
      if (info !== undefined) manifestFiles[file] = info;
    }
    const manifest = manifestOf(repo, sha, manifestFiles, true);
    const held = { ...(previous?.complete === true ? previous.files : {}), ...pulled?.files };
    const kept: Record<string, CachedFileInfo> = {};
    for (const [file, info] of Object.entries(held)) {
      if (info.complete && (await store.size(filePath(repo, sha, file))) === info.size) kept[file] = info;
    }
    await writeManifest(store, { ...manifest, files: { ...kept, ...manifestFiles } });
    if (rev !== sha) await writeRef(store, repo, rev, sha);
    await shareWithCli(store, manifest, rev);
    return reader(store, manifest, !downloaded);
  });
}

/** How long a load waits for the Hub when the cache has a file to run, in ms. */
const DEFAULT_ANSWER_MS = 10_000;

/** {@link fetchRevision}, given up after {@link DEFAULT_ANSWER_MS}. */
async function fetchRevisionSoon(
  repo: string,
  sha: string,
  options: HubDownloadOptions,
): ReturnType<typeof fetchRevision> {
  const { signal } = options;
  if (isAborted(signal)) throw abortError(signal);
  const controller = new AbortController();
  const stop = () => controller.abort(signal?.reason);
  let late = false;
  const timer = setTimeout(() => {
    late = true;
    controller.abort();
  }, DEFAULT_ANSWER_MS);
  signal?.addEventListener("abort", stop, { once: true });
  try {
    return await fetchRevision(repo, sha, { ...options, signal: controller.signal });
  } catch (error) {
    if (!late) throw error;
    throw new WebslmError("NETWORK", `the Hub did not answer within ${DEFAULT_ANSWER_MS / 1000} s`, { cause: error });
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", stop);
  }
}

/**
 * The files of `repo@sha` a load of `file` (or without a name) can read from
 * the complete snapshots of the cache: the one of this package, and the
 * command-line tool's.
 */
async function cachedManifests(
  store: CacheStore,
  repo: string,
  sha: string,
  file: string | undefined,
): Promise<CacheManifest[]> {
  const found: CacheManifest[] = [];
  const ours = await readManifest(store, repo, sha);
  const mine = ours?.complete === true ? manifestFor(ours, file) : undefined;
  if (mine !== undefined && (await filesPresent(store, mine))) found.push(mine);
  const pulled = await readCliManifest(store, repo, sha);
  const theirs = pulled === undefined ? undefined : manifestFor(pulled, file);
  if (theirs !== undefined) found.push(theirs);
  return found;
}

/** The GGUF file a snapshot runs, `undefined` with safetensors weights. */
function ggufOf(manifest: CacheManifest): string | undefined {
  const names = Object.keys(manifest.files);
  return names.some((n) => n.endsWith(".safetensors")) ? undefined : pickGgufFile(names);
}

/** Whether a snapshot runs what its repository does, `recorded` when it is a GGUF file. */
function runsDefault(manifest: CacheManifest, recorded: string | undefined): boolean {
  const gguf = ggufOf(manifest);
  return gguf === undefined || gguf === recorded;
}

function otherFileNote(manifest: CacheManifest, recorded: string | undefined, error: unknown): string {
  const instead =
    recorded === undefined
      ? "; its default may be another file"
      : recorded === ""
        ? ", not its default weights"
        : `, not ${recorded}, its default`;
  return (
    `${manifest.repo} runs ${ggufOf(manifest)}, the GGUF file in the cache${instead} ` +
    `(${toWebslmError(error, "NETWORK").message})`
  );
}

/** {@link recordDefault}, best effort: a cache that cannot be written asks again next time. */
async function recordListing(
  store: CacheStore,
  repo: string,
  sha: string,
  files: readonly { readonly name: string }[],
): Promise<void> {
  try {
    await recordDefault(store, repo, sha, files.map((f) => f.name));
  } catch {
    // Downloading reports it, when it matters.
  }
}

function manifestOf(
  repo: string,
  sha: string,
  files: Record<string, CachedFileInfo>,
  complete: boolean,
): CacheManifest {
  return { version: 1, repo, sha, files, complete, updatedAt: new Date().toISOString() };
}

/**
 * Writes the command-line tool's manifest of a complete snapshot in a
 * directory store (where the tool may share the cache); best effort.
 */
async function shareWithCli(store: CacheStore, manifest: CacheManifest, revision: string): Promise<void> {
  if (store.kind !== "fs") return;
  try {
    await writeCliManifest(store, manifest, revision);
  } catch {
    // A read-only cache: the command-line tool will pull the files itself.
  }
}

async function filesPresent(store: CacheStore, manifest: CacheManifest): Promise<boolean> {
  for (const [file, info] of Object.entries(manifest.files)) {
    if (!info.complete) return false;
    if ((await store.size(filePath(manifest.repo, manifest.sha, file))) !== info.size) return false;
  }
  return true;
}

function emitCachedProgress(manifest: CacheManifest, emit: (p: LoadProgress) => void): void {
  const total = Object.values(manifest.files).reduce((n, f) => n + f.size, 0);
  let done = 0;
  for (const [file, info] of Object.entries(manifest.files)) {
    done += info.size;
    emit({
      phase: "download",
      file,
      loadedBytes: info.size,
      totalBytes: info.size,
      overallLoadedBytes: done,
      overallTotalBytes: total,
      cached: true,
    });
  }
}

function reader(
  store: CacheStore,
  manifest: CacheManifest,
  fromCache: boolean,
  fileNote?: string,
): CachedCheckpoint {
  const files = Object.keys(manifest.files);
  const known = new Set(files);
  return {
    repo: manifest.repo,
    sha: manifest.sha,
    files,
    info: manifest.files,
    fromCache,
    ...(fileNote === undefined ? {} : { fileNote }),
    read: async (file, start, end) => {
      if (!known.has(file)) return null;
      try {
        return await store.read(filePath(manifest.repo, manifest.sha, file), start, end);
      } catch (error) {
        throw toWebslmError(error, "CACHE");
      }
    },
  };
}

/**
 * Runs `task` under a Web Lock when the platform has them (one download per
 * file across tabs). `signal` also stops the wait for the lock: another tab
 * may hold it for as long as its download takes.
 */
async function withLock<T>(name: string, signal: AbortSignal | undefined, task: () => Promise<T>): Promise<T> {
  const locks = (
    globalThis as {
      navigator?: {
        locks?: { request(name: string, options: { signal?: AbortSignal }, cb: () => Promise<T>): Promise<T> };
      };
    }
  ).navigator?.locks;
  if (locks === undefined) return task();
  let granted = false;
  try {
    return await locks.request(name, signal === undefined ? {} : { signal }, () => {
      granted = true;
      return task();
    });
  } catch (error) {
    if (isAborted(signal)) throw abortError(signal);
    // Documents without storage access (sandboxed frames) have no locks,
    // and share no store with another tab.
    if (!granted && (error as { name?: unknown } | null)?.name === "SecurityError") return task();
    throw error;
  }
}

/**
 * Downloads `url` into `path`, resuming from the bytes already stored. A
 * dropped connection is retried; a cache that fails is not (`"CACHE"`).
 */
export async function downloadFile(
  url: string,
  path: string,
  expected: { readonly size?: number; readonly sha256?: string },
  options: HubDownloadOptions,
  onBytes: (loaded: number) => void,
): Promise<{ size: number; sha256?: string }> {
  const { store, signal } = options;
  const retries = options.retries ?? 4;
  let have = store.resumable ? ((await store.size(path)) ?? 0) : 0;
  if (expected.size !== undefined && have > expected.size) have = 0;

  if (expected.size === 0) {
    try {
      await (await store.openWriter(path, 0)).close();
    } catch (error) {
      throw toWebslmError(error, "CACHE");
    }
    onBytes(0);
    const hasher = options.createHasher?.();
    return hasher === undefined ? { size: 0 } : { size: 0, sha256: hasher.finish() };
  }

  const hasher = options.createHasher?.();
  if (hasher !== undefined && have > 0) {
    // Resuming: hash the bytes already stored.
    const step = 8 * 1024 * 1024;
    for (let offset = 0; offset < have; offset += step) {
      hasher.update(await store.read(path, offset, Math.min(have, offset + step)));
    }
  }
  onBytes(have);

  for (let attempt = 0; ; attempt++) {
    if (expected.size !== undefined && have === expected.size) break;
    if (isAborted(signal)) throw abortError(signal);
    const headers: Record<string, string> = have > 0 ? { range: `bytes=${have}-` } : {};
    let response: Response;
    try {
      response = await hubFetch(url, options, { headers }, path.split("/").pop());
    } catch (error) {
      if (WebslmError.is(error, "NETWORK") && attempt + 1 < retries) {
        await delay(500 * 2 ** attempt, signal);
        continue;
      }
      throw error;
    }
    if (have > 0 && response.status !== 206) {
      // The server ignored Range: start over.
      have = 0;
      if (hasher !== undefined) hasher.finish();
    }
    let writer: CacheWriter;
    try {
      writer = await store.openWriter(path, have);
    } catch (error) {
      void response.body?.cancel().catch(() => {});
      throw toWebslmError(error, "CACHE");
    }
    let failure: unknown;
    // Set when the store fails, not the connection.
    let storeFailed = false;
    // Set when the bytes stored may not be the ones written.
    let unsynced = false;
    const append = async (bytes: Uint8Array) => {
      try {
        await writer.write(bytes);
      } catch (error) {
        storeFailed = true;
        throw error;
      }
      hasher?.update(bytes);
      have += bytes.length;
      onBytes(have);
    };
    try {
      const body = response.body;
      if (body === null) {
        await append(new Uint8Array(await response.arrayBuffer()));
      } else {
        const chunks = body.getReader();
        try {
          for (;;) {
            const { done, value } = await chunks.read();
            if (done) break;
            await append(value);
          }
        } catch (error) {
          void chunks.cancel().catch(() => {});
          throw error;
        }
      }
      try {
        await writer.close();
      } catch (error) {
        storeFailed = unsynced = true;
        throw error;
      }
    } catch (error) {
      failure = error;
      try {
        await writer.abort();
      } catch (aborted) {
        if (!storeFailed) failure = aborted;
        storeFailed = unsynced = true;
      }
      if (unsynced) await store.remove(path).catch(() => {});
      if (storeFailed) {
        if (isAborted(signal)) throw abortError(signal);
        throw toWebslmError(failure, "CACHE");
      }
      if (!store.resumable) {
        have = 0;
        if (hasher !== undefined) hasher.finish();
      }
    }
    if (failure === undefined) {
      if (expected.size === undefined || have === expected.size) break;
      failure = new WebslmError("NETWORK", `${url}: got ${have} of ${expected.size} bytes`);
    }
    if (isAborted(signal)) throw abortError(signal);
    if (attempt + 1 >= retries) throw toWebslmError(failure, "NETWORK");
    await delay(500 * 2 ** attempt, signal);
  }

  const sha256 = hasher?.finish();
  if (expected.sha256 !== undefined && sha256 !== undefined && sha256 !== expected.sha256) {
    await store.remove(path);
    throw new WebslmError(
      "INTEGRITY",
      `${path}: SHA-256 ${sha256} does not match the Hub's ${expected.sha256}; the partial file was removed`,
    );
  }
  return sha256 === undefined ? { size: have } : { size: have, sha256 };
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError(signal));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}
