/**
 * Layout of cached checkpoints inside a {@link CacheStore}:
 *
 * ```text
 * {repo}/refs/{revision}        commit sha a revision resolved to
 * {repo}/{sha}/.webslm.json     manifest: files, sizes, hashes, completeness
 * {repo}/{sha}/{file}           checkpoint files
 * ```
 */

import { joinPath, readText, writeText, type CacheStore } from "./store.js";

/** Manifest of one cached revision. */
export interface CacheManifest {
  readonly version: 1;
  readonly repo: string;
  /** Commit sha the files belong to. */
  readonly sha: string;
  /** Files the model needs, with their expected size and known hashes. */
  readonly files: Readonly<Record<string, CachedFileInfo>>;
  /** Whether every file is fully downloaded. */
  readonly complete: boolean;
  /** ISO date of the last change. */
  readonly updatedAt: string;
}

export interface CachedFileInfo {
  readonly size: number;
  /** SHA-256 of the stored bytes, computed while downloading. */
  readonly sha256?: string;
  /** Whether the file is fully downloaded (and verified when the hub gave a hash). */
  readonly complete: boolean;
}

/** A cached revision of a repository. */
export interface CachedRevision {
  readonly sha: string;
  /** Branches or tags that resolved to this sha. */
  readonly refs: readonly string[];
  readonly files: readonly { readonly name: string; readonly sizeBytes: number }[];
  readonly sizeBytes: number;
  readonly complete: boolean;
}

/** A cached repository. */
export interface CachedModel {
  readonly repo: string;
  readonly revisions: readonly CachedRevision[];
  readonly sizeBytes: number;
  /** Where it is stored: `"opfs"`, `"cache-api"`, `"fs"` or `"memory"`. */
  readonly storage: string;
}

export const MANIFEST_FILE = ".webslm.json";

/** Checks a repository id and returns it normalized. */
export function checkRepoId(repo: string): string {
  const trimmed = repo.trim().replace(/^\/+|\/+$/g, "");
  if (!/^[\w.-]+(\/[\w.-]+)?$/.test(trimmed) || trimmed.split("/").some((s) => /^\.+$/.test(s))) {
    throw new Error(`invalid repository id "${repo}" (expected "owner/name")`);
  }
  return trimmed;
}

export function refPath(repo: string, revision: string): string {
  return joinPath(repo, "refs", encodeURIComponent(revision));
}

export function revisionDir(repo: string, sha: string): string {
  return joinPath(repo, sha);
}

export function filePath(repo: string, sha: string, file: string): string {
  return joinPath(repo, sha, file);
}

/** Directory names of the weight formats, as the command-line tool names them. */
const FORMAT_DIRS: Readonly<Record<string, string>> = { q8: "q8_0", q4: "q4_0_16" };

/**
 * The converted weights of a snapshot in load format `quant`:
 * `{repo}/{sha}/quantized/{format}/weights.webslmq`, the command-line tool's
 * layout (and file format).
 */
export function weightCachePath(repo: string, sha: string, quant: string): string {
  const format = FORMAT_DIRS[quant] ?? quant;
  return joinPath(repo, sha, "quantized", encodeURIComponent(format), "weights.webslmq");
}

export function manifestPath(repo: string, sha: string): string {
  return joinPath(repo, sha, MANIFEST_FILE);
}

export async function readRef(
  store: CacheStore,
  repo: string,
  revision: string,
): Promise<string | undefined> {
  const sha = (await readText(store, refPath(repo, revision)))?.trim();
  return sha === undefined || sha === "" ? undefined : sha;
}

export async function writeRef(
  store: CacheStore,
  repo: string,
  revision: string,
  sha: string,
): Promise<void> {
  await writeText(store, refPath(repo, revision), sha);
}

export async function readManifest(
  store: CacheStore,
  repo: string,
  sha: string,
): Promise<CacheManifest | undefined> {
  const text = await readText(store, manifestPath(repo, sha));
  if (text === undefined) return undefined;
  try {
    const manifest = JSON.parse(text) as CacheManifest;
    return manifest.version === 1 && manifest.sha === sha ? manifest : undefined;
  } catch {
    return undefined;
  }
}

export async function writeManifest(store: CacheStore, manifest: CacheManifest): Promise<void> {
  await writeText(
    store,
    manifestPath(manifest.repo, manifest.sha),
    JSON.stringify(manifest, null, 2),
  );
}

/** Every cached repository of `store`. */
export async function listCachedModelsIn(store: CacheStore): Promise<CachedModel[]> {
  const entries = await store.list("");
  const manifests = entries.filter((e) => e.path.endsWith(`/${MANIFEST_FILE}`));
  const byRepo = new Map<string, CachedRevision[]>();
  for (const entry of manifests) {
    const parts = entry.path.split("/");
    const sha = parts[parts.length - 2];
    const repo = parts.slice(0, -2).join("/");
    if (sha === undefined || repo === "") continue;
    const manifest = await readManifest(store, repo, sha);
    const dir = `${revisionDir(repo, sha)}/`;
    const files = entries
      .filter((e) => e.path.startsWith(dir) && !e.path.endsWith(`/${MANIFEST_FILE}`))
      .map((e) => ({ name: e.path.slice(dir.length), sizeBytes: e.size }));
    const refs: string[] = [];
    const refDir = `${repo}/refs/`;
    for (const ref of entries.filter((e) => e.path.startsWith(refDir))) {
      const name = decodeURIComponent(ref.path.slice(refDir.length));
      if ((await readRef(store, repo, name)) === sha) refs.push(name);
    }
    const revisions = byRepo.get(repo) ?? [];
    revisions.push({
      sha,
      refs,
      files,
      sizeBytes: files.reduce((n, f) => n + f.sizeBytes, 0),
      complete: manifest?.complete === true,
    });
    byRepo.set(repo, revisions);
  }
  return [...byRepo]
    .map(([repo, revisions]) => ({
      repo,
      revisions,
      sizeBytes: revisions.reduce((n, r) => n + r.sizeBytes, 0),
      storage: store.kind,
    }))
    .sort((a, b) => a.repo.localeCompare(b.repo));
}

/** Removes a cached repository (every revision) from `store`. */
export async function deleteCachedModelIn(store: CacheStore, repo: string): Promise<void> {
  await store.remove(checkRepoId(repo));
  // Drop the owner directory when it became empty.
  const owner = repo.includes("/") ? repo.split("/")[0] : undefined;
  if (owner !== undefined && (await store.list(owner)).length === 0) await store.remove(owner);
}

/** Bytes used by `store`. */
export async function cacheBytesIn(store: CacheStore): Promise<number> {
  return (await store.list("")).reduce((n, e) => n + e.size, 0);
}
