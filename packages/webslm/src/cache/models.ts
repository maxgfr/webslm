/**
 * Layout of cached checkpoints inside a {@link CacheStore}:
 *
 * ```text
 * {repo}/refs/{revision}               commit sha a revision resolved to
 * {repo}/defaults/{sha}                GGUF file the commit runs when none is named
 * {repo}/{sha}/.webslm.json            manifest: files, sizes, hashes, completeness
 * {repo}/{sha}/.webslm-manifest.json   the command-line tool's manifest (complete snapshots)
 * {repo}/{sha}/{file}                  checkpoint files
 * {repo}/{sha}/quantized/{format}/weights.webslmq   converted weights
 * ```
 *
 * In Node this is the command-line tool's cache layout
 * (crates/webslm-hub/src/cache.rs) in the same directory, so a model pulled
 * by `webslm pull` loads without a download and the reverse: each side reads
 * the other's manifest, and a completed download in a directory store writes
 * the command-line tool's manifest too.
 */

import { isGgufFile, pickGgufFile, selectCheckpointFiles } from "../hub.js";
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

/** The command-line tool's manifest of a complete snapshot (`MANIFEST_FILE` in crates/webslm-hub/src/cache.rs). */
export const CLI_MANIFEST_FILE = ".webslm-manifest.json";

/** The command-line tool's manifest (`Manifest` in crates/webslm-hub/src/cache.rs). */
interface CliManifest {
  readonly repo: string;
  /** The revision that was asked for. */
  readonly revision: string;
  readonly sha: string;
  readonly files: readonly {
    readonly name: string;
    readonly size: number | null;
    readonly sha256: string | null;
    readonly blob_id: string | null;
  }[];
  /** Seconds since the Unix epoch. */
  readonly created_unix: number;
}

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

/** Where the command-line tool keeps a ref: one directory per `/` of the revision. */
function cliRefPath(repo: string, revision: string): string {
  return joinPath(repo, "refs", ...revision.split("/").map(encodeURIComponent));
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

export function cliManifestPath(repo: string, sha: string): string {
  return joinPath(repo, sha, CLI_MANIFEST_FILE);
}

export async function readRef(
  store: CacheStore,
  repo: string,
  revision: string,
): Promise<string | undefined> {
  let text = await readText(store, refPath(repo, revision));
  // A branch with `/` pulled by the command-line tool.
  if (text === undefined && revision.includes("/")) text = await readText(store, cliRefPath(repo, revision));
  const sha = text?.trim();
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

function defaultPath(repo: string, sha: string): string {
  return joinPath(repo, "defaults", sha);
}

/**
 * Records which GGUF file `repo@sha` runs when none is named, from the
 * repository's file `names` (nothing to record without GGUF files): a
 * snapshot holding another one does not say so.
 */
export async function recordDefault(
  store: CacheStore,
  repo: string,
  sha: string,
  names: readonly string[],
): Promise<void> {
  if (!names.some(isGgufFile)) return;
  const file = selectCheckpointFiles(names).weights.find(isGgufFile) ?? "";
  if ((await readDefault(store, repo, sha)) !== file) await writeText(store, defaultPath(repo, sha), file);
}

/** What {@link recordDefault} recorded: `""` when the commit runs other weights. */
export async function readDefault(store: CacheStore, repo: string, sha: string): Promise<string | undefined> {
  return readText(store, defaultPath(repo, sha));
}

/**
 * The files of `manifest` a load reads: those of the GGUF file `file`, else
 * of the weights the snapshot runs (a snapshot may hold several GGUF files).
 * `undefined` when it does not hold `file`.
 */
export function manifestFor(manifest: CacheManifest, file: string | undefined): CacheManifest | undefined {
  const names = Object.keys(manifest.files);
  if (file !== undefined && !names.includes(file)) return undefined;
  const safetensors = names.some((n) => n.endsWith(".safetensors"));
  const gguf = file ?? (safetensors ? undefined : pickGgufFile(names));
  const reads = (name: string) =>
    gguf === undefined
      ? !(safetensors && isGgufFile(name))
      : name === gguf || !/\.(gguf|safetensors|safetensors\.index\.json)$/i.test(name);
  return { ...manifest, files: Object.fromEntries(Object.entries(manifest.files).filter(([name]) => reads(name))) };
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

/**
 * The snapshot `repo@sha` the command-line tool pulled, as a complete
 * {@link CacheManifest}: `undefined` without its manifest or when a file of
 * it is missing or has another size.
 */
export async function readCliManifest(
  store: CacheStore,
  repo: string,
  sha: string,
): Promise<CacheManifest | undefined> {
  const text = await readText(store, cliManifestPath(repo, sha));
  if (text === undefined) return undefined;
  let parsed: CliManifest;
  try {
    parsed = JSON.parse(text) as CliManifest;
  } catch {
    return undefined;
  }
  if (parsed?.sha !== sha || !Array.isArray(parsed.files)) return undefined;
  const files: Record<string, CachedFileInfo> = {};
  for (const file of parsed.files) {
    if (typeof file?.name !== "string") return undefined;
    let size: number | undefined;
    try {
      size = await store.size(filePath(repo, sha, file.name));
    } catch {
      return undefined; // a name the store refuses
    }
    if (size === undefined || (typeof file.size === "number" && file.size !== size)) return undefined;
    files[file.name] =
      typeof file.sha256 === "string" ? { size, sha256: file.sha256, complete: true } : { size, complete: true };
  }
  const created = typeof parsed.created_unix === "number" ? parsed.created_unix * 1000 : 0;
  return { version: 1, repo, sha, files, complete: true, updatedAt: new Date(created).toISOString() };
}

/**
 * Writes the command-line tool's manifest of a complete snapshot, so that
 * `webslm` (the command-line tool) uses the files without pulling them
 * again. A manifest it already has keeps its entries and gains the files it
 * lacks (another GGUF file of the same commit).
 */
export async function writeCliManifest(
  store: CacheStore,
  manifest: CacheManifest,
  revision: string,
): Promise<void> {
  if (!manifest.complete) return;
  const path = cliManifestPath(manifest.repo, manifest.sha);
  let existing: CliManifest | undefined;
  if ((await store.size(path)) !== undefined) {
    try {
      existing = JSON.parse((await readText(store, path)) ?? "") as CliManifest;
    } catch {
      return; // not ours to repair
    }
    if (!Array.isArray(existing?.files)) return;
  }
  const known = new Set((existing?.files ?? []).map((f) => f.name));
  const added = Object.entries(manifest.files)
    .filter(([name]) => !known.has(name))
    .map(([name, info]) => ({ name, size: info.size, sha256: info.sha256 ?? null, blob_id: null }));
  if (existing !== undefined && added.length === 0) return;
  const cli: CliManifest = {
    repo: manifest.repo,
    revision: existing?.revision ?? revision,
    sha: manifest.sha,
    files: [...(existing?.files ?? []), ...added],
    created_unix: existing?.created_unix ?? Math.floor(Date.now() / 1000),
  };
  await writeText(store, path, JSON.stringify(cli, null, 2));
}

/** Every cached repository of `store`. */
export async function listCachedModelsIn(store: CacheStore): Promise<CachedModel[]> {
  const entries = await store.list("");
  const isManifest = (path: string) =>
    path.endsWith(`/${MANIFEST_FILE}`) || path.endsWith(`/${CLI_MANIFEST_FILE}`);
  // Revisions with either manifest (ours, or the command-line tool's), once each.
  const revisionDirs = new Set(
    entries.filter((e) => isManifest(e.path)).map((e) => e.path.slice(0, e.path.lastIndexOf("/"))),
  );
  const byRepo = new Map<string, CachedRevision[]>();
  for (const revision of [...revisionDirs].sort()) {
    const parts = revision.split("/");
    const sha = parts[parts.length - 1];
    const repo = parts.slice(0, -1).join("/");
    if (sha === undefined || repo === "") continue;
    const manifest = await readManifest(store, repo, sha);
    const dir = `${revisionDir(repo, sha)}/`;
    const files = entries
      .filter((e) => e.path.startsWith(dir) && !isManifest(e.path))
      .map((e) => ({ name: e.path.slice(dir.length), sizeBytes: e.size }));
    // What a manifest says of files that were cut short or removed since does not count.
    const sizes = new Map(files.map((f) => [f.name, f.sizeBytes]));
    const complete =
      manifest?.complete === true
        ? Object.entries(manifest.files).every(([name, info]) => info.complete && sizes.get(name) === info.size)
        : (await readCliManifest(store, repo, sha)) !== undefined;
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
      complete,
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

/**
 * Removes a cached repository (every revision) from `store`, and only that
 * one: the directory of a repository without an owner (`gpt2`) is also the
 * one of the repositories of the owner of that name.
 */
export async function deleteCachedModelIn(store: CacheStore, repo: string): Promise<void> {
  const id = checkRepoId(repo);
  const [owner = id, name] = id.split("/");
  if (name !== undefined) await store.remove(id);
  else {
    for (const child of ownChildren(id, await store.list(id))) await store.remove(joinPath(id, child));
  }
  // Drop the owner directory when it became empty.
  if ((await store.list(owner)).length === 0) await store.remove(owner);
}

/** The directories of the repository `id` (without an owner) in a listing of its directory. */
function ownChildren(id: string, entries: readonly { readonly path: string }[]): string[] {
  const isManifest = (file: string | undefined) => file === MANIFEST_FILE || file === CLI_MANIFEST_FILE;
  const own = new Set<string>();
  const repositories = new Set<string>();
  for (const { path } of entries) {
    const [child, file, inner] = path.slice(id.length + 1).split("/");
    if (child === undefined || file === undefined) continue;
    // `{id}/{sha}/...`, against `{id}/{name}/{sha}/...`.
    if (isManifest(file) || /^[0-9a-f]{40}$/.test(child) || child === "refs" || child === "defaults") own.add(child);
    if (isManifest(inner)) repositories.add(child);
  }
  return [...own].filter((child) => !repositories.has(child));
}

/** Bytes used by `store`. */
export async function cacheBytesIn(store: CacheStore): Promise<number> {
  return (await store.list("")).reduce((n, e) => n + e.size, 0);
}
