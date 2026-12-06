/**
 * The native engine in Node: a Node-API addon built from the same Rust
 * engine (`crates/webslm-node`). Each release attaches it to its GitHub
 * Release for every platform (`webslm-node-<version>-<platform>.node.gz`),
 * and the published package carries their SHA-256 (`native-manifest.json`).
 * On first use the addon of this platform is downloaded into the cache
 * directory, checked against the manifest and loaded; later runs load it
 * from the cache, without network. When it cannot be (no build for this
 * platform, offline, a failed download, a checksum that does not match) the
 * WebAssembly engine runs instead. No install script runs.
 *
 * The addon runs the native CPU kernels (NEON, AVX2, AVX-512 VNNI) on every
 * core and the GPU through `wgpu` (Metal on macOS, Vulkan or DX12 on Linux
 * and Windows), with the device rules of the command-line tool.
 *
 * Node-only: the engine imports this module only in Node; browser bundles
 * never download or load the addon.
 */

import { importNode } from "./runtime.js";

/** What `info()` of a native model reports (the WebAssembly fields, `device` added). */
export interface NativeModelInfo {
  readonly device: "gpu" | "cpu";
  readonly [key: string]: unknown;
}

/** Stops a native call (see `CancelToken` in `crates/webslm-node`). */
export interface NativeCancelToken {
  cancel(): void;
  readonly cancelled: boolean;
}

export type NativeDeltaCallback = (
  text: string,
  token: number,
  info: { logprob?: number; topLogprobs?: [number, number][]; forced?: boolean } | null,
) => void;
export type NativePrefillCallback = (done: number, total: number) => void;

/** A session of a native model; every call resolves on the model's thread. */
export interface NativeSession {
  chat(
    messagesJson: string,
    optionsJson: string,
    onDelta: NativeDeltaCallback | null,
    onPrefill: NativePrefillCallback | null,
    cancel: NativeCancelToken | null,
  ): Promise<unknown>;
  /** `chat` with the images and videos of the messages' parts (see `media.ts`). */
  chatWithMedia(
    messagesJson: string,
    optionsJson: string,
    mediaJson: string,
    mediaData: Uint8Array,
    onDelta: NativeDeltaCallback | null,
    onPrefill: NativePrefillCallback | null,
    cancel: NativeCancelToken | null,
  ): Promise<unknown>;
  generate(
    prompt: string,
    optionsJson: string,
    onDelta: NativeDeltaCallback | null,
    onPrefill: NativePrefillCallback | null,
    cancel: NativeCancelToken | null,
  ): Promise<unknown>;
  fork(): Promise<NativeSession>;
  scoreContinuations(prefix: Uint32Array, continuationsJson: string): Promise<Float32Array[]>;
  shiftContext(keep: number, drop: number): Promise<number>;
  score(ids: Uint32Array, optionsJson: string): Promise<unknown>;
  step(id: number, optionsJson: string): Promise<unknown>;
  truncate(length: number): Promise<number>;
  reset(): Promise<void>;
  readonly length: number;
  free(): void;
}

/** Settings of a load that only the native engine takes. */
export interface NativeLoadArgs {
  readonly adapterDir?: string;
  readonly weightCacheDir?: string;
  readonly weightCacheKey?: string;
  readonly threads?: number;
  /** Directory of the persistent prefix KV cache (unset: off). */
  readonly prefixCacheDir?: string;
  readonly prefixCacheBytes?: number;
  readonly prefixCacheMemoryBytes?: number;
}

/** A model loaded by the native engine. */
/** Settings of an image model load that only the native engine has. */
export interface NativeImageLoadArgs {
  /** Directory of a standalone autoencoder replacing the pipeline's decoder. */
  readonly decoderDir?: string;
  readonly threads?: number;
}

/** A text-to-image pipeline on the native engine. */
export interface NativeImageModel {
  info(): Record<string, unknown>;
  generate(
    prompt: string,
    optionsJson: string,
    onProgress?: ((phase: string, step: number, steps: number) => void) | null,
    cancel?: NativeCancelToken | null,
  ): Promise<{ width: number; height: number; seed: number; rgba: Uint8Array }>;
  free(): void;
}

/** A model being trained on the native engine. */
export interface NativeTrainer {
  info(): Record<string, unknown>;
  addGroup(groupJson: string): number;
  addExample(
    group: number,
    ids: Uint32Array,
    weights: Float32Array | undefined | null,
    teacher: string,
    k: number,
    teacherIds?: Uint32Array | null,
    teacherValues?: Float32Array | null,
  ): void;
  commit(): Promise<void>;
  step(): Promise<Record<string, unknown>>;
  files(format?: string | null, baseModel?: string | null): Promise<Record<string, Uint8Array>>;
  free(): void;
}

export interface NativeModel {
  info(): NativeModelInfo;
  applyAdapter(dir: string, optionsJson: string): Promise<unknown>;
  removeAdapter(): Promise<unknown>;
  createSession(): Promise<NativeSession>;
  chat: NativeSession["chat"];
  chatWithMedia: NativeSession["chatWithMedia"];
  generate: NativeSession["generate"];
  reset(): Promise<void>;
  tokenize(text: string, addSpecialTokens: boolean): Promise<Uint32Array>;
  detokenize(ids: Uint32Array, skipSpecialTokens: boolean): Promise<string>;
  renderChat(messagesJson: string, kwargsJson: string): Promise<string>;
  decide(requestJson: string, optionsJson: string): Promise<unknown>;
  /** Encoders only (`UNSUPPORTED_TASK` otherwise). */
  embed(
    textsJson: string,
    optionsJson: string,
  ): Promise<{ data: Float32Array; dimensions: number; tokens: Uint32Array }>;
  /**
   * Speech recognition models only (`UNSUPPORTED_TASK` otherwise). Resolves
   * to the transcription and `pieces`, the number of `onText` calls (they
   * can arrive after the result).
   */
  transcribe?(
    audio: Float32Array | Uint8Array,
    optionsJson: string,
    onText: ((text: string) => void) | null,
    cancel: NativeCancelToken | null,
  ): Promise<unknown>;
  free(): void;
}

/** The exports of the addon. */
export interface NativeAddon {
  version(): string;
  supportedModelTypes(): string[];
  supportedEncoderTypes(): string[];
  buildInfo(): { version: string; target: string; kernels: string; threads: number };
  readonly NativeModel: {
    load(dir: string, optionsJson: string, args?: NativeLoadArgs | null): Promise<NativeModel>;
  };
  /** Absent from addons older than text-to-image support. */
  readonly NativeImageModel?: {
    load(dir: string, optionsJson: string, args?: NativeImageLoadArgs | null): Promise<NativeImageModel>;
  };
  /** Absent from addons older than training support. */
  readonly NativeTrainer?: {
    load(dir: string, optionsJson: string, threads?: number | null): Promise<NativeTrainer>;
  };
  readonly CancelToken: new () => NativeCancelToken;
}

/** Where the addon came from, or why it could not load. */
export type NativeAvailability =
  | { readonly addon: NativeAddon; readonly source: string }
  | { readonly addon?: undefined; readonly reason: string };

/** What {@link nativePlatform} reads; `process` by default. */
export interface PlatformInfo {
  readonly platform: string;
  readonly arch: string;
  /** Linux only: whether the C library is musl (Alpine) rather than glibc. */
  readonly musl?: boolean;
}

/** The platforms the native engine is released for. */
export const NATIVE_PLATFORMS = [
  "darwin-arm64",
  "darwin-x64",
  "linux-x64-gnu",
  "linux-arm64-gnu",
  "linux-x64-musl",
  "linux-arm64-musl",
  "win32-x64-msvc",
] as const;

export type NativePlatform = (typeof NATIVE_PLATFORMS)[number];

/** Where the release assets are downloaded from (`WEBSLM_NATIVE_URL` replaces it: a mirror, or tests). */
export const NATIVE_RELEASES = "https://github.com/maxgfr/webslm/releases/download";

/** Most milliseconds the download of the addon may take before WebAssembly runs instead. */
export const NATIVE_DOWNLOAD_TIMEOUT_MS = 30_000;

/** The native platform of `info`, when the engine is released for it. */
export function nativePlatform(info: PlatformInfo): NativePlatform | undefined {
  let platform: string;
  switch (info.platform) {
    case "darwin":
      platform = `darwin-${info.arch}`;
      break;
    case "linux":
      platform = `linux-${info.arch}-${info.musl === true ? "musl" : "gnu"}`;
      break;
    case "win32":
      platform = `win32-${info.arch}-msvc`;
      break;
    default:
      return undefined;
  }
  return (NATIVE_PLATFORMS as readonly string[]).includes(platform) ? (platform as NativePlatform) : undefined;
}

/**
 * `native-manifest.json`, written into the package when it is published
 * (`scripts/release/native-manifest.mjs`): for each platform, the asset on
 * the GitHub Release of the version and the SHA-256 of its bytes and of the
 * addon inside.
 */
export interface NativeManifest {
  readonly version: string;
  readonly assets: Readonly<
    Record<string, { readonly file: string; readonly size: number; readonly sha256: string; readonly nodeSha256: string }>
  >;
}

/** Why the native engine cannot run; `auto` falls back to WebAssembly with this reason. */
export class NativeUnavailable extends Error {
  override readonly name = "NativeUnavailable";
}

/** What {@link fetchNativeAddon} needs; tests pass a fake manifest and server. */
export interface NativeFetchOptions {
  readonly platform: NativePlatform;
  /** The version of this package: the release the asset comes from. */
  readonly version: string;
  /** `undefined` when the package has none (built from source). */
  readonly manifest: NativeManifest | undefined;
  /** The webslm cache directory; the addon goes to `<cacheDir>/native/<version>/`. */
  readonly cacheDir: string;
  /** Default {@link NATIVE_RELEASES}. */
  readonly baseUrl?: string;
  /** Network access forbidden (`WEBSLM_OFFLINE`): only a cached addon is used. */
  readonly offline?: boolean;
  /** Default {@link NATIVE_DOWNLOAD_TIMEOUT_MS}. */
  readonly timeoutMs?: number;
  readonly fetch?: typeof fetch;
}

interface Fs {
  readFile(path: string): Promise<Uint8Array>;
  writeFile(path: string, data: Uint8Array): Promise<void>;
  rename(from: string, to: string): Promise<void>;
  mkdir(path: string, options: { recursive: true }): Promise<unknown>;
  rm(path: string, options: { force: true }): Promise<void>;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const crypto = await importNode<{ createHash(algorithm: "sha256"): { update(b: Uint8Array): { digest(e: "hex"): string } } }>(
    "crypto",
  );
  return crypto.createHash("sha256").update(bytes).digest("hex");
}

/**
 * The path of a verified copy of the addon for `options.platform`: the one
 * in the cache when its SHA-256 matches the manifest, else the release asset,
 * downloaded, checked (compressed and uncompressed), and stored in the cache.
 * Throws {@link NativeUnavailable} with the reason otherwise.
 */
export async function fetchNativeAddon(options: NativeFetchOptions): Promise<string> {
  const { manifest, version, platform } = options;
  if (manifest === undefined) {
    throw new NativeUnavailable("this build of webslm has no native-manifest.json (built from source: set WEBSLM_NATIVE_PATH)");
  }
  if (manifest.version !== version) {
    throw new NativeUnavailable(`native-manifest.json describes ${manifest.version}, webslm is ${version}`);
  }
  const entry = manifest.assets[platform];
  if (entry === undefined) throw new NativeUnavailable(`no native build of ${version} for ${platform}`);
  const fs = await importNode<Fs>("fs/promises");
  const path = await importNode<{ join(...parts: string[]): string }>("path");
  const dir = path.join(options.cacheDir, "native", version);
  const file = path.join(dir, entry.file.replace(/\.gz$/, ""));
  const cached = await fs.readFile(file).catch(() => undefined);
  if (cached !== undefined && (await sha256Hex(cached)) === entry.nodeSha256) return file;
  if (options.offline === true) {
    throw new NativeUnavailable(`offline mode is on and the native engine ${version} is not in the cache`);
  }
  const url = `${options.baseUrl ?? NATIVE_RELEASES}/v${version}/${entry.file}`;
  let gzipped: Uint8Array;
  try {
    const response = await (options.fetch ?? fetch)(url, {
      signal: AbortSignal.timeout(options.timeoutMs ?? NATIVE_DOWNLOAD_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    gzipped = new Uint8Array(await response.arrayBuffer());
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new NativeUnavailable(`cannot download the native engine from ${url} (${message})`);
  }
  if ((await sha256Hex(gzipped)) !== entry.sha256) {
    throw new NativeUnavailable(`the native engine downloaded from ${url} does not match its SHA-256`);
  }
  const zlib = await importNode<{ gunzipSync(bytes: Uint8Array): Uint8Array }>("zlib");
  let addon: Uint8Array;
  try {
    addon = zlib.gunzipSync(gzipped);
  } catch {
    throw new NativeUnavailable(`the native engine downloaded from ${url} is not a gzip file`);
  }
  if ((await sha256Hex(addon)) !== entry.nodeSha256) {
    throw new NativeUnavailable(`the native engine downloaded from ${url} does not match its SHA-256`);
  }
  // Written under a temporary name and renamed: concurrent processes never
  // load a partial file.
  await fs.mkdir(dir, { recursive: true });
  const partial = `${file}.${Date.now()}-${Math.random().toString(36).slice(2)}.partial`;
  try {
    await fs.writeFile(partial, addon);
    await fs.rename(partial, file);
  } catch (error) {
    await fs.rm(partial, { force: true }).catch(() => {});
    const message = error instanceof Error ? error.message : String(error);
    throw new NativeUnavailable(`cannot store the native engine in ${dir} (${message})`);
  }
  return file;
}

interface NodeProcess {
  readonly platform: string;
  readonly arch: string;
  readonly env: Record<string, string | undefined>;
  readonly versions: Record<string, string | undefined>;
  readonly report?: { getReport(): unknown };
}

function nodeProcess(): NodeProcess | undefined {
  return (globalThis as { process?: NodeProcess }).process;
}

/** Whether Linux runs on musl: glibc reports its version in the process report. */
async function isMusl(process: NodeProcess): Promise<boolean> {
  try {
    const report = process.report?.getReport() as { header?: { glibcVersionRuntime?: string } } | undefined;
    if (report?.header !== undefined) return report.header.glibcVersionRuntime === undefined;
  } catch {
    // Reports can be turned off.
  }
  try {
    const fs = await importNode<{ readFile(path: string, encoding: "utf8"): Promise<string> }>("fs/promises");
    return (await fs.readFile("/usr/bin/ldd", "utf8")).includes("musl");
  } catch {
    return false;
  }
}

/** Whether `auto` may pick the native engine in this runtime. */
export function nativeAutoAllowed(process: { versions: Record<string, string | undefined> }): boolean {
  // Deno runs Node-API addons only with `--allow-ffi`, and would prompt for
  // it: there `backend: "native"` asks for it explicitly.
  return process.versions["deno"] === undefined;
}

/** A CommonJS loader from `module.createRequire` (not named `require`: bundlers would treat it as theirs). */
type Loader = (id: string) => unknown;

let availability: Promise<NativeAvailability> | undefined;

/**
 * Loads the addon once per thread: `WEBSLM_NATIVE_PATH` (a `.node` file, for
 * local builds) when set, else the release asset of this platform and
 * version, from `<cacheDir>/native/<version>/` or downloaded there first and
 * checked against `native-manifest.json` (see {@link fetchNativeAddon}).
 * Resolves with the reason when it cannot be used.
 */
export function loadNativeAddon(cacheDir?: string): Promise<NativeAvailability> {
  availability ??= (async (): Promise<NativeAvailability> => {
    const process = nodeProcess();
    if (process === undefined) return { reason: "the native engine runs in Node only" };
    const { createRequire } = await importNode<{ createRequire(url: string): Loader }>("module");
    const base = import.meta.url;
    const loadModule = createRequire(base);
    const version = packageVersion(loadModule);
    const explicit = process.env["WEBSLM_NATIVE_PATH"]?.trim();
    let source: string;
    if (explicit !== undefined && explicit !== "") {
      source = explicit;
    } else {
      const platform = nativePlatform({
        platform: process.platform,
        arch: process.arch,
        ...(process.platform === "linux" ? { musl: await isMusl(process) } : {}),
      });
      if (platform === undefined) return { reason: `no native build for ${process.platform}-${process.arch}` };
      if (version === undefined) return { reason: "the version of webslm is unknown" };
      const { defaultCacheDir } = await import("./cache/node-fs.js");
      const { offlineMode } = await import("./hub.js");
      const baseUrl = process.env["WEBSLM_NATIVE_URL"]?.trim();
      try {
        source = await fetchNativeAddon({
          platform,
          version,
          manifest: readManifest(loadModule),
          cacheDir: cacheDir ?? (await defaultCacheDir()),
          offline: offlineMode(),
          ...(baseUrl === undefined || baseUrl === "" ? {} : { baseUrl }),
        });
      } catch (error) {
        return { reason: error instanceof Error ? error.message : String(error) };
      }
    }
    let addon: NativeAddon;
    try {
      addon = loadModule(source) as NativeAddon;
    } catch (error) {
      const message = error instanceof Error ? error.message.split("\n")[0] : String(error);
      return { reason: `${source} does not load (${message})` };
    }
    const actual = addon.version();
    if (version !== undefined && actual !== version) {
      return { reason: `${source} is version ${actual}, webslm is ${version}` };
    }
    return { addon, source };
  })();
  return availability;
}

/** The version of this package, from its `package.json`. */
function packageVersion(loadModule: Loader): string | undefined {
  try {
    return (loadModule("../package.json") as { version?: string }).version;
  } catch {
    return undefined;
  }
}

/** The package's `native-manifest.json`, when it has one (the published package does). */
function readManifest(loadModule: Loader): NativeManifest | undefined {
  try {
    return loadModule("../native-manifest.json") as NativeManifest;
  } catch {
    return undefined;
  }
}

/** @internal Forgets the loaded addon (tests). */
export function resetNativeAddon(): void {
  availability = undefined;
}
