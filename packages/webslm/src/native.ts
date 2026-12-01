/**
 * The native engine in Node: a Node-API addon built from the same Rust
 * engine (`crates/webslm-node`), shipped as one optional dependency per
 * platform (`@webslm/native-<platform>`, the layout of `@napi-rs/cli`,
 * `@swc/core` or `lightningcss`). The package manager installs the one
 * matching the machine (`os`, `cpu` and `libc` fields); when it is missing
 * (another platform, `--no-optional`, a lockfile made elsewhere) the
 * WebAssembly engine runs instead.
 *
 * The addon runs the native CPU kernels (NEON, AVX2, AVX-512 VNNI) on every
 * core and the GPU through `wgpu` (Metal on macOS, Vulkan or DX12 on Linux
 * and Windows), with the device rules of the command-line tool.
 *
 * Node-only: the engine imports this module only in Node, and the package
 * name is computed at run time, so browser bundles never reference the
 * platform packages.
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
}

/** A model loaded by the native engine. */
export interface NativeModel {
  info(): NativeModelInfo;
  applyAdapter(dir: string, optionsJson: string): Promise<unknown>;
  removeAdapter(): Promise<unknown>;
  createSession(): Promise<NativeSession>;
  chat: NativeSession["chat"];
  generate: NativeSession["generate"];
  reset(): Promise<void>;
  tokenize(text: string, addSpecialTokens: boolean): Promise<Uint32Array>;
  detokenize(ids: Uint32Array, skipSpecialTokens: boolean): Promise<string>;
  renderChat(messagesJson: string, kwargsJson: string): Promise<string>;
  free(): void;
}

/** The exports of the addon. */
export interface NativeAddon {
  version(): string;
  supportedModelTypes(): string[];
  buildInfo(): { version: string; target: string; kernels: string; threads: number };
  readonly NativeModel: {
    load(dir: string, optionsJson: string, args?: NativeLoadArgs | null): Promise<NativeModel>;
  };
  readonly CancelToken: new () => NativeCancelToken;
}

/** Where the addon came from, or why it could not load. */
export type NativeAvailability =
  | { readonly addon: NativeAddon; readonly source: string }
  | { readonly addon?: undefined; readonly reason: string };

/** What {@link nativePackage} reads; `process` by default. */
export interface PlatformInfo {
  readonly platform: string;
  readonly arch: string;
  /** Linux only: whether the C library is musl (Alpine) rather than glibc. */
  readonly musl?: boolean;
}

/** The platforms a package is published for. */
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

/** The platform package for `info` (`@webslm/native-<platform>`), when one is published. */
export function nativePackage(info: PlatformInfo): `@webslm/native-${NativePlatform}` | undefined {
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
  return (NATIVE_PLATFORMS as readonly string[]).includes(platform)
    ? (`@webslm/native-${platform}` as `@webslm/native-${NativePlatform}`)
    : undefined;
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
 * local builds) when set, else the platform package. Resolves with the
 * reason when it cannot be used: no package for this platform, not
 * installed, or built for another version of webslm.
 */
export function loadNativeAddon(): Promise<NativeAvailability> {
  availability ??= (async (): Promise<NativeAvailability> => {
    const process = nodeProcess();
    if (process === undefined) return { reason: "the native engine runs in Node only" };
    const { createRequire } = await importNode<{ createRequire(url: string): Loader }>("module");
    const base = import.meta.url;
    const loadModule = createRequire(base);
    const explicit = process.env["WEBSLM_NATIVE_PATH"]?.trim();
    let source: string;
    if (explicit !== undefined && explicit !== "") {
      source = explicit;
    } else {
      const name = nativePackage({
        platform: process.platform,
        arch: process.arch,
        ...(process.platform === "linux" ? { musl: await isMusl(process) } : {}),
      });
      if (name === undefined) {
        return { reason: `no native build for ${process.platform}-${process.arch}` };
      }
      source = name;
    }
    let addon: NativeAddon;
    try {
      addon = loadModule(source) as NativeAddon;
    } catch (error) {
      const message = error instanceof Error ? error.message.split("\n")[0] : String(error);
      return { reason: `${source} is not installed or does not load (${message})` };
    }
    const expected = packageVersion(loadModule);
    const actual = addon.version();
    if (expected !== undefined && actual !== expected) {
      return { reason: `${source} is version ${actual}, webslm is ${expected}` };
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

/** @internal Forgets the loaded addon (tests). */
export function resetNativeAddon(): void {
  availability = undefined;
}
