/**
 * Whether a model fits this browser (or Node process), in which weight
 * format, and with how much context, before downloading it. The rules
 * follow `crates/webslm-models/src/fit.rs`: under 80% of the usable memory
 * a model fits, up to 100% it is tight, beyond it is too big; `"auto"`
 * tries Q8_0 then the 4-bit format, each on every device before the next.
 */

import { WebslmError } from "./errors.js";
import { checkModel, type CheckModelOptions, type ModelCheck } from "./hub.js";
import { estimateModelMemory, textConfig, type EstimateOptions, type MemoryEstimate } from "./memory.js";
import type { Quant } from "./types.js";

/**
 * How a model's memory compares to what a device can hold: under 80% of
 * the usable memory it fits, up to 100% it is tight, beyond (or with one
 * buffer above the device's largest) it is too big. `"unknown"` when the
 * device does not say how much memory it has.
 */
export type FitLevel = "fits" | "tight" | "too-big" | "unknown";

/** Classifies `needed` bytes against `usable` bytes. */
export function classifyFit(needed: number, usable: number | undefined): FitLevel {
  if (usable === undefined) return "unknown";
  if (usable <= 0) return "too-big";
  const ratio = needed / usable;
  if (ratio < 0.8) return "fits";
  if (ratio <= 1) return "tight";
  return "too-big";
}

/** What the browser (or Node) tells about its memory, storage and GPU. */
export interface BrowserResources {
  /** `navigator.deviceMemory` in bytes (Chromium; rounded down, at most 8 GiB). */
  readonly deviceMemoryBytes?: number;
  /** Free space for the model cache: quota minus usage of `navigator.storage.estimate()`. */
  readonly storageAvailableBytes?: number;
  /** The WebGPU adapter, when there is one. */
  readonly webgpu?: {
    readonly description: string;
    /** min(maxBufferSize, maxStorageBufferBindingSize): every buffer is bound whole. */
    readonly maxBufferBytes: number;
  };
}

/** The globals read by {@link getBrowserResources}; tests pass a stub. */
export interface ResourceEnvironment {
  readonly navigator?:
    | {
        readonly deviceMemory?: number;
        readonly storage?: { estimate?: () => Promise<{ quota?: number; usage?: number }> };
        readonly gpu?: {
          requestAdapter(options?: { powerPreference?: "high-performance" | "low-power" }): Promise<{
            readonly info?: { readonly description?: string; readonly vendor?: string };
            readonly limits: { readonly maxBufferSize: number; readonly maxStorageBufferBindingSize: number };
          } | null>;
        };
      }
    | undefined;
}

const GIB = 1024 ** 3;

/** wasm32 addresses at most 4 GiB: the CPU engine's weights, caches and activations live there. */
export const WASM_MEMORY_LIMIT = 4 * GIB;

/** Reads the memory, storage and WebGPU limits this environment reports. Missing figures stay undefined. */
export async function getBrowserResources(
  env: ResourceEnvironment = globalThis as ResourceEnvironment,
): Promise<BrowserResources> {
  const nav = env.navigator;
  const out: { -readonly [K in keyof BrowserResources]: BrowserResources[K] } = {};
  if (typeof nav?.deviceMemory === "number" && nav.deviceMemory > 0) {
    out.deviceMemoryBytes = nav.deviceMemory * GIB;
  }
  try {
    const estimate = await nav?.storage?.estimate?.();
    if (typeof estimate?.quota === "number") {
      out.storageAvailableBytes = Math.max(0, estimate.quota - (estimate.usage ?? 0));
    }
  } catch {
    // Storage estimates are unavailable (insecure context, Node).
  }
  try {
    const adapter = await nav?.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (adapter !== null && adapter !== undefined) {
      out.webgpu = {
        description: adapter.info?.description || adapter.info?.vendor || "WebGPU adapter",
        maxBufferBytes: Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize),
      };
    }
  } catch {
    // No adapter.
  }
  return out;
}

/** Memory left to the OS and the rest of the browser: a quarter of RAM, between 1 and 4 GiB (as `webslm fit`). */
function osReserve(ram: number): number {
  return Math.min(Math.max(ram / 4, GIB), 4 * GIB);
}

/** What one device can hold. */
export interface DeviceLimits {
  readonly device: "webgpu" | "cpu";
  /** Bytes a model may use (undefined: unknown). */
  readonly usableBytes?: number;
  /** Largest single buffer. */
  readonly maxBufferBytes?: number;
  /** Where `usableBytes` comes from. */
  readonly source: string;
}

/** The devices of `resources`, WebGPU first when there is an adapter. */
export function deviceLimits(resources: BrowserResources): DeviceLimits[] {
  const ram = resources.deviceMemoryBytes;
  const ramUsable = ram === undefined ? undefined : ram - osReserve(ram);
  const devices: DeviceLimits[] = [];
  if (resources.webgpu !== undefined) {
    devices.push({
      device: "webgpu",
      ...(ramUsable === undefined ? {} : { usableBytes: ramUsable }),
      maxBufferBytes: resources.webgpu.maxBufferBytes,
      source:
        ramUsable === undefined
          ? "unknown (browsers do not report GPU memory)"
          : "navigator.deviceMemory less a reserve (browsers do not report GPU memory)",
    });
  }
  devices.push({
    device: "cpu",
    usableBytes: ramUsable === undefined ? WASM_MEMORY_LIMIT : Math.min(ramUsable, WASM_MEMORY_LIMIT),
    source:
      ramUsable === undefined || ramUsable > WASM_MEMORY_LIMIT
        ? "the 4 GiB address space of WebAssembly"
        : "navigator.deviceMemory less a reserve",
  });
  return devices;
}

/** How an estimate fits a device. */
export function fitLevel(estimate: MemoryEstimate, device: DeviceLimits): FitLevel {
  if (device.maxBufferBytes !== undefined && estimate.largestBuffer > device.maxBufferBytes) return "too-big";
  return classifyFit(estimate.total, device.usableBytes);
}

/**
 * The longest context (at most `limit` positions) whose memory stays under
 * 80% of `usable`, or undefined when even a short one does not fit.
 */
export function maxContextLength(estimate: MemoryEstimate, usable: number, limit: number): number | undefined {
  const fixed = Math.max(estimate.total - estimate.kvPerToken * estimate.contextLength, 0);
  const free = Math.floor(usable * 0.8) - fixed;
  if (free < 0) return undefined;
  const positions = estimate.kvPerToken === 0 ? limit : Math.min(Math.floor(free / estimate.kvPerToken), limit);
  return positions >= Math.min(256, limit) ? positions : undefined;
}

/** Formats `quant: "auto"` tries, in order: Q8_0 unless memory is short. */
export const AUTO_QUANTS: readonly Quant[] = ["q8", "q4"];

/** Models with more parameters than this run on WebGPU under `device: "auto"` (as the engine decides). */
const AUTO_GPU_MIN_PARAMS = 100_000_000;

/** A recommendation of {@link fitModel}. */
export interface FitChoice {
  readonly quant: Quant;
  readonly device: "webgpu" | "cpu";
  readonly level: FitLevel;
  /** Longest context that fits, when the device's memory is known. */
  readonly maxContextLength?: number;
}

/**
 * The first of `estimates` (formats in order) that fits one of `devices`
 * (in order), else the first that is tight. Formats are tried outer, so a
 * model keeps Q8_0 as long as some device holds it.
 */
export function chooseFit(
  estimates: readonly MemoryEstimate[],
  devices: readonly DeviceLimits[],
  limit = Number.MAX_SAFE_INTEGER,
): FitChoice | undefined {
  const candidates = estimates.flatMap((estimate) =>
    devices.map((device) => ({ estimate, device, level: fitLevel(estimate, device) })),
  );
  const chosen =
    candidates.find((c) => c.level === "fits" || c.level === "unknown") ??
    candidates.find((c) => c.level === "tight");
  if (chosen === undefined) return undefined;
  const quant = chosen.estimate.quant;
  if (quant !== "q8" && quant !== "q4" && quant !== "f32") return undefined;
  const usable = chosen.device.usableBytes;
  const maxContext = usable === undefined ? undefined : maxContextLength(chosen.estimate, usable, limit);
  return {
    quant,
    device: chosen.device.device,
    level: chosen.level,
    ...(maxContext === undefined ? {} : { maxContextLength: maxContext }),
  };
}

/** One device in a {@link ModelFit}. */
export interface DeviceFit extends DeviceLimits {
  /** Fit per weight format. */
  readonly levels: Readonly<Record<Quant, FitLevel>>;
  /** Longest context that fits, per weight format. */
  readonly maxContextLength: Readonly<Partial<Record<Quant, number>>>;
}

/** Result of {@link fitModel}. */
export interface ModelFit {
  readonly check: ModelCheck;
  readonly resources: BrowserResources;
  /** Memory per weight format at `contextLength`. */
  readonly memory: Readonly<Record<Quant, MemoryEstimate>>;
  readonly contextLength: number;
  readonly devices: readonly DeviceFit[];
  /** Download size against the free storage (undefined when the browser does not say). */
  readonly storage: { readonly neededBytes: number; readonly availableBytes?: number; readonly fits?: boolean };
  /** What `quant: "auto"` and `device: "auto"` would pick, when something fits. */
  readonly recommended?: FitChoice;
  /** The level of the recommendation, or `"too-big"` when nothing fits. */
  readonly level: FitLevel;
}

export interface FitModelOptions extends CheckModelOptions {
  /** Positions of one sequence (default: min(4096, the model's maximum)). */
  readonly contextLength?: number;
  /** Resources to fit against (default: {@link getBrowserResources}). */
  readonly resources?: BrowserResources;
}

const FIT_QUANTS: readonly Quant[] = ["q8", "q4", "f32"];

/**
 * Whether `repo` fits this browser, without downloading weights: memory
 * per weight format (from `config.json` and the safetensors headers, read
 * by Range requests) against `navigator.deviceMemory`, the WebGPU adapter
 * limits and the 4 GiB of WebAssembly, the download against
 * `navigator.storage.estimate()`, and the weight format, device and
 * context length `"auto"` would pick.
 *
 * ```ts
 * const fit = await fitModel("Qwen/Qwen3-0.6B", { contextLength: 8192 });
 * fit.level;        // "fits" | "tight" | "too-big" | "unknown"
 * fit.recommended;  // { quant: "q8", device: "webgpu", level: "fits", maxContextLength: 40960 }
 * ```
 */
export async function fitModel(repo: string, options: FitModelOptions = {}): Promise<ModelFit> {
  const check = await checkModel(repo, options);
  if (check.config === undefined || check.tensors === undefined) {
    throw new WebslmError(
      "INVALID_CHECKPOINT",
      `cannot size ${repo}: ${check.reasons.join("; ") || "no config.json or weights"}`,
    );
  }
  const resources = options.resources ?? (await getBrowserResources());
  return fitFromCheck(check, resources, options.contextLength);
}

/** {@link fitModel} from a check that kept the config and tensor shapes. */
export function fitFromCheck(check: ModelCheck, resources: BrowserResources, contextLength?: number): ModelFit {
  const config = check.config;
  const tensors = check.tensors ?? [];
  const estimate = (quant: Quant) =>
    estimateModelMemory(config, tensors, {
      quant,
      ...(contextLength === undefined ? {} : { contextLength }),
    });
  const memory = { q8: estimate("q8"), q4: estimate("q4"), f32: estimate("f32") };
  const limit = maxPositions(config);
  const all = deviceLimits(resources);
  const devices: DeviceFit[] = all.map((device) => {
    const levels = { q8: "unknown", q4: "unknown", f32: "unknown" } as Record<Quant, FitLevel>;
    const maxContext: Partial<Record<Quant, number>> = {};
    for (const quant of FIT_QUANTS) {
      levels[quant] = fitLevel(memory[quant], device);
      const usable = device.usableBytes;
      const n = usable === undefined ? undefined : maxContextLength(memory[quant], usable, limit);
      if (n !== undefined) maxContext[quant] = n;
    }
    return { ...device, levels, maxContextLength: maxContext };
  });
  // `device: "auto"` keeps small models on the CPU.
  const autoDevices = check.params > AUTO_GPU_MIN_PARAMS ? all : all.filter((d) => d.device === "cpu");
  const recommended = chooseFit(
    AUTO_QUANTS.map((q) => memory[q]),
    autoDevices,
    limit,
  );
  const available = resources.storageAvailableBytes;
  return {
    check,
    resources,
    memory,
    contextLength: memory.q8.contextLength,
    devices,
    storage: {
      neededBytes: check.sizeBytes,
      ...(available === undefined ? {} : { availableBytes: available, fits: check.sizeBytes <= available }),
    },
    ...(recommended === undefined ? {} : { recommended }),
    level: recommended?.level ?? "too-big",
  };
}

function maxPositions(config: unknown): number {
  try {
    return textConfig(config).maxPositionEmbeddings ?? Number.MAX_SAFE_INTEGER;
  } catch {
    return Number.MAX_SAFE_INTEGER;
  }
}

/**
 * A quick verdict from a parameter count alone (search results carry no
 * config): Q8_0 weights plus 10% and 64 MiB for the runtime, Q4 when Q8_0
 * does not fit, against the devices of `resources`.
 */
export function fitParams(
  params: number,
  resources: BrowserResources,
): { readonly quant: Quant; readonly level: FitLevel; readonly neededBytes: number; readonly usableBytes?: number } {
  const needed = (bytesPerValue: number) => {
    const weights = params * bytesPerValue;
    return Math.ceil(weights * 1.1 + 64 * 1024 * 1024);
  };
  const devices = deviceLimits(resources).filter((d) => params > AUTO_GPU_MIN_PARAMS || d.device === "cpu");
  let fallback: { quant: Quant; level: FitLevel; neededBytes: number; usableBytes?: number } | undefined;
  for (const [quant, bytesPerValue] of [
    ["q8", 34 / 32],
    ["q4", 20 / 32],
  ] as const) {
    for (const device of devices) {
      const neededBytes = needed(bytesPerValue);
      const level = classifyFit(neededBytes, device.usableBytes);
      const verdict = {
        quant,
        level,
        neededBytes,
        ...(device.usableBytes === undefined ? {} : { usableBytes: device.usableBytes }),
      };
      if (level === "fits" || level === "unknown") return verdict;
      if (level === "tight" && fallback?.level !== "tight") fallback = verdict;
      fallback ??= verdict;
    }
  }
  return fallback ?? { quant: "q8", level: "unknown", neededBytes: needed(34 / 32) };
}

// ---------------------------------------------------------------------------
// `quant: "auto"`

/** Reads a checkpoint file, whole or `[start, end)`; resolves to `undefined` when it does not exist. */
export type CheckpointReader = (
  path: string,
  range?: readonly [number, number],
) => Promise<Uint8Array | undefined>;

/** The parts of a checkpoint an estimate needs. */
export interface CheckpointShapes {
  readonly config: unknown;
  readonly tensors: readonly (readonly [string, readonly number[]])[];
  readonly params: number;
}

const MAX_HEADER_BYTES = 100 * 1024 * 1024;

/** Reads `config.json` and the safetensors headers (no weights) through `read`. */
export async function readCheckpointShapes(read: CheckpointReader): Promise<CheckpointShapes> {
  const json = async (path: string): Promise<unknown> => {
    const bytes = await read(path);
    return bytes === undefined ? undefined : (JSON.parse(new TextDecoder().decode(bytes)) as unknown);
  };
  const config = await json("config.json");
  if (config === undefined) throw new WebslmError("INVALID_CHECKPOINT", "no config.json");
  const index = (await json("model.safetensors.index.json")) as
    | { weight_map?: Record<string, string> }
    | undefined;
  const files =
    index === undefined ? ["model.safetensors"] : [...new Set(Object.values(index.weight_map ?? {}))].sort();
  const tensors: (readonly [string, readonly number[]])[] = [];
  let params = 0;
  for (const file of files) {
    const prefix = await read(file, [0, 8]);
    if (prefix === undefined || prefix.length < 8) {
      throw new WebslmError("INVALID_CHECKPOINT", `${file}: no safetensors header`);
    }
    const length = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true));
    if (length > MAX_HEADER_BYTES) {
      throw new WebslmError("INVALID_CHECKPOINT", `${file}: safetensors header of ${length} bytes`);
    }
    const header = await read(file, [8, 8 + length]);
    if (header === undefined) throw new WebslmError("INVALID_CHECKPOINT", `${file}: truncated header`);
    const parsed = JSON.parse(new TextDecoder().decode(header)) as Record<string, { shape?: unknown }>;
    for (const [name, info] of Object.entries(parsed)) {
      if (name === "__metadata__" || !Array.isArray(info.shape)) continue;
      const shape = info.shape.map(Number);
      tensors.push([name, shape]);
      params += shape.reduce((n, d) => n * d, 1);
    }
  }
  return { config, tensors, params };
}

/** What `quant: "auto"` picks for a checkpoint, and why when it is not Q8_0. */
export function autoQuant(
  shapes: CheckpointShapes,
  resources: BrowserResources,
  contextLength?: number,
  vision?: boolean,
  kv: Pick<EstimateOptions, "kvCache" | "kvResidual" | "kvBudget" | "mtp"> = {},
): { readonly quant: Quant; readonly note?: string } {
  const estimates = AUTO_QUANTS.map((quant) =>
    estimateModelMemory(shapes.config, shapes.tensors, {
      quant,
      ...(contextLength === undefined ? {} : { contextLength }),
      ...(vision === undefined ? {} : { vision }),
      ...(kv.kvCache === undefined ? {} : { kvCache: kv.kvCache }),
      ...(kv.kvResidual === undefined ? {} : { kvResidual: kv.kvResidual }),
      ...(kv.kvBudget === undefined ? {} : { kvBudget: kv.kvBudget }),
      ...(kv.mtp === undefined ? {} : { mtp: kv.mtp }),
    }),
  );
  const all = deviceLimits(resources);
  const devices = shapes.params > AUTO_GPU_MIN_PARAMS ? all : all.filter((d) => d.device === "cpu");
  const choice = chooseFit(estimates, devices);
  const room = devices
    .map((d) => `${d.device} ${d.usableBytes === undefined ? "unknown" : formatSize(d.usableBytes)}`)
    .join(", ");
  const q8 = estimates[0];
  if (choice === undefined) {
    const q4 = estimates[estimates.length - 1];
    return {
      quant: "q4",
      note: `auto: q4, though the model needs about ${formatSize(q4?.total ?? 0)} in 4 bits, more than this environment can use (${room})`,
    };
  }
  if (choice.quant === "q8" || q8 === undefined) return { quant: choice.quant };
  return {
    quant: choice.quant,
    note: `auto: ${choice.quant}, because q8 needs about ${formatSize(q8.total)} (${room})`,
  };
}

function formatSize(bytes: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return unit === 0 ? `${bytes} B` : `${value.toFixed(1)} ${units[unit]}`;
}
