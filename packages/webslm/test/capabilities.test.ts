import { describe, expect, it, vi } from "vitest";

import { detectCapabilities, getWebGpuAdapterSummary } from "../src/capabilities.js";

describe("detectCapabilities", () => {
  it("reports nothing in an empty environment", () => {
    expect(detectCapabilities({})).toEqual({
      webgpu: false,
      crossOriginIsolated: false,
      simd: false,
      threads: false,
    });
  });

  it("detects WebGPU from navigator.gpu", () => {
    expect(detectCapabilities({ navigator: { gpu: {} } }).webgpu).toBe(true);
    expect(detectCapabilities({ navigator: {} }).webgpu).toBe(false);
  });

  it("enables threads only when isolated with SharedArrayBuffer", () => {
    const isolated = { crossOriginIsolated: true, SharedArrayBuffer };
    expect(detectCapabilities(isolated)).toMatchObject({
      crossOriginIsolated: true,
      threads: true,
    });
    expect(detectCapabilities({ ...isolated, crossOriginIsolated: false }).threads).toBe(false);
    expect(detectCapabilities({ crossOriginIsolated: true }).threads).toBe(false);
  });

  it("probes SIMD with WebAssembly.validate", () => {
    const validate = vi.fn(() => true);
    expect(detectCapabilities({ WebAssembly: { validate } }).simd).toBe(true);
    expect(validate).toHaveBeenCalledOnce();
    expect(detectCapabilities({ WebAssembly: { validate: () => false } }).simd).toBe(false);
  });

  it("treats a throwing validator as no SIMD", () => {
    const validate = () => {
      throw new Error("unsupported");
    };
    expect(detectCapabilities({ WebAssembly: { validate } }).simd).toBe(false);
  });

  it("finds SIMD support in the real runtime", () => {
    // Node 22+ ships SIMD128.
    expect(detectCapabilities().simd).toBe(true);
  });
});

describe("getWebGpuAdapterSummary", () => {
  it("returns null without WebGPU", async () => {
    await expect(getWebGpuAdapterSummary(undefined)).resolves.toBeNull();
  });

  it("returns null when no adapter is available", async () => {
    const gpu = { requestAdapter: async () => null } as unknown as GPU;
    await expect(getWebGpuAdapterSummary(gpu)).resolves.toBeNull();
  });

  it("returns null when the request throws", async () => {
    const gpu = {
      requestAdapter: async () => {
        throw new Error("blocked");
      },
    } as unknown as GPU;
    await expect(getWebGpuAdapterSummary(gpu)).resolves.toBeNull();
  });

  it("summarizes the adapter", async () => {
    const requestAdapter = vi.fn(async () => ({
      info: { vendor: "apple", architecture: "metal-3", device: "", description: "M3" },
      features: new Set(["shader-f16"]),
      limits: { maxStorageBufferBindingSize: 1 << 30 },
    }));
    const summary = await getWebGpuAdapterSummary({ requestAdapter } as unknown as GPU);
    expect(requestAdapter).toHaveBeenCalledWith({ powerPreference: "high-performance" });
    expect(summary).toEqual({
      vendor: "apple",
      architecture: "metal-3",
      device: "",
      description: "M3",
      shaderF16: true,
      maxStorageBufferBindingSize: 1 << 30,
    });
  });
});
