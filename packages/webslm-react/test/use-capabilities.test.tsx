import { cleanup, render, renderHook, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useCapabilities } from "../src/index.js";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("useCapabilities", () => {
  it("reports the environment", () => {
    vi.stubGlobal("crossOriginIsolated", true);
    vi.stubGlobal("navigator", { gpu: {} });

    const { result } = renderHook(() => useCapabilities());

    expect(result.current).toEqual({
      webgpu: true,
      crossOriginIsolated: true,
      simd: true,
      threads: true,
    });
  });

  it("reports missing WebGPU and isolation", () => {
    vi.stubGlobal("crossOriginIsolated", false);
    vi.stubGlobal("navigator", {});

    const { result } = renderHook(() => useCapabilities());

    expect(result.current.webgpu).toBe(false);
    expect(result.current.threads).toBe(false);
  });

  it("keeps the same object across renders", () => {
    const { result, rerender } = renderHook(() => useCapabilities());
    const first = result.current;
    rerender();
    expect(result.current).toBe(first);
  });

  it("drives rendering", () => {
    vi.stubGlobal("navigator", { gpu: {} });

    function Badge() {
      const { webgpu } = useCapabilities();
      return <p>{webgpu ? "WebGPU available" : "CPU only"}</p>;
    }
    render(<Badge />);

    expect(screen.getByText("WebGPU available")).toBeDefined();
  });
});
