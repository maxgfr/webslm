import { useState } from "react";
import { detectCapabilities, type Capabilities } from "webslm";

/**
 * Reports what the browser can do (WebGPU, SIMD, threads, cross-origin
 * isolation). Detection runs once per component, on first render.
 *
 * Placeholder for the hook set to come (`useModel`, `useGenerate`...).
 */
export function useCapabilities(): Capabilities {
  const [capabilities] = useState(detectCapabilities);
  return capabilities;
}
