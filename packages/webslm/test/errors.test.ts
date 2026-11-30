import { describe, expect, it } from "vitest";

import { deserializeError, isErrorCode, toWebslmError, WebslmError } from "../src/errors.js";

describe("error codes", () => {
  it("keeps the GPU codes the engine throws", () => {
    for (const code of ["GPU_OUT_OF_MEMORY", "GPU_DEVICE_LOST", "GPU_ERROR"] as const) {
      expect(isErrorCode(code)).toBe(true);
      const thrown = Object.assign(new Error("the GPU ran out of memory"), { name: "WebslmError", code });
      const error = toWebslmError(thrown);
      expect(error).toBeInstanceOf(WebslmError);
      expect(error.code).toBe(code);
      expect(deserializeError(error.toJSON()).code).toBe(code);
    }
  });

  it("maps unknown codes to ENGINE", () => {
    expect(deserializeError({ code: "SOMETHING_NEW" as never, message: "x" }).code).toBe("ENGINE");
  });
});
