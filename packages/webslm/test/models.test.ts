import { describe, expect, it } from "vitest";

import { loadModel, MODEL_FAMILIES } from "../src/models.js";

describe("loadModel", () => {
  it("rejects unknown devices before starting anything", async () => {
    await expect(
      loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", { device: "tpu" as "cpu" }),
    ).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
  });

  it("validates its arguments", async () => {
    await expect(loadModel("org/m", { quant: "q3" as "q8" })).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
    await expect(loadModel({ files: {} })).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    for (const options of [
      { kvCache: "int2" as "int4" },
      { kvResidual: -1 },
      { kvBudget: 8 },
      { kvBudget: 100.5 },
    ]) {
      await expect(loadModel("org/m", options)).rejects.toMatchObject({ code: "INVALID_ARGUMENT" });
    }
    await expect(loadModel("org/m", { adapterMode: "fused" as "merged" })).rejects.toMatchObject({
      code: "INVALID_ARGUMENT",
    });
    const controller = new AbortController();
    controller.abort();
    await expect(loadModel("org/m", { signal: controller.signal })).rejects.toMatchObject({
      code: "ABORTED",
    });
  });
});

describe("MODEL_FAMILIES", () => {
  it("has unique names", () => {
    const names = MODEL_FAMILIES.map((family) => family.name);
    expect(new Set(names).size).toBe(names.length);
  });

  it("uses owner/name repository ids", () => {
    for (const family of MODEL_FAMILIES) {
      if (family.exampleRepo !== undefined) {
        expect(family.exampleRepo).toMatch(/^[\w.-]+\/[\w.-]+$/);
      }
    }
  });
});
