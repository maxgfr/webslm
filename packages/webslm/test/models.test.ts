import { describe, expect, it } from "vitest";

import { loadModel, MODEL_FAMILIES } from "../src/models.js";

describe("loadModel", () => {
  it("rejects until the engine lands", async () => {
    await expect(loadModel("HuggingFaceTB/SmolLM2-135M-Instruct")).rejects.toThrow(
      /not implemented/,
    );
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
