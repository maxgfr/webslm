import { describe, expect, it, vi } from "vitest";

import {
  bytesForParams,
  checkModel,
  EMBEDDING_REASON,
  isEmbeddingModel,
  estimateMemory,
  fileUrl,
  formatParams,
  hubHeaders,
  isAdapterListing,
  packedWeightsReason,
  pickGgufFile,
  searchModels,
  selectCheckpointFiles,
} from "../src/hub.js";
import { fakeHub, safetensorsFile, text } from "./helpers.js";

const SEARCH_RESULTS = [
  {
    id: "Qwen/Qwen3-0.6B",
    gated: false,
    downloads: 1000,
    pipeline_tag: "text-generation",
    config: { model_type: "qwen3", architectures: ["Qwen3ForCausalLM"] },
    safetensors: { parameters: { BF16: 751_632_384 }, total: 751_632_384 },
  },
  {
    id: "Qwen/Qwen3-8B",
    gated: false,
    config: { model_type: "qwen3" },
    safetensors: { parameters: { BF16: 8_190_735_360 }, total: 8_190_735_360 },
  },
  {
    id: "Qwen/Qwen2.5-VL-3B-Instruct",
    gated: false,
    config: { model_type: "qwen2_5_vl" },
    safetensors: { parameters: { BF16: 3_754_622_976 }, total: 3_754_622_976 },
  },
  {
    id: "meta-llama/Llama-3.2-1B",
    gated: "manual",
    config: { model_type: "llama" },
    safetensors: { parameters: { BF16: 1_235_814_400 }, total: 1_235_814_400 },
  },
  { id: "someone/qwen-gguf", gated: false, config: { model_type: "qwen3" } },
  {
    id: "bartowski/SmolLM2-135M-Instruct-GGUF",
    gated: false,
    gguf: { total: 134_515_008, architecture: "llama", context_length: 8192 },
  },
  { id: "someone/gemma-gguf", gated: false, gguf: { total: 1_000_000_000, architecture: "gemma3" } },
  { id: "someone/no-config", gated: false },
];

function searchFetch() {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    void input;
    return Response.json(SEARCH_RESULTS);
  });
  return fetchMock;
}

describe("searchModels", () => {
  it("queries the Hub with the expected parameters", async () => {
    const fetchMock = searchFetch();
    await searchModels("qwen", { fetch: fetchMock as typeof fetch, limit: 5 });
    const url = new URL(String(fetchMock.mock.calls[0]?.[0]));
    expect(url.origin + url.pathname).toBe("https://huggingface.co/api/models");
    expect(url.searchParams.get("search")).toBe("qwen");
    expect(url.searchParams.get("sort")).toBe("downloads");
    expect(url.searchParams.get("limit")).toBe("5");
    expect(url.searchParams.getAll("expand[]")).toEqual(
      expect.arrayContaining(["safetensors", "gguf", "config", "gated"]),
    );
  });

  it("marks supported, gated, too large and unsupported repositories", async () => {
    const models = await searchModels("qwen", { fetch: searchFetch() as typeof fetch });
    const byRepo = Object.fromEntries(models.map((m) => [m.repo, m]));
    expect(byRepo["Qwen/Qwen3-0.6B"]).toMatchObject({
      supported: true,
      gated: false,
      modelType: "qwen3",
      params: 751_632_384,
      sizeBytes: 751_632_384 * 2,
      downloads: 1000,
      pipelineTag: "text-generation",
    });
    expect(byRepo["Qwen/Qwen3-0.6B"]?.reason).toBeUndefined();
    expect(byRepo["Qwen/Qwen3-8B"]).toMatchObject({ supported: false });
    expect(byRepo["Qwen/Qwen3-8B"]?.reason).toMatch(/8\.2B parameters exceed the 2B limit/);
    expect(byRepo["Qwen/Qwen2.5-VL-3B-Instruct"]?.reason).toMatch(/qwen2_5_vl/);
    expect(byRepo["meta-llama/Llama-3.2-1B"]).toMatchObject({ supported: true, gated: "manual" });
    expect(byRepo["someone/qwen-gguf"]).toMatchObject({ supported: false, reason: "no safetensors weights" });
    expect(byRepo["someone/no-config"]?.reason).toMatch(/model_type/);
    // GGUF files of a supported architecture run without a config.json.
    expect(byRepo["bartowski/SmolLM2-135M-Instruct-GGUF"]).toMatchObject({
      supported: true,
      gguf: true,
      modelType: "llama",
      params: 134_515_008,
    });
    // Their size is not in the search result: unknown, never "0 B".
    expect(byRepo["bartowski/SmolLM2-135M-Instruct-GGUF"]?.sizeBytes).toBeUndefined();
    expect(byRepo["someone/gemma-gguf"]?.supported).toBe(false);
  });

  it("refuses embedding, reranker and classifier checkpoints", async () => {
    const entries = [
      { id: "Qwen/Qwen3-Embedding-0.6B", config: { model_type: "qwen3" } },
      { id: "org/embed", pipeline_tag: "feature-extraction", config: { model_type: "qwen3" } },
      { id: "org/st", library_name: "sentence-transformers", config: { model_type: "qwen3" } },
      { id: "org/tagged", tags: ["sentence-transformers"], config: { model_type: "qwen3" } },
      { id: "Qwen/Qwen3-Reranker-0.6B", pipeline_tag: "text-ranking", config: { model_type: "qwen3" } },
    ].map((e) => ({ ...e, safetensors: { parameters: { BF16: 1e8 }, total: 1e8 } }));
    const fetchMock = (async () => Response.json(entries)) as typeof fetch;
    const models = await searchModels("qwen", { fetch: fetchMock });
    expect(models.map((m) => [m.supported, m.reason])).toEqual(
      entries.map(() => [false, EMBEDDING_REASON]),
    );
    expect(models.every((m) => m.embedding === true)).toBe(true);
    expect(isEmbeddingModel({ repo: "Qwen/Qwen3-0.6B", pipelineTag: "text-generation" })).toBe(false);
    expect(isEmbeddingModel({ repo: "org/m", files: ["config.json", "modules.json"] })).toBe(true);
  });

  it("lists supported encoders as embedding models", async () => {
    const entries = [
      {
        id: "sentence-transformers/all-MiniLM-L6-v2",
        pipeline_tag: "sentence-similarity",
        library_name: "sentence-transformers",
        config: { model_type: "bert" },
      },
      { id: "jhu-clsp/ettin-encoder-17m", pipeline_tag: "fill-mask", config: { model_type: "modernbert" } },
      { id: "BAAI/bge-m3", pipeline_tag: "feature-extraction", config: { model_type: "xlm-roberta" } },
      { id: "Qwen/Qwen3-0.6B", pipeline_tag: "text-generation", config: { model_type: "qwen3" } },
    ].map((e) => ({ ...e, safetensors: { parameters: { F32: 2e7 }, total: 2e7 } }));
    const fetchMock = (async () => Response.json(entries)) as typeof fetch;
    const models = await searchModels("x", { fetch: fetchMock });
    expect(models.map((m) => [m.repo, m.supported, m.embedding === true])).toEqual([
      ["sentence-transformers/all-MiniLM-L6-v2", true, true],
      ["jhu-clsp/ettin-encoder-17m", true, true],
      ["BAAI/bge-m3", false, true],
      ["Qwen/Qwen3-0.6B", true, false],
    ]);
    expect(models[2]?.reason).toBe(EMBEDDING_REASON);
  });

  it("filters by size and support on request", async () => {
    const models = await searchModels("qwen", {
      fetch: searchFetch() as typeof fetch,
      maxParams: 1e9,
      supportedOnly: true,
    });
    expect(models.map((m) => m.repo)).toEqual(["Qwen/Qwen3-0.6B", "bartowski/SmolLM2-135M-Instruct-GGUF"]);
  });

  it("reports HTTP failures as typed errors", async () => {
    const failing = (async () => new Response("oops", { status: 500 })) as typeof fetch;
    await expect(searchModels("x", { fetch: failing })).rejects.toMatchObject({ code: "NETWORK" });
    const offline = (async () => {
      throw new TypeError("Failed to fetch");
    }) as typeof fetch;
    await expect(searchModels("x", { fetch: offline })).rejects.toMatchObject({ code: "NETWORK" });
  });
});

describe("checkModel", () => {
  const SHA = "f".repeat(40);
  const weights = safetensorsFile({
    "model.embed_tokens.weight": { dtype: "BF16", shape: [16, 8] },
    "model.norm.weight": { dtype: "F32", shape: [8] },
  });

  it("checks config, tokenizer, template and weights without downloading them", async () => {
    const hub = fakeHub({
      repo: "org/ok",
      sha: SHA,
      files: {
        "config.json": text('{"model_type":"qwen3"}'),
        "tokenizer.json": text("{}"),
        "tokenizer_config.json": text('{"chat_template":"x"}'),
        "model.safetensors": weights,
      },
    });
    const check = await checkModel("org/ok", { fetch: hub.fetch });
    expect(check).toMatchObject({
      repo: "org/ok",
      sha: SHA,
      supported: true,
      reasons: [],
      modelType: "qwen3",
      hasTokenizer: true,
      hasChatTemplate: true,
      weightFiles: ["model.safetensors"],
      params: 16 * 8 + 8,
      dtypes: { BF16: 128, F32: 8 },
    });
    // Only the two header ranges of the weights were fetched.
    const weightRequests = hub.requests.filter((r) => r.url.endsWith("model.safetensors"));
    expect(weightRequests.map((r) => r.range)).toEqual([
      "bytes=0-7",
      expect.stringMatching(/^bytes=8-\d+$/),
    ]);
  });

  it("explains what is missing", async () => {
    const hub = fakeHub({
      repo: "org/bad",
      sha: SHA,
      files: {
        "config.json": text('{"model_type":"gpt2"}'),
        "pytorch_model.bin": text("x"),
      },
    });
    const check = await checkModel("org/bad", { fetch: hub.fetch });
    expect(check.supported).toBe(false);
    expect(check.hasChatTemplate).toBe(false);
    expect(check.reasons).toEqual([
      'architecture "gpt2" is not supported yet',
      "no tokenizer.json (only fast tokenizers are supported)",
      "no safetensors weights",
    ]);
  });
});

describe("hub helpers", () => {
  it("rules out pre-quantized checkpoints", () => {
    expect(packedWeightsReason({ BF16: 200, U32: 800 })).toContain("U32");
    expect(packedWeightsReason({ BF16: 100_000, I64: 512 })).toBeUndefined();
    expect(packedWeightsReason({ F16: 10 })).toBeUndefined();
  });


  it("builds file URLs", () => {
    expect(fileUrl("org/m", "abc", "sub dir/f.json")).toBe(
      "https://huggingface.co/org/m/resolve/abc/sub%20dir/f.json",
    );
    expect(fileUrl("org/m", "main", "f", "https://mirror.example/")).toBe(
      "https://mirror.example/org/m/resolve/main/f",
    );
  });

  it("reads the endpoint from HF_ENDPOINT unless one is given", () => {
    vi.stubEnv("HF_ENDPOINT", "http://127.0.0.1:4180/");
    try {
      expect(fileUrl("org/m", "abc", "f.json")).toBe("http://127.0.0.1:4180/org/m/resolve/abc/f.json");
      expect(fileUrl("org/m", "abc", "f.json", "https://mirror.example")).toBe(
        "https://mirror.example/org/m/resolve/abc/f.json",
      );
      expect(hubHeaders("http://127.0.0.1:4180/api/models", { token: "hf_x" })).toEqual({
        authorization: "Bearer hf_x",
      });
      vi.stubEnv("HF_ENDPOINT", " ");
      expect(fileUrl("org/m", "abc", "f.json")).toBe("https://huggingface.co/org/m/resolve/abc/f.json");
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("sends the token only to the Hub's origin", () => {
    const options = { token: "hf_x" };
    expect(hubHeaders("https://huggingface.co/api/models", options)).toEqual({
      authorization: "Bearer hf_x",
    });
    expect(hubHeaders("https://cdn.example/file", options)).toEqual({});
    expect(hubHeaders("https://huggingface.co/x", {})).toEqual({});
  });

  it("selects checkpoint files", () => {
    const names = ["config.json", "tokenizer.json", "README.md", "model.safetensors", "chat_template.jinja"];
    expect(selectCheckpointFiles(names)).toEqual({
      side: ["config.json", "tokenizer.json", "chat_template.jinja"],
      weights: ["model.safetensors"],
    });
    expect(selectCheckpointFiles(["a.safetensors", "sub/b.safetensors"]).weights).toEqual(["a.safetensors"]);
    // A PEFT LoRA adapter repository: only its two files.
    expect(
      selectCheckpointFiles(["README.md", "adapter_config.json", "adapter_model.safetensors", "tokenizer.json"]),
    ).toEqual({ side: ["adapter_config.json"], weights: ["adapter_model.safetensors"] });
    expect(isAdapterListing(["adapter_config.json", "adapter_model.safetensors", "config.json"])).toBe(false);
  });

  it("selects GGUF files", () => {
    const gguf = ["README.md", "m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-f16.gguf", "mmproj-f16.gguf"];
    expect(pickGgufFile(gguf)).toBe("m-Q8_0.gguf");
    expect(pickGgufFile(["b.gguf", "a.gguf"])).toBe("a.gguf");
    expect(pickGgufFile(["model-00001-of-00002.gguf"])).toBeUndefined();
    // A repository of GGUF files: its preferred one, or the one named.
    expect(selectCheckpointFiles(gguf)).toEqual({ side: [], weights: ["m-Q8_0.gguf"] });
    expect(selectCheckpointFiles(gguf, undefined, "m-f16.gguf").weights).toEqual(["m-f16.gguf"]);
    expect(selectCheckpointFiles(gguf, undefined, "missing.gguf").weights).toEqual([]);
    // Next to safetensors weights, only when named, with the tokenizer files.
    const both = ["config.json", "tokenizer.json", "model.safetensors", "m.q8_0.gguf"];
    expect(selectCheckpointFiles(both).weights).toEqual(["model.safetensors"]);
    expect(selectCheckpointFiles(both, undefined, "m.q8_0.gguf")).toEqual({
      side: ["config.json", "tokenizer.json"],
      weights: ["m.q8_0.gguf"],
    });
  });

  it("formats and estimates sizes", () => {
    expect(formatParams(135_000_000)).toBe("135M");
    expect(formatParams(1_500_000_000)).toBe("1.5B");
    expect(formatParams(2e9)).toBe("2B");
    expect(bytesForParams({ BF16: 10, F32: 1 })).toBe(24);
    expect(estimateMemory(32)).toEqual({ q8: 34, q4: 18, f32: 128 });
  });
});
