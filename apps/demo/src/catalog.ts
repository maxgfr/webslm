/** Models offered in the picker, and formatting helpers. */

export interface CatalogModel {
  readonly repo: string;
  readonly name: string;
  readonly params: string;
  /** Download size of the BF16 weights, in bytes (approximate). */
  readonly sizeBytes: number;
  readonly note: string;
  /** Qwen3 can think before answering (`enable_thinking`). */
  readonly thinking?: boolean;
}

export const CATALOG: readonly CatalogModel[] = [
  {
    repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
    name: "SmolLM2 135M",
    params: "135M",
    sizeBytes: 269_060_552,
    note: "Fastest. Good for trying things out.",
  },
  {
    repo: "HuggingFaceTB/SmolLM2-360M-Instruct",
    name: "SmolLM2 360M",
    params: "360M",
    sizeBytes: 723_674_912,
    note: "Better answers, still quick.",
  },
  {
    repo: "LiquidAI/LFM2.5-350M",
    name: "LFM2.5 350M",
    params: "350M",
    sizeBytes: 708_984_464,
    note: "Convolution and attention hybrid.",
  },
  {
    repo: "Qwen/Qwen3-0.6B",
    name: "Qwen3 0.6B",
    params: "0.6B",
    sizeBytes: 1_503_300_328,
    note: "Strongest of the four. Can think step by step.",
    thinking: true,
  },
];

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} kB`;
  return `${bytes} B`;
}

export function formatMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}

/** Splits Qwen3 output into its reasoning (`<think>…</think>`) and its answer. */
export function splitThinking(text: string): { thinking?: string; answer: string; open: boolean } {
  const start = text.indexOf("<think>");
  if (start === -1) return { answer: text, open: false };
  const end = text.indexOf("</think>", start);
  if (end === -1) return { thinking: text.slice(start + 7).trim(), answer: "", open: true };
  return {
    thinking: text.slice(start + 7, end).trim(),
    answer: (text.slice(0, start) + text.slice(end + 8)).trim(),
    open: false,
  };
}
