// webslm in a plain TypeScript page (no framework), bundled by Vite. The
// engine runs in a module Worker; the model is downloaded once into the
// Origin Private File System and loaded from there afterwards.

import { load, type LLM } from "webslm";

const MODEL = import.meta.env.VITE_WEBSLM_MODEL ?? "HuggingFaceTB/SmolLM2-135M-Instruct";

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (found === null) throw new Error(`missing #${id}`);
  return found as T;
}

const status = element<HTMLParagraphElement>("status");
const backend = element<HTMLParagraphElement>("backend");
const loadButton = element<HTMLButtonElement>("load");
const form = element<HTMLFormElement>("form");
const prompt = element<HTMLInputElement>("prompt");
const askButton = element<HTMLButtonElement>("ask");
const answer = element<HTMLPreElement>("answer");

let llm: LLM | undefined;

loadButton.addEventListener("click", async () => {
  loadButton.disabled = true;
  status.textContent = "Loading…";
  try {
    llm = await load(MODEL, {
      device: "auto", // WebGPU when the browser has an adapter, else the CPU (WebAssembly)
      onProgress: (p) => {
        if (p.overallTotalBytes > 0) {
          status.textContent = `Loading… ${Math.round((100 * p.overallLoadedBytes) / p.overallTotalBytes)}%`;
        }
      },
    });
    backend.textContent = llm.info.backend;
    backend.dataset.flavour = llm.info.cpu?.flavour ?? "";
    status.textContent = "Ready";
    askButton.disabled = false;
  } catch (error) {
    status.textContent = `Error: ${error instanceof Error ? error.message : String(error)}`;
    loadButton.disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (llm === undefined) return;
  askButton.disabled = true;
  status.textContent = "Answering…";
  answer.textContent = "";
  try {
    for await (const text of llm.stream(prompt.value, { maxTokens: 128, temperature: 0 })) {
      answer.textContent += text;
    }
    status.textContent = "Ready";
  } catch (error) {
    status.textContent = `Error: ${error instanceof Error ? error.message : String(error)}`;
  }
  askButton.disabled = false;
});
