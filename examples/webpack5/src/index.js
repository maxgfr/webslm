// webslm in a plain JavaScript page bundled by webpack 5. The engine runs in
// a module Worker; the model is downloaded once into the Origin Private File
// System and loaded from there afterwards.

import { load } from "webslm";

const MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct";

const status = document.getElementById("status");
const backend = document.getElementById("backend");
const loadButton = document.getElementById("load");
const form = document.getElementById("form");
const prompt = document.getElementById("prompt");
const askButton = document.getElementById("ask");
const answer = document.getElementById("answer");

let llm;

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
    status.textContent = `Error: ${error.message}`;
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
    status.textContent = `Error: ${error.message}`;
  }
  askButton.disabled = false;
});
