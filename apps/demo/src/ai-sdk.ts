/**
 * The AI SDK example page: `streamText` and `generateText` from `ai` on a
 * webslm model, with the load progress and the usage the SDK reports.
 */

import { generateText, streamText } from "ai";
import { CURATED_MODELS, webslm } from "webslm/ai-sdk";

import { formatBytes } from "./catalog";
import "./styles.css";
import "./ai-sdk.css";

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (found === null) throw new Error(`missing #${id}`);
  return found as T;
}

const form = element<HTMLFormElement>("form");
const modelSelect = element<HTMLSelectElement>("model");
const prompt = element<HTMLTextAreaElement>("prompt");
const temperature = element<HTMLInputElement>("temperature");
const maxTokens = element<HTMLInputElement>("max-tokens");
const streamBox = element<HTMLInputElement>("stream");
const run = element<HTMLButtonElement>("run");
const stop = element<HTMLButtonElement>("stop");
const status = element<HTMLSpanElement>("status");
const output = element<HTMLPreElement>("output");
const reasoningBox = element<HTMLDetailsElement>("reasoning-box");
const reasoning = element<HTMLPreElement>("reasoning");
const usage = element<HTMLParagraphElement>("usage");

for (const model of CURATED_MODELS) {
  modelSelect.append(new Option(`${model.name} (${formatBytes(model.sizeBytes)})`, model.repo));
}

let controller: AbortController | undefined;

stop.addEventListener("click", () => controller?.abort());

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void generate();
});

async function generate(): Promise<void> {
  controller = new AbortController();
  run.disabled = true;
  stop.disabled = false;
  output.textContent = "";
  reasoning.textContent = "";
  reasoningBox.hidden = true;
  usage.textContent = "";
  const model = webslm(modelSelect.value);
  try {
    if (model.info === undefined) {
      await model.load({
        signal: controller.signal,
        onProgress: (p) => {
          status.textContent =
            p.phase === "download" && p.overallTotalBytes > 0
              ? `Downloading ${Math.round((100 * p.overallLoadedBytes) / p.overallTotalBytes)}%`
              : p.phase === "ready"
                ? "Ready"
                : `${p.phase[0]?.toUpperCase()}${p.phase.slice(1)}…`;
        },
      });
    }
    status.textContent = "Generating…";
    const call = {
      model,
      prompt: prompt.value,
      temperature: Number(temperature.value),
      maxOutputTokens: Number(maxTokens.value),
      abortSignal: controller.signal,
    };
    if (streamBox.checked) {
      const result = streamText(call);
      for await (const part of result.fullStream) {
        if (part.type === "text-delta") output.textContent += part.text;
        if (part.type === "reasoning-delta") {
          reasoningBox.hidden = false;
          reasoning.textContent += part.text;
        }
        if (part.type === "error") throw part.error;
      }
      showUsage(await result.finishReason, await result.usage);
    } else {
      const result = await generateText(call);
      output.textContent = result.text;
      if (result.reasoningText !== undefined) {
        reasoningBox.hidden = false;
        reasoning.textContent = result.reasoningText;
      }
      showUsage(result.finishReason, result.usage);
    }
    status.textContent = controller.signal.aborted ? "Stopped" : "Done";
  } catch (error) {
    status.textContent = controller.signal.aborted ? "Stopped" : `Error: ${String(error)}`;
  } finally {
    run.disabled = false;
    stop.disabled = true;
  }
}

function showUsage(
  finishReason: string,
  tokens: { inputTokens: number | undefined; outputTokens: number | undefined },
): void {
  usage.textContent = `${tokens.inputTokens ?? "?"} prompt tokens, ${tokens.outputTokens ?? "?"} generated, finish reason: ${finishReason}`;
}
