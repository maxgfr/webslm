/** Turns an AI SDK prompt into the chat messages a chat template renders. */

import type {
  LanguageModelV4FilePart,
  LanguageModelV4Prompt,
  LanguageModelV4ToolResultOutput,
  SharedV4Warning,
} from "@ai-sdk/provider";

import { WebslmError } from "../errors.js";
import type { ChatMessage } from "../types.js";

/** The chat messages of a prompt, and what could only be approximated. */
export interface ConvertedPrompt {
  readonly messages: ChatMessage[];
  readonly warnings: SharedV4Warning[];
}

/** The text of a file part: inline text documents only (the engine reads text). */
function fileText(part: LanguageModelV4FilePart): string {
  if (part.data.type === "text") return part.data.text;
  throw new WebslmError(
    "INVALID_ARGUMENT",
    `webslm runs text-only models: file parts (${part.mediaType}) are not supported`,
  );
}

function toolOutputText(output: LanguageModelV4ToolResultOutput): string {
  switch (output.type) {
    case "text":
    case "error-text":
      return output.value;
    case "json":
    case "error-json":
      return JSON.stringify(output.value);
    case "execution-denied":
      return output.reason === undefined ? "Execution denied." : `Execution denied: ${output.reason}`;
    case "content":
      return output.value.map((part) => (part.type === "text" ? part.text : "")).join("");
  }
}

function toolCallText(name: string, input: unknown): string {
  return `Calling ${name}(${JSON.stringify(input)})`;
}

function toolResultText(name: string, output: LanguageModelV4ToolResultOutput): string {
  return `${name} returned: ${toolOutputText(output)}`;
}

/**
 * Converts the prompt. Consecutive messages of one role are merged (some
 * templates require alternating turns). Reasoning of earlier answers is
 * dropped, as the templates of reasoning models do. Tool calls and results
 * of earlier turns, which a model without tool support cannot read, become
 * plain text, with a compatibility warning.
 */
export function convertPrompt(prompt: LanguageModelV4Prompt): ConvertedPrompt {
  const messages: ChatMessage[] = [];
  const warnings: SharedV4Warning[] = [];
  let toolsAsText = false;
  const push = (role: ChatMessage["role"], content: string) => {
    const last = messages.at(-1);
    if (last !== undefined && last.role === role && role !== "system") {
      messages[messages.length - 1] = { role, content: `${last.content}\n\n${content}` };
    } else {
      messages.push({ role, content });
    }
  };

  for (const message of prompt) {
    switch (message.role) {
      case "system":
        push("system", message.content);
        break;
      case "user":
        push(
          "user",
          message.content.map((part) => (part.type === "text" ? part.text : fileText(part))).join(""),
        );
        break;
      case "assistant": {
        let text = "";
        for (const part of message.content) {
          switch (part.type) {
            case "text":
              text += part.text;
              break;
            case "file":
              text += fileText(part);
              break;
            case "tool-call":
              toolsAsText = true;
              text += `${text === "" ? "" : "\n"}${toolCallText(part.toolName, part.input)}`;
              break;
            case "tool-result":
              toolsAsText = true;
              text += `${text === "" ? "" : "\n"}${toolResultText(part.toolName, part.output)}`;
              break;
            // Reasoning, reasoning files and custom parts are not sent back.
            default:
              break;
          }
        }
        push("assistant", text);
        break;
      }
      case "tool": {
        const results = message.content.flatMap((part) =>
          part.type === "tool-result" ? [toolResultText(part.toolName, part.output)] : [],
        );
        if (results.length > 0) {
          toolsAsText = true;
          push("user", results.join("\n"));
        }
        break;
      }
    }
  }

  if (toolsAsText) {
    warnings.push({
      type: "compatibility",
      feature: "tool messages",
      details: "earlier tool calls and results are sent to the model as plain text",
    });
  }
  if (messages.length === 0) {
    throw new WebslmError("INVALID_ARGUMENT", "the prompt has no message");
  }
  return { messages, warnings };
}

/**
 * A prompt as plain text, for checkpoints without a chat template (base
 * models complete text): the contents one after the other.
 */
export function promptText(messages: readonly ChatMessage[]): string {
  return messages.map((m) => m.content).join("\n\n");
}
