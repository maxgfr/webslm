/** Turns an AI SDK prompt into the chat messages a chat template renders. */

import type {
  LanguageModelV4FilePart,
  LanguageModelV4Prompt,
  LanguageModelV4ToolResultOutput,
  SharedV4Warning,
} from "@ai-sdk/provider";

import { WebslmError } from "../errors.js";
import type { ChatInputMessage, ContentPart } from "../types.js";

/** The chat messages of a prompt, and what could only be approximated. */
export interface ConvertedPrompt {
  readonly messages: ChatInputMessage[];
  readonly warnings: SharedV4Warning[];
}

/** The text of a file part: inline text documents only (the engine reads text). */
function fileText(part: LanguageModelV4FilePart): string {
  if (part.data.type === "text") return part.data.text;
  throw new WebslmError(
    "INVALID_ARGUMENT",
    `file parts of type ${part.mediaType} are not supported (text documents are, and images and videos for vision-language models)`,
  );
}

function base64Bytes(data: string): Uint8Array {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/**
 * A file part as message content: an image or a video for vision-language
 * models (`image/*`, `video/*`), else its inline text.
 */
function filePart(part: LanguageModelV4FilePart): ContentPart {
  const kind = part.mediaType.split("/")[0];
  if ((kind === "image" || kind === "video") && part.data.type !== "text") {
    let source: Uint8Array | URL;
    switch (part.data.type) {
      case "data":
        source = typeof part.data.data === "string" ? base64Bytes(part.data.data) : part.data.data;
        break;
      case "url":
        source = part.data.url;
        break;
      default:
        throw new WebslmError("INVALID_ARGUMENT", "provider file references are not supported");
    }
    if (kind === "image") return { type: "image", image: source };
    // Videos are sampled from a URL or a Blob (in browsers).
    const video =
      source instanceof URL ? source : new Blob([source as BlobPart], { type: part.mediaType });
    return { type: "video", video };
  }
  return { type: "text", text: fileText(part) };
}

/** The text of message content (image and video parts left out). */
export function contentText(content: ChatInputMessage["content"]): string {
  if (typeof content === "string") return content;
  return content.map((p) => (p.type === "text" ? p.text : "")).join("");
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
  const messages: ChatInputMessage[] = [];
  const warnings: SharedV4Warning[] = [];
  let toolsAsText = false;
  const push = (role: ChatInputMessage["role"], content: ChatInputMessage["content"]) => {
    const last = messages.at(-1);
    if (last !== undefined && last.role === role && role !== "system") {
      const merged: ChatInputMessage["content"] =
        typeof last.content === "string" && typeof content === "string"
          ? `${last.content}\n\n${content}`
          : [...asParts(last.content), { type: "text", text: "\n\n" }, ...asParts(content)];
      messages[messages.length - 1] = message(role, merged);
    } else {
      messages.push(message(role, content));
    }
  };

  for (const message of prompt) {
    switch (message.role) {
      case "system":
        push("system", message.content);
        break;
      case "user":
        {
          const parts = message.content.map(
            (part): ContentPart => (part.type === "text" ? { type: "text", text: part.text } : filePart(part)),
          );
          // Text-only content stays a string.
          push(
            "user",
            parts.every((p) => p.type === "text") ? parts.map((p) => (p as { text: string }).text).join("") : parts,
          );
        }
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
export function promptText(messages: readonly ChatInputMessage[]): string {
  return messages.map((m) => contentText(m.content)).join("\n\n");
}

function message(role: ChatInputMessage["role"], content: ChatInputMessage["content"]): ChatInputMessage {
  return typeof content === "string" ? { role, content } : { role, content };
}

function asParts(content: ChatInputMessage["content"]): readonly ContentPart[] {
  return typeof content === "string" ? [{ type: "text", text: content }] : content;
}
