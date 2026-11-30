/**
 * What a call asks the model to write: text, JSON (constrained by the
 * engine's JSON grammar when it can enforce the schema), or the input of a
 * single forced tool, which is JSON following the tool's schema.
 */

import type {
  LanguageModelV4CallOptions,
  LanguageModelV4FunctionTool,
  SharedV4Warning,
} from "@ai-sdk/provider";

/**
 * JSON Schema keywords the engine's constrained decoding rejects (kept in
 * sync with `UNSUPPORTED` in `crates/webslm-core/src/grammar.rs`).
 */
const UNSUPPORTED_KEYWORDS: readonly string[] = [
  "$ref",
  "$dynamicRef",
  "anyOf",
  "oneOf",
  "allOf",
  "not",
  "if",
  "then",
  "else",
  "pattern",
  "patternProperties",
  "propertyNames",
  "format",
  "minimum",
  "maximum",
  "exclusiveMinimum",
  "exclusiveMaximum",
  "multipleOf",
  "minLength",
  "maxLength",
  "minProperties",
  "maxProperties",
  "dependentRequired",
  "dependentSchemas",
  "uniqueItems",
  "prefixItems",
  "contains",
  "minContains",
  "maxContains",
  "unevaluatedProperties",
  "unevaluatedItems",
];

/** The first keyword of `schema` (or of a schema nested in it) that the engine cannot enforce. */
export function unsupportedKeyword(schema: unknown): string | undefined {
  if (typeof schema !== "object" || schema === null || Array.isArray(schema)) return undefined;
  const map = schema as Record<string, unknown>;
  const found = UNSUPPORTED_KEYWORDS.find((keyword) => keyword in map);
  if (found !== undefined) return found;
  const nested: unknown[] = [map.items, map.additionalProperties];
  if (typeof map.properties === "object" && map.properties !== null) {
    nested.push(...Object.values(map.properties));
  }
  for (const child of nested) {
    const inner = unsupportedKeyword(child);
    if (inner !== undefined) return inner;
  }
  return undefined;
}

/** What the model writes. */
export type OutputMode =
  | { readonly kind: "text" }
  | {
      readonly kind: "json";
      /** The schema the engine enforces, when it can; else any JSON object. */
      readonly schema?: Readonly<Record<string, unknown>>;
    }
  | { readonly kind: "tool"; readonly tool: LanguageModelV4FunctionTool; readonly schema: Readonly<Record<string, unknown>> };

/** The output mode of a call, the system instruction that goes with it, and warnings. */
export interface PreparedOutput {
  readonly mode: OutputMode;
  readonly instruction?: string;
  readonly warnings: SharedV4Warning[];
}

function describe(name: string | undefined, description: string | undefined): string {
  return [name, description].filter((s) => s !== undefined && s !== "").join(": ");
}

/** The function tool a call forces, when there is exactly one it can be. */
function forcedTool(options: LanguageModelV4CallOptions): LanguageModelV4FunctionTool | undefined {
  const tools = (options.tools ?? []).filter((t): t is LanguageModelV4FunctionTool => t.type === "function");
  const choice = options.toolChoice;
  if (choice?.type === "tool") return tools.find((t) => t.name === choice.toolName);
  if (choice?.type === "required" && tools.length === 1 && options.tools?.length === 1) return tools[0];
  return undefined;
}

/**
 * Decides what the model writes:
 *
 * - `responseFormat: { type: "json" }`: JSON, with its schema enforced token
 *   by token when the engine supports every keyword in it; otherwise any JSON
 *   object, the schema given in the system prompt (a `compatibility` warning).
 * - one forced function tool (`toolChoice` naming it, or `"required"` with a
 *   single tool): the tool's input, constrained to its schema, returned as a
 *   tool call. A schema the engine cannot enforce, several tools or
 *   `toolChoice: "auto"` leave tools unsupported (a warning; the model answers
 *   with text). `toolChoice: "none"` ignores the tools.
 */
export function prepareOutput(options: LanguageModelV4CallOptions): PreparedOutput {
  const warnings: SharedV4Warning[] = [];
  const tools = options.tools ?? [];
  if (tools.length > 0 && options.toolChoice?.type !== "none") {
    const tool = forcedTool(options);
    const keyword = tool === undefined ? undefined : unsupportedKeyword(tool.inputSchema);
    if (tool !== undefined && keyword === undefined && typeof tool.inputSchema === "object") {
      const schema = tool.inputSchema as Readonly<Record<string, unknown>>;
      const what = describe(tool.name, tool.description);
      return {
        mode: { kind: "tool", tool, schema },
        instruction:
          `Call the tool ${what}. Answer with its input only, as a JSON value following this ` +
          `JSON schema: ${JSON.stringify(schema)}`,
        warnings,
      };
    }
    warnings.push({
      type: "unsupported",
      feature: "tools",
      details:
        keyword !== undefined
          ? `the tool's input schema uses \`${keyword}\`, which constrained decoding cannot enforce: the model answers with text`
          : "webslm calls a tool only when the call forces a single one (toolChoice): the model answers with text",
    });
  }

  const format = options.responseFormat;
  if (format?.type !== "json") return { mode: { kind: "text" }, warnings };
  const what = describe(format.name, format.description);
  const schema = format.schema;
  const keyword = schema === undefined ? undefined : unsupportedKeyword(schema);
  const instruction = [
    "Answer with a single JSON value and nothing else: no prose, no code fence.",
    ...(what === "" ? [] : [`It describes ${what}.`]),
    ...(schema === undefined ? [] : [`It must follow this JSON schema: ${JSON.stringify(schema)}`]),
  ].join(" ");
  if (schema === undefined || typeof schema !== "object" || keyword !== undefined) {
    if (keyword !== undefined) {
      warnings.push({
        type: "compatibility",
        feature: "responseFormat",
        details: `the schema uses \`${keyword}\`, which constrained decoding cannot enforce: the output is constrained to a JSON object, the schema is given in the system prompt`,
      });
    }
    return { mode: { kind: "json" }, instruction, warnings };
  }
  return {
    mode: { kind: "json", schema: schema as Readonly<Record<string, unknown>> },
    instruction,
    warnings,
  };
}

/** Reasoning budgets (tokens) of the AI SDK's effort levels; the higher ones are unbounded. */
const THINKING_BUDGETS: Readonly<Record<string, number>> = {
  minimal: 128,
  low: 512,
  medium: 2048,
};

/** The thinking budget of a `reasoning` level, when it sets one. */
export function thinkingBudgetOf(reasoning: LanguageModelV4CallOptions["reasoning"]): number | undefined {
  return reasoning === undefined ? undefined : THINKING_BUDGETS[reasoning];
}

/** A tool call id, unique enough within a conversation. */
export function toolCallId(): string {
  const random = globalThis.crypto?.randomUUID?.();
  return `call_${random ?? `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`}`;
}
