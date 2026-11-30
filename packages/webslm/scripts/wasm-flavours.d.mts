// Types of wasm-flavours.mjs, for its tests.

export declare const FLAVOURS: readonly ["simd", "relaxed", "threads"];
export declare const PLACEHOLDER_MARKER: string;
export type FlavourState = "built" | "placeholder" | "missing";
export declare function flavourState(wasmDir: URL, flavour: string): FlavourState;
export declare function placeholderFiles(flavour: string): Record<string, string>;
export declare function writePlaceholders(wasmDir: URL): Record<string, FlavourState | "placeholder written">;
export declare function packProblems(wasmDir: URL): string[];
