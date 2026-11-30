/** Types mirroring the safetensors header returned by the Rust engine. */

/** Element types defined by the safetensors format. */
export type Dtype =
  | "BOOL"
  | "U8"
  | "I8"
  | "F8_E5M2"
  | "F8_E4M3"
  | "I16"
  | "U16"
  | "F16"
  | "BF16"
  | "I32"
  | "U32"
  | "F32"
  | "F64"
  | "I64"
  | "U64";

/** Location and layout of one tensor. */
export interface TensorInfo {
  readonly name: string;
  readonly dtype: Dtype;
  readonly shape: readonly number[];
  /** `[begin, end)` byte offsets relative to the start of the data section. */
  readonly dataOffsets: readonly [number, number];
}

/** A parsed safetensors header. */
export interface SafetensorsHeader {
  /** Length of the JSON header in bytes. */
  readonly headerLen: number;
  /** Absolute file offset where tensor data starts. */
  readonly dataStart: number;
  /** Tensors keyed by name. `__metadata__` is omitted. */
  readonly tensors: Readonly<Record<string, TensorInfo>>;
}
