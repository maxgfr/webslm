/** Models offered in the picker, and formatting helpers. */

import { CURATED_MODELS, type CuratedModel } from "webslm";

/** A model of the picker. */
export type CatalogModel = CuratedModel;

/** The picker: webslm's curated checkpoints. */
export const CATALOG: readonly CatalogModel[] = CURATED_MODELS;

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} kB`;
  return `${bytes} B`;
}

export function formatMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}
