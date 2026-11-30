import { useCallback, useEffect, useState } from "react";
import { cacheUsage, deleteCachedModel, listCachedModels, type CachedModel, type CacheUsage } from "webslm";

import { formatBytes } from "./catalog";
import { TrashIcon } from "./icons";

/** Models stored in the browser, with storage use and removal. */
export function CachePanel({ refreshKey }: { readonly refreshKey: number }) {
  const [models, setModels] = useState<readonly CachedModel[]>([]);
  const [usage, setUsage] = useState<CacheUsage | undefined>();
  const [error, setError] = useState<string | undefined>();
  const [deleting, setDeleting] = useState<string | undefined>();

  const refresh = useCallback(async () => {
    try {
      const [list, use] = await Promise.all([listCachedModels(), cacheUsage()]);
      setModels(list);
      setUsage(use);
      setError(undefined);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh, refreshKey]);

  async function remove(repo: string) {
    setDeleting(repo);
    try {
      await deleteCachedModel(repo);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeleting(undefined);
      await refresh();
    }
  }

  const quota = usage?.quotaBytes;
  return (
    <section className="panel" aria-labelledby="cache-heading">
      <div className="panel-head">
        <h2 id="cache-heading">Stored models</h2>
        {usage !== undefined && (
          <span className="muted small tabular">{formatBytes(usage.usedBytes)}</span>
        )}
      </div>
      {quota !== undefined && quota > 0 && (
        <div className="quota">
          <div
            className="meter"
            role="meter"
            aria-label="Browser storage used"
            aria-valuemin={0}
            aria-valuemax={quota}
            aria-valuenow={usage?.originUsageBytes ?? usage?.usedBytes ?? 0}
          >
            <span
              style={{
                width: `${Math.min(100, (100 * (usage?.originUsageBytes ?? usage?.usedBytes ?? 0)) / quota)}%`,
              }}
            />
          </div>
          <p className="muted small tabular">
            {formatBytes(usage?.originUsageBytes ?? usage?.usedBytes ?? 0)} used of{" "}
            {formatBytes(quota)} this site may store
            {usage?.persisted === true ? ", kept under storage pressure" : ""}
          </p>
        </div>
      )}
      {error !== undefined && <p className="error-text small">{error}</p>}
      {models.length === 0 ? (
        <p className="muted small">
          Nothing stored yet. A model is saved here on its first download and loads offline after.
        </p>
      ) : (
        <ul className="cache-list">
          {models.map((model) => (
            <li key={`${model.storage}:${model.repo}`}>
              <div>
                <span className="cache-name">{model.repo}</span>
                <span className="muted small tabular">
                  {formatBytes(model.sizeBytes)}
                  {model.revisions.some((r) => !r.complete) ? " · incomplete" : ""}
                </span>
              </div>
              <button
                type="button"
                className="icon-button"
                aria-label={`Delete ${model.repo}`}
                disabled={deleting !== undefined}
                onClick={() => void remove(model.repo)}
              >
                <TrashIcon />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
