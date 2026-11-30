import { useEffect, useState } from "react";
import { getWebGpuAdapterSummary, MODEL_FAMILIES, version, type WebGpuAdapterSummary } from "webslm";
import { useCapabilities } from "webslm-react";

/** State of a value loaded asynchronously. */
type Async<T> =
  | { readonly status: "loading" }
  | { readonly status: "done"; readonly value: T }
  | { readonly status: "error"; readonly error: string };

function useAsync<T>(load: () => Promise<T>): Async<T> {
  const [state, setState] = useState<Async<T>>({ status: "loading" });
  useEffect(() => {
    let active = true;
    load().then(
      (value) => active && setState({ status: "done", value }),
      (error: unknown) => active && setState({ status: "error", error: String(error) }),
    );
    return () => {
      active = false;
    };
  }, [load]);
  return state;
}

export function App() {
  const capabilities = useCapabilities();
  const engine = useAsync(version);
  const adapter = useAsync(getWebGpuAdapterSummary);

  return (
    <main>
      <header>
        <h1>webslm</h1>
        <p className="lede">
          Small language and vision-language models in the browser, straight from their original
          Hugging Face checkpoints, on WebGPU or the CPU.
        </p>
        <p className="notice">Early development: no model runs yet. This page checks the build.</p>
      </header>

      <section aria-labelledby="engine-heading">
        <h2 id="engine-heading">Engine</h2>
        <dl>
          <div className="row">
            <dt>Version (from WebAssembly)</dt>
            <dd aria-live="polite">
              {engine.status === "loading" && "Loading…"}
              {engine.status === "done" && <code>{engine.value}</code>}
              {engine.status === "error" && <span className="error">Failed: {engine.error}</span>}
            </dd>
          </div>
        </dl>
      </section>

      <section aria-labelledby="env-heading">
        <h2 id="env-heading">Environment</h2>
        <dl>
          <Flag label="WebGPU" value={capabilities.webgpu} />
          <Flag label="Cross-origin isolated" value={capabilities.crossOriginIsolated} />
          <Flag label="WebAssembly SIMD" value={capabilities.simd} />
          <Flag label="WebAssembly threads" value={capabilities.threads} />
        </dl>
      </section>

      <section aria-labelledby="gpu-heading">
        <h2 id="gpu-heading">WebGPU adapter</h2>
        <div aria-live="polite">
          {adapter.status === "loading" && <p>Requesting adapter…</p>}
          {adapter.status === "error" && <p className="error">Failed: {adapter.error}</p>}
          {adapter.status === "done" &&
            (adapter.value === null ? (
              <p>No WebGPU adapter available. Models will run on the CPU.</p>
            ) : (
              <AdapterDetails adapter={adapter.value} />
            ))}
        </div>
      </section>

      <section aria-labelledby="models-heading">
        <h2 id="models-heading">Models</h2>
        <table>
          <caption>Model families on the roadmap</caption>
          <thead>
            <tr>
              <th scope="col">Family</th>
              <th scope="col">Modality</th>
              <th scope="col">Example checkpoint</th>
              <th scope="col">Status</th>
            </tr>
          </thead>
          <tbody>
            {MODEL_FAMILIES.map((family) => (
              <tr key={family.name}>
                <th scope="row">{family.name}</th>
                <td>{family.modality}</td>
                <td>
                  {family.exampleRepo === undefined ? (
                    "To be announced"
                  ) : (
                    <a href={`https://huggingface.co/${family.exampleRepo}`}>
                      {family.exampleRepo}
                    </a>
                  )}
                </td>
                <td>{family.status === "supported" ? "Supported" : "Planned"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <footer>
        <a href="https://github.com/maxgfr/webslm">Source on GitHub</a> · MIT License
      </footer>
    </main>
  );
}

function Flag({ label, value }: { readonly label: string; readonly value: boolean }) {
  return (
    <div className="row">
      <dt>{label}</dt>
      <dd className={value ? "yes" : "no"}>{value ? "Yes" : "No"}</dd>
    </div>
  );
}

function AdapterDetails({ adapter }: { readonly adapter: WebGpuAdapterSummary }) {
  const rows: [string, string][] = [
    ["Vendor", adapter.vendor],
    ["Architecture", adapter.architecture],
    ["Device", adapter.device],
    ["Description", adapter.description],
    ["shader-f16", adapter.shaderF16 ? "Yes" : "No"],
    ["Max storage binding", formatBytes(adapter.maxStorageBufferBindingSize)],
  ];
  return (
    <dl>
      {rows.map(([label, value]) => (
        <div key={label} className="row">
          <dt>{label}</dt>
          <dd>{value === "" ? "Not reported" : value}</dd>
        </div>
      ))}
    </dl>
  );
}

function formatBytes(bytes: number): string {
  const mib = bytes / (1024 * 1024);
  return mib >= 1024 ? `${(mib / 1024).toFixed(1)} GiB` : `${mib.toFixed(0)} MiB`;
}
