import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Route handlers run webslm in Node: it starts worker threads and reads its
  // WebAssembly files next to its own modules, so Node loads it from
  // node_modules instead of the server bundle.
  serverExternalPackages: ["webslm"],

  // Cross-origin isolation (SharedArrayBuffer): lets webslm run its
  // multithreaded WebAssembly build in the browser. Without these headers it
  // runs single-threaded. `require-corp` also blocks cross-origin images,
  // scripts and iframes that do not opt in (CORS or
  // Cross-Origin-Resource-Policy); scope `source` to the pages that run a
  // model if the rest of the site embeds such content.
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
        ],
      },
    ];
  },
};

export default nextConfig;
