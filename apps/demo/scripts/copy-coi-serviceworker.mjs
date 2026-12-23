// Vendors coi-serviceworker into public/ so it is served from the site root.
//
// GitHub Pages cannot send COOP/COEP headers; this service worker adds them,
// which makes the page cross-origin isolated (SharedArrayBuffer, wasm threads).

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const source = join(
  dirname(require.resolve("coi-serviceworker/package.json")),
  "coi-serviceworker.min.js",
);
const publicDir = fileURLToPath(new URL("../public/", import.meta.url));

// move.html talks to a window it opens at the site's old address. The headers would cut the link
// between the two, so its requests stop here and go to the network as usual. The file also runs in
// the page, where it registers itself: the listener is for the worker only.
const guard = `if (typeof window === "undefined") {
  self.addEventListener("fetch", (event) => {
    if (new URL(event.request.url).pathname === "/move.html") event.stopImmediatePropagation();
  });
}
`;

mkdirSync(publicDir, { recursive: true });
writeFileSync(join(publicDir, "coi-serviceworker.min.js"), guard + readFileSync(source, "utf8"));
