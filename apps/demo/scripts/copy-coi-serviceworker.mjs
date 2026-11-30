// Vendors coi-serviceworker into public/ so it is served from the site root.
//
// GitHub Pages cannot send COOP/COEP headers; this service worker adds them,
// which makes the page cross-origin isolated (SharedArrayBuffer, wasm threads).

import { copyFileSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const source = join(
  dirname(require.resolve("coi-serviceworker/package.json")),
  "coi-serviceworker.min.js",
);
const publicDir = fileURLToPath(new URL("../public/", import.meta.url));

mkdirSync(publicDir, { recursive: true });
copyFileSync(source, join(publicDir, "coi-serviceworker.min.js"));
