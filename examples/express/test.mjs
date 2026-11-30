import { fileURLToPath } from "node:url";

import { sseServerTests } from "../shared/sse-server-test.mjs";

sseServerTests({ cwd: fileURLToPath(new URL(".", import.meta.url)), entry: "server.ts" });
