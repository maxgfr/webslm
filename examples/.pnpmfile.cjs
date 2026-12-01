// Install hook of the examples workspace: gives the packed webslm
// (.tarballs/webslm.tgz) the platform packages of the native engine as
// optional dependencies, as the published package has them, but pointing at
// the tarballs scripts/pack.mjs packed from local builds
// (.tarballs/native/<platform>.tgz), never at the registry. Without any, the
// examples run on WebAssembly.

const { existsSync, readdirSync } = require("node:fs");
const { join } = require("node:path");

const native = join(__dirname, ".tarballs", "native");

function readPackage(pkg) {
  if (pkg.name !== "webslm" || !existsSync(native)) return pkg;
  const tarballs = readdirSync(native).filter((file) => file.endsWith(".tgz"));
  if (tarballs.length === 0) return pkg;
  pkg.optionalDependencies = { ...pkg.optionalDependencies };
  for (const file of tarballs) {
    const platform = file.slice(0, -".tgz".length);
    pkg.optionalDependencies[`@webslm/native-${platform}`] = `file:${join(native, file)}`;
  }
  return pkg;
}

module.exports = { hooks: { readPackage } };
