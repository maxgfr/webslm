#!/usr/bin/env node
// Publishes the platform packages of the native engine
// (`@webslm/native-<platform>`, packages/native/<platform>/) to npm with
// provenance, at the version the release set. Run by the `npm-native` job
// of semantic-release.yml once native.yml built every addon into
// packages/native/<platform>/webslm.<platform>.node.
//
// Trusted publishing (OIDC, npm >= 11.5.1) only works for a package that
// exists on npm and trusts semantic-release.yml: each platform package needs
// a one-time setup by a maintainer (see "Releases" in AGENTS.md). Every
// package that can be published is; the script then fails, naming the
// packages that could not be published and the commands that fix it. A
// version already on npm is skipped, so the job can be re-run.
//
// webslm keeps working without them: the package manager skips a missing
// optional dependency and webslm runs on WebAssembly.

import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { NATIVE_PACKAGES } from "./bump-version.mjs";

const ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));
export const REPOSITORY = "maxgfr/webslm";
export const WORKFLOW = "semantic-release.yml";

/** The command that lets semantic-release.yml publish `name` (once per package). */
export function trustCommand(name) {
  return `npm trust github ${name} --repo ${REPOSITORY} --file ${WORKFLOW} --allow-publish --yes`;
}

/**
 * The one-time commands that create `name` on npm (a 0.0.0 placeholder:
 * trusted publishing needs the package to exist) and let the release
 * workflow publish it.
 */
export function setupCommands(name) {
  return [
    `cd "$(mktemp -d)" && npm init -y > /dev/null`,
    `npm pkg set name=${name} version=0.0.0 description="Placeholder: published by the webslm release workflow"`,
    `npm publish --access public`,
    trustCommand(name),
  ];
}

function npmSucceeds(args) {
  try {
    return execFileSync("npm", args, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return undefined;
  }
}

function main() {
  const failed = [];
  for (const dir of NATIVE_PACKAGES) {
    const pkgDir = join(ROOT, dir);
    const { name, version, main: entry } = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));
    if (npmSucceeds(["view", `${name}@${version}`, "version"]) === version) {
      console.log(`${name}@${version} is already on npm`);
      continue;
    }
    if (!existsSync(join(pkgDir, entry))) {
      failed.push({ name, reason: `${dir}/${entry} is missing (the native.yml artifact was not downloaded)` });
      continue;
    }
    try {
      execFileSync("npm", ["publish", "--provenance", "--access", "public"], { cwd: pkgDir, stdio: "inherit" });
      console.log(`published ${name}@${version}`);
    } catch {
      const known = npmSucceeds(["view", name, "name"]) === name;
      failed.push({
        name,
        reason: known
          ? "npm refused the publish: the package must trust this workflow"
          : "the package does not exist on npm yet, so it cannot trust this workflow",
        commands: known ? [trustCommand(name)] : setupCommands(name),
      });
    }
  }
  if (failed.length === 0) return;
  console.error(`\n${failed.length} native package(s) were not published:`);
  for (const { name, reason, commands = [] } of failed) {
    console.error(`\n- ${name}: ${reason}`);
    if (commands.length > 0) {
      console.error("  run once, signed in to npm with an owner of the @webslm scope (2FA: add --otp=<code>):");
      for (const line of commands) console.error(`    ${line}`);
    }
  }
  console.error(
    "\nwebslm still installs and runs without them (on WebAssembly). Re-run this job afterwards: published versions are skipped.",
  );
  process.exit(1);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
