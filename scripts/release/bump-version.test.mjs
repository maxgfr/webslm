// node --test scripts/release/*.test.mjs

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  bumpVersion,
  setLockVersions,
  setPinnedVersions,
  setWorkspaceVersion,
  VERSIONED_FILES,
  workspaceCrates,
} from "./bump-version.mjs";

const ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));
const read = (root, file) => readFileSync(join(root, file), "utf8");
const currentVersion = () => JSON.parse(read(ROOT, "packages/webslm/package.json")).version;

/** A copy of the versioned files and the crate manifests. */
function copyRepo() {
  const root = mkdtempSync(join(tmpdir(), "webslm-bump-"));
  const crates = [...workspaceCrateDirs(), ...UNRELEASED_CRATES];
  for (const file of [...VERSIONED_FILES, ...crates.map((dir) => `${dir}/Cargo.toml`)]) {
    mkdirSync(dirname(join(root, file)), { recursive: true });
    cpSync(join(ROOT, file), join(root, file));
  }
  return root;
}

/** Workspace members with a version of their own, which the bump leaves alone. */
const UNRELEASED_CRATES = ["examples/custom-architecture"];

function workspaceCrateDirs() {
  const crates = readdirSync(join(ROOT, "crates"), { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => `crates/${entry.name}`);
  return [...crates, "xtask"];
}

test("the release commit carries every file the bump changes", () => {
  const config = JSON.parse(read(ROOT, ".releaserc.json"));
  const git = config.plugins.find((plugin) => Array.isArray(plugin) && plugin[0] === "@semantic-release/git");
  assert.deepEqual([...git[1].assets].sort(), [...VERSIONED_FILES].sort());
});

test("the release is a draft until release.yml has attached every asset", () => {
  const config = JSON.parse(read(ROOT, ".releaserc.json"));
  const github = config.plugins.find((plugin) => Array.isArray(plugin) && plugin[0] === "@semantic-release/github");
  assert.equal(github[1].draftRelease, true);
  const workflow = read(ROOT, ".github/workflows/release.yml");
  const upload = workflow.indexOf('gh release upload "$TAG"');
  const publish = workflow.indexOf('gh release edit "$TAG" --draft=false');
  assert.ok(upload > 0 && publish > upload, "release.yml publishes the draft after the upload");
});

test("the Docker tags without a version go to the images of the latest release", () => {
  const workflow = read(ROOT, ".github/workflows/release.yml");
  const jobs = Object.fromEntries(workflow.split(/^ {2}(?=[\w-]+:$)/m).map((job) => [job.slice(0, job.indexOf(":")), job]));
  for (const name of ["docker", "docker-vulkan"]) {
    assert.match(jobs[name], /needs: \[build, release\]/, `${name} waits for the published release`);
    assert.doesNotMatch(jobs[name], /value=(latest|vulkan)\b/, `${name} moves no tag itself`);
  }
  const job = jobs["docker-latest"];
  assert.match(job, /needs: \[docker, docker-vulkan\]/);
  assert.match(job, /concurrency:\n {6}group: docker-latest\n {6}cancel-in-progress: false/);
  const script = job.match(/Point the tags at the latest release[\s\S]*?run: \|\n((?: {10}.*\n?)+)/)[1];
  /** What the run of v1.2.0 moves when `latest` is the latest release and `images` are pushed. */
  const move = (latest, images) => {
    const fakes = `gh() { echo ${latest}; }
docker() {
  if [ "$3" = inspect ]; then case " ${images.join(" ")} " in *" \${4##*:} "*) return 0;; *) return 1;; esac; fi
  echo "moved \${5##*:} to \${6##*:}"
}`;
    const run = spawnSync("bash", ["-e", "-o", "pipefail", "-c", `${fakes}\n${script}`], {
      env: { ...process.env, TAG: "v1.2.0", GITHUB_REPOSITORY: "Owner/Repo" },
      encoding: "utf8",
    });
    return { status: run.status, moved: run.stdout.split("\n").filter((line) => line.startsWith("moved")) };
  };
  const both = ["1.2.0", "1.2.0-vulkan"];
  assert.deepEqual(move("v1.2.0", both), { status: 0, moved: ["moved latest to 1.2.0", "moved vulkan to 1.2.0-vulkan"] });
  assert.deepEqual(move("v1.2.0", ["1.2.0"]), { status: 1, moved: ["moved latest to 1.2.0"] }, "a missing image fails the run");
  // The run of an older release ends, or is run again, after a newer one is out.
  assert.deepEqual(move("v1.10.0", both), { status: 0, moved: [] }, "the newer run moves the tags itself");
  assert.deepEqual(move("v1.10.0", [...both, "1.10.0"]), { status: 0, moved: ["moved latest to 1.10.0"] });
});

test("every workspace crate inherits the workspace version", () => {
  const crates = workspaceCrates(ROOT);
  assert.equal(crates.length, workspaceCrateDirs().length);
  assert.ok(crates.includes("webslm-wasm") && crates.includes("xtask"));
  assert.ok(!crates.includes("webslm-example-custom-architecture"));
});

test("bumps Cargo, npm, the peer range and the pinned docs, then back without a diff", () => {
  const root = copyRepo();
  try {
    const before = Object.fromEntries(VERSIONED_FILES.map((file) => [file, read(root, file)]));
    const changed = bumpVersion(root, "7.8.9");
    assert.deepEqual([...changed].sort(), [...VERSIONED_FILES].sort());

    assert.match(read(root, "Cargo.toml"), /\[workspace\.package\]\nversion = "7\.8\.9"\n/);
    const lock = read(root, "Cargo.lock");
    for (const name of workspaceCrates(root)) {
      assert.ok(lock.includes(`name = "${name}"\nversion = "7.8.9"\n`), name);
    }
    // Only the workspace crates' version lines move.
    const beforeLines = before["Cargo.lock"].split("\n");
    const afterLines = lock.split("\n");
    assert.equal(afterLines.length, beforeLines.length);
    const moved = afterLines.filter((line, i) => line !== beforeLines[i]);
    assert.deepEqual(new Set(moved), new Set(['version = "7.8.9"']));
    assert.equal(moved.length, workspaceCrates(root).length);

    const webslm = JSON.parse(read(root, "packages/webslm/package.json"));
    const react = JSON.parse(read(root, "packages/webslm-react/package.json"));
    assert.equal(webslm.version, "7.8.9");
    assert.equal(react.version, "7.8.9");
    assert.equal(react.peerDependencies.webslm, "^7.8.9");
    assert.equal(react.devDependencies.webslm, "workspace:^");

    assert.match(read(root, "examples/deno/main.ts"), /"npm:webslm@\^7\.8\.9"/);
    assert.match(read(root, "examples/cdn/index.html"), /webslm@7\.8\/dist\/index\.js/);
    assert.match(read(root, "packages/webslm/README.md"), /webslm@7\.8\.9\/dist\/index\.js/);

    bumpVersion(root, currentVersion());
    for (const file of VERSIONED_FILES) assert.equal(read(root, file), before[file], file);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("setting the current version changes nothing", () => {
  const root = copyRepo();
  try {
    assert.deepEqual(bumpVersion(root, currentVersion()), []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("only the [workspace.package] version moves in Cargo.toml", () => {
  const text = '[package]\nversion = "1.0.0"\n\n[workspace.package]\nedition = "2024"\nversion = "0.1.0"\n\n[dependencies]\nversion = "3"\n';
  assert.equal(
    setWorkspaceVersion(text, "0.2.0"),
    '[package]\nversion = "1.0.0"\n\n[workspace.package]\nedition = "2024"\nversion = "0.2.0"\n\n[dependencies]\nversion = "3"\n',
  );
});

test("registry packages with a workspace crate's name are left alone", () => {
  const lock =
    '[[package]]\nname = "core"\nversion = "0.1.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n\n' +
    '[[package]]\nname = "core"\nversion = "0.1.0"\ndependencies = []\n';
  assert.equal(
    setLockVersions(lock, ["core"], "0.2.0"),
    '[[package]]\nname = "core"\nversion = "0.1.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n\n' +
      '[[package]]\nname = "core"\nversion = "0.2.0"\ndependencies = []\n',
  );
  assert.throws(() => setLockVersions(lock, ["missing"], "0.2.0"), /expected one local entry for missing/);
});

test("pinned references keep their form", () => {
  const text = [
    "npm:webslm@^0.1.0",
    "`webslm@0.1.0`",
    "https://cdn.jsdelivr.net/npm/webslm@0.1/dist/index.js",
    "https://cdn.jsdelivr.net/npm/webslm@0.1.0/dist/index.js",
    "webslm-react@0.1.0 is not pinned here",
  ].join("\n");
  assert.equal(
    setPinnedVersions(text, "1.12.3"),
    [
      "npm:webslm@^1.12.3",
      "`webslm@1.12.3`",
      "https://cdn.jsdelivr.net/npm/webslm@1.12/dist/index.js",
      "https://cdn.jsdelivr.net/npm/webslm@1.12.3/dist/index.js",
      "webslm-react@0.1.0 is not pinned here",
    ].join("\n"),
  );
});

test("rejects a version that is not semver", () => {
  assert.throws(() => bumpVersion(ROOT, "v1.2.3"), /not a semantic version/);
});
