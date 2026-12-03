// Empty stand-in for @semantic-release/npm.
//
// semantic-release depends on @semantic-release/npm only to offer it as a
// default plugin when the configuration lists none. .releaserc.json lists its
// plugins and leaves this one out: the npm packages are published by
// scripts/release/publish-npm.mjs in the `npm` job of semantic-release.yml.
// The real package bundles a whole copy of the npm CLI (tar, glob, minimatch,
// pacote...), whose bundled dependencies npm `overrides` cannot patch, so it
// kept vulnerable versions in package-lock.json for code that never runs.
//
// Loading this module means a configuration now asks for the plugin: fail
// loudly instead of silently skipping npm publishing.
throw new Error(
  "@semantic-release/npm is replaced by an empty stub in scripts/release (see the overrides in its package.json). Remove the override before adding the plugin to .releaserc.json.",
);
