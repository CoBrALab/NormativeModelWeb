#!/usr/bin/env bash
# Wire this repo's app and package into the vendored neurodesk/webapps checkout
# so the upstream build, theme and audit scripts (which assume
# <repoRoot>/apps/<id>, <repoRoot>/packages/<id> and a registry entry) work
# unchanged. Idempotent.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
upstream="$root/vendor/webapps"

# If an older registry.patch is applied in vendor/webapps, reset tracked files
# and untracked changesets before updating the submodule and applying the
# current patch (leaves gitignored node_modules and built WASM intact).
if [ -e "$upstream/.git" ] && ! git -C "$upstream" apply --check -R "$root/upstream/registry.patch" 2>/dev/null; then
  echo "link-upstream: registry.patch not applied; resetting vendor/webapps (local edits there are discarded)" >&2
  git -C "$upstream" checkout -- .
  git -C "$upstream" clean -fd -- .changeset
fi
git -C "$root" submodule update --init vendor/webapps
# Already applied when the reverse applies; otherwise apply, and fail loudly on a conflict.
if ! git -C "$upstream" apply --check -R "$root/upstream/registry.patch" 2>/dev/null; then
  git -C "$upstream" apply "$root/upstream/registry.patch"
fi
# Install upstream first: its frozen lockfile must not see our apps or packages.
# Remove all symlinks in apps/ and packages/ so renamed/removed links do not stay behind.
for kind in apps packages; do
  for entry in "$upstream/$kind"/*; do
    if [ -L "$entry" ]; then
      rm -f "$entry"
    fi
  done
done
(cd "$upstream" && pnpm install --frozen-lockfile)
for dir in "$root"/apps/*/ "$root"/packages/*/; do
  kind="$(basename "$(dirname "$dir")")"
  id="$(basename "$dir")"
  ln -s "../../../$kind/$id" "$upstream/$kind/$id"
done
(cd "$root" && pnpm install)
