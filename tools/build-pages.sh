#!/usr/bin/env bash
# Build apps/normative-dwi/dist for GitHub Pages at
# https://cobralab.github.io/NormativeModelWeb/ (or any base path set in
# WEBAPPS_BASE_PATH). Leaves the upstreamed app sources untouched.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="${WEBAPPS_BASE_PATH:-/NormativeModelWeb/}"
dist="$root/apps/normative-dwi/dist"

(cd "$root" && WEBAPPS_BASE_PATH="$base" pnpm --filter normative-dwi build)

# Keep GitHub Pages from running Jekyll over the static output.
: > "$dist/.nojekyll"

# Point shell links at Neurodesk and this repository instead of ../ (which
# resolves to the org root on GitHub Pages) and the not-yet-upstreamed path.
node - "$dist/index.html" <<'EOF'
import { readFileSync, writeFileSync } from "node:fs";

const path = process.argv[2];
let html = readFileSync(path, "utf8");
for (const [from, to] of [
  ['data-more-apps-href="../"', 'data-more-apps-href="https://webapps.neurodesk.org/"'],
  [
    'data-source-href="https://github.com/neurodesk/webapps/tree/main/apps/normative-dwi"',
    'data-source-href="https://github.com/CoBrALab/NormativeModelWeb"',
  ],
]) {
  if (!html.includes(from)) throw new Error(`Expected ${from} in ${path}`);
  html = html.replace(from, to);
}
writeFileSync(path, html);
EOF

# Do not send self-hosted preview visits to Neurodesk's production GA4 property.
cat > "$dist/analytics.js" <<'EOF'
export function initAnalytics() {
  return Object.freeze({ enabled: false, reason: "self-hosted" });
}
EOF

echo "Built GitHub Pages bundle at $dist (base $base)"
