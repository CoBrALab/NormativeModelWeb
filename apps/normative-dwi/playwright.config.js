import { vitePreviewPlaywrightConfig } from "../../test-utils/playwright-vite-preview.mjs";

// Serve the BUILT output (skipped when CI provides it: NEURODESK_E2E_PREBUILT)
// so the shared preview headers and asset paths are exercised.
export default vitePreviewPlaywrightConfig({
  port: 4173,
  basePath: "/normative-dwi/",
  timeout: 600_000,
});
