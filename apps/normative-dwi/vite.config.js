import { createRequire } from "node:module";
import { neurodeskViteConfig } from "../../scripts/lib/vite-app-config.mjs";
import { mindgrabAssets, mindgrabFromAssetPath } from "../../scripts/lib/mindgrab-asset-path-plugin.mjs";

const require = createRequire(import.meta.url);
const runtimeRequire = createRequire(require.resolve("@neurodesk/runtime-support/mindgrab"));
const mindgrabPackage = runtimeRequire.resolve("@brainchop/core/package.json");

// One shared owner supplies the app path, dev shell, theme, and isolation policy.
export default neurodeskViteConfig({
  appId: "normative-dwi",
  // SyN-SDC's DWI brain mask is MindGrab on its CPU modules, so only they are staged (as apps/sdc).
  plugins: [mindgrabAssets({ packageJson: mindgrabPackage, models: ["mindgrab"], backends: ["cpu"] })],
  worker: { format: "es", plugins: () => [mindgrabFromAssetPath()] },
  build: { target: "esnext", outDir: "dist", assetsInlineLimit: 0 },
  optimizeDeps: { exclude: ["@brainchop/core", "onnxruntime-web"] },
});
