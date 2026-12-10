// Stages the raw pipeline's runtime files that workers load by URL in public/ (gitignored):
//   n4/             the ANTs N4 Emscripten module (Vite cannot bundle its pthread glue)
//   shoreline-wasm/ shoreline's two builds (packages/shoreline/wasm, from its build:wasm)
//   bet/            BET's WebAssembly
//   templates/      the UK Biobank templates, from NM_UKB_TEMPLATES when it is set; otherwise
//                   the user chooses the template folder in the app
import { access, cp, mkdir, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

// Each package's folder through module resolution, so the script works here and upstream.
const require = createRequire(import.meta.url);
const beside = (specifier, path) => new URL(path, pathToFileURL(require.resolve(specifier)));
const target = new URL("../public/", import.meta.url);
const exists = (url) => access(url).then(() => true, () => false);

async function stage(name, source, files) {
  const dir = new URL(`${name}/`, target);
  await rm(dir, { recursive: true, force: true });
  await mkdir(dir, { recursive: true });
  if (files) for (const file of files) await cp(new URL(file, source), new URL(file, dir));
  else await cp(source, dir, { recursive: true });
}

await stage("n4", beside("@neurodesk/n4/module", "./"), ["n4-bias.mjs", "n4-bias.wasm"]);
await stage("bet", beside("@neurodesk/brain-extraction/bet", "../wasm/"), ["bet.wasm", "LICENSE"]);
const shoreline = beside("@neurodesk/shoreline", "../wasm/");
if (await exists(shoreline)) await stage("shoreline-wasm", shoreline);
else console.warn("copy-runtime: packages/shoreline/wasm is missing (run its build:wasm); raw runs will fail at eddy correction.");
const templates = process.env.NM_UKB_TEMPLATES;
if (templates) {
  const source = new URL(`file://${templates.replace(/\/?$/, "/")}`);
  await stage("templates", source, ["UKB_template_T1.nii.gz", "UKB_template_FA.nii.gz", "UKB_template_T1_2mm.nii.gz", "UKB_template_mask.nii.gz"]);
}
