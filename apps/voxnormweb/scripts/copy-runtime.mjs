// Stages the raw pipeline's runtime files that workers load by URL in public/ (gitignored):
//   n4/             the ANTs N4 Emscripten module (Vite cannot bundle its pthread glue)
//   shoreline-wasm/ shoreline's two builds (packages/shoreline/wasm, gitignored upstream): built
//                   with its build:wasm when missing, which needs rustup with nightly-2025-11-15
//                   and wasm-pack (the Pages workflow installs them)
//   greedy-wasm/    greedy's threaded build (packages/greedy/wasm, gitignored upstream), built the
//                   same way when missing; with wasm-bindgen-rayon's worker helper beside it
//   bet/            BET's WebAssembly
import { access, cp, mkdir, rm } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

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
// Built only when missing, so machines without Rust can reuse a copy; raw mode cannot work without it.
const shoreline = beside("@neurodesk/shoreline", "../wasm/");
const outputs = ["single", "threads"].flatMap((build) => [`${build}/shoreline_wasm.js`, `${build}/shoreline_wasm_bg.wasm`]);
if (!(await Promise.all(outputs.map((file) => exists(new URL(file, shoreline))))).every(Boolean)) {
  execFileSync(process.execPath, [fileURLToPath(beside("@neurodesk/shoreline", "../scripts/build-wasm.mjs"))], { stdio: "inherit" });
}
await stage("shoreline-wasm", shoreline);
// Threads > 1 load greedy's threaded build by URL; one thread runs the bundled single-threaded build.
const greedy = beside("@neurodesk/greedy", "../wasm/");
if (!(await Promise.all(["greedy_rs_wasm.js", "greedy_rs_wasm_bg.wasm"].map((file) => exists(new URL(file, greedy))))).every(Boolean)) {
  execFileSync(process.execPath, [fileURLToPath(beside("@neurodesk/greedy", "../scripts/build-wasm.mjs"))], { stdio: "inherit" });
}
await stage("greedy-wasm", greedy);
