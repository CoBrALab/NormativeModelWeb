#!/usr/bin/env node
// Runs the raw pipeline on one BIDS session in Node and writes every map and intermediate:
//   node validation/raw-pipeline/run.mjs <bids session dir> <output dir> [reverse|syn|none]
// Templates come from NM_UKB_TEMPLATES (default: nm_pipeline's templates/UKB next to this repository). The session's
// *_dir-XX_dwi is the series; a second direction, when present, is the reverse-PE image.
// UK Biobank-derived templates and subject data: outputs stay local, never committed.
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { runRawPipeline, writeNifti } from "../../src/pipeline/index.js";
import { nodeTools } from "./node-tools.mjs";

const [session, output, correctionArg] = process.argv.slice(2);
if (!session || !output) {
  console.error("usage: run.mjs <bids session dir> <output dir> [reverse|syn|none]");
  process.exit(2);
}
const templatesDir = process.env.NM_UKB_TEMPLATES ?? fileURLToPath(new URL("../../../../../nm_pipeline/templates/UKB", import.meta.url));

const fail = (message) => {
  console.error(`run.mjs: ${message}`);
  process.exit(1);
};
const list = (dir) => readdir(join(session, dir)).catch(() => fail(`${join(session, dir)} cannot be read.`));
const anat = await list("anat");
const dwiFiles = await list("dwi");
const t1Name = anat.find((n) => /_T1w\.nii(\.gz)?$/.test(n));
if (!t1Name) fail(`no *_T1w.nii[.gz] in ${join(session, "anat")}.`);
const series = dwiFiles.filter((n) => /_dwi\.nii(\.gz)?$/.test(n)).map((n) => n.replace(/\.nii(\.gz)?$/, ""));
if (!series.length) fail(`no *_dwi.nii[.gz] in ${join(session, "dwi")}.`);
// The main series is the one with more volumes (its bval lists more values).
const counts = await Promise.all(series.map(async (s) => (await readFile(join(session, "dwi", `${s}.bval`), "utf8")).trim().split(/\s+/).length));
const order = series.map((s, i) => [s, counts[i]]).sort((a, b) => b[1] - a[1]).map(([s]) => s);
const [main, reverse] = order;
const sidecar = JSON.parse(await readFile(join(session, "dwi", `${main}.json`), "utf8"));
const correction = correctionArg ?? (reverse ? "reverse" : "syn");
const read = (name) => readFile(join(session, "dwi", name));
const ext = (stem) => dwiFiles.find((n) => n.startsWith(`${stem}.nii`));

const inputs = {
  t1: await readFile(join(session, "anat", t1Name)),
  dwi: await read(ext(main)),
  bval: await readFile(join(session, "dwi", `${main}.bval`), "utf8"),
  bvec: await readFile(join(session, "dwi", `${main}.bvec`), "utf8"),
  phaseEncodingDirection: sidecar.PhaseEncodingDirection,
  totalReadoutTime: sidecar.TotalReadoutTime,
  correction,
  ...(reverse && correction === "reverse" ? { reverseB0: await read(ext(reverse)), reverseBval: await readFile(join(session, "dwi", `${reverse}.bval`), "utf8") } : {}),
};
const templates = {
  t1: await readFile(join(templatesDir, "UKB_template_T1.nii.gz")),
  fa: await readFile(join(templatesDir, "UKB_template_FA.nii.gz")),
  t1_2mm: await readFile(join(templatesDir, "UKB_template_T1_2mm.nii.gz")),
  mask: await readFile(join(templatesDir, "UKB_template_mask.nii.gz")),
};

await mkdir(join(output, "intermediate"), { recursive: true });
const log = [];
const say = (line) => {
  log.push(line);
  console.log(line);
};
say(`main ${main}; reverse ${reverse ?? "none"}; correction ${correction}; PE ${inputs.phaseEncodingDirection}; readout ${inputs.totalReadoutTime}`);
const tools = await nodeTools({ threads: Number(process.env.THREADS) || undefined, onLog: () => {} });
const started = performance.now();
const result = await runRawPipeline({
  inputs,
  templates,
  tools,
  onStep: (id, state, seconds) => say(`${new Date().toISOString()} ${id} ${state}${seconds !== undefined ? ` ${seconds.toFixed(1)} s` : ""}`),
  onLog: say,
});
const total = (performance.now() - started) / 1000;

const save = (path, volume) => writeFile(path, gzipSync(writeNifti(volume)));
for (const [name, volume] of Object.entries(result.maps)) await save(join(output, `maps_UKB_${name}.nii.gz`), volume);
for (const [name, value] of Object.entries(result.intermediate)) {
  if (typeof value === "string") await writeFile(join(output, "intermediate", `${name}.mat`), value);
  else if (value instanceof Uint8Array) await writeFile(join(output, "intermediate", `${name}.nii.gz`), gzipSync(value));
  else await save(join(output, "intermediate", `${name}.nii.gz`), value);
}
await writeFile(join(output, "shoreline.log"), result.shorelineLog);
await writeFile(join(output, "run.json"), `${JSON.stringify({ session, main, reverse: reverse ?? null, correction, plan: result.plan, timings: result.timings, totalSeconds: total, log }, null, 2)}\n`);
say(`done in ${(total / 60).toFixed(1)} min`);
