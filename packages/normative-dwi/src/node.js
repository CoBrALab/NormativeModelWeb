// Node side of the command line: a model store in a local folder, maps and
// z-maps as files. Scoring itself is the web app's (score.js).
import { existsSync, openAsBlob, statSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, rmdir, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { guessRole, isMarker, levelsText, outsideFileName, parseMarker, zmapFileName } from "./config.js";
import { FIELD_OF_VIEW, MARKERS, sexLevel, TISSUE_COVARIATES } from "./model.js";
import { applyLevels } from "./model-store/design.js";
import { directoryStore } from "./model-store/directory-store.js";
import { openModelStore } from "./model-store/index.js";
import { zmapCpu } from "./predictor/kernel.js";
import { scoreMap, tissueOnGrid } from "./score.js";
import { gridMapping, loadSubjectMap } from "./subject-image/index.js";
import { syntheticMap, syntheticModel, syntheticParams, syntheticTissue, writeSyntheticStore } from "./synthetic-store.js";

const notFound = () => Object.assign(new Error("not found"), { name: "NotFoundError" });

/** A DirectoryLike (the File System Access API subset the store reader uses) over a local folder. */
export function folderDirectory(path, name = basename(path)) {
  return {
    name,
    async getDirectoryHandle(child) {
      const sub = join(path, child);
      if (!statSync(sub, { throwIfNoEntry: false })?.isDirectory()) throw notFound();
      return folderDirectory(sub);
    },
    async getFileHandle(child) {
      const file = join(path, child);
      if (!statSync(file, { throwIfNoEntry: false })?.isFile()) throw notFound();
      return { getFile: () => openAsBlob(file) };
    },
  };
}

/** Open the nmzarr model store in a local folder. */
export async function openFolderStore(path) {
  if (!statSync(path, { throwIfNoEntry: false })?.isDirectory()) throw new Error(`${path}: not a folder (--store takes a model store folder)`);
  return openModelStore({ kind: "store", store: directoryStore(folderDirectory(resolve(path))), label: path });
}

/**
 * The marker of each map: from `markers` (keyed by the path as given, or its
 * file name; a marker or one of its aliases, as in file names), else from the
 * file name, which must name one marker and no tissue probability.
 */
export function mapMarkers(maps, markers = {}) {
  const chosen = maps.map((path) => {
    const named = markers[path] ?? markers[basename(path)];
    if (named !== undefined && !parseMarker(named)) throw new Error(`${path}: ${named} is not a marker (${MARKERS.join(", ")}, or NDI, FWF, FISO, ODI)`);
    const guessed = named === undefined ? guessRole(basename(path)) : null;
    const marker = named !== undefined ? parseMarker(named) : guessed && isMarker(guessed) ? guessed : null;
    if (!marker) throw new Error(`${path}: the file name names no single marker; add --marker ${basename(path)}=<${MARKERS.join("|")}>`);
    return { path, marker };
  });
  for (const marker of MARKERS) {
    const same = chosen.filter((map) => map.marker === marker);
    if (same.length > 1) throw new Error(`Two maps for ${marker}: ${same.map((map) => map.path).join(", ")}`);
  }
  for (const key of Object.keys(markers)) {
    if (!maps.some((path) => path === key || basename(path) === key)) throw new Error(`--marker ${key}: no such map among the inputs`);
  }
  return chosen;
}

/**
 * Score each map against the store and write OUTPUT/<MARKER>_zscore.nii.gz and
 * OUTPUT/<MARKER>_outside_range.nii.gz. `tissue` names the probCSF and probWM
 * maps, the models' tissue covariates. Every input is checked (marker, store,
 * grid, existing outputs) before any is scored, and the files are written only
 * once every map is scored: a run that fails leaves nothing behind. An
 * existing file is never overwritten.
 */
export async function scoreFiles({ store: storePath, maps, markers, tissue, covariates, output, onStatus = () => {} }) {
  if (!maps.length) throw new Error("Give at least one map");
  if (!tissue?.probCSF || !tissue?.probWM) throw new Error("Give the probCSF and probWM maps");
  const chosen = mapMarkers(maps, markers);
  for (const { path, marker } of chosen) {
    const needed = FIELD_OF_VIEW[marker];
    if (needed && !chosen.some((other) => other.marker === needed)) throw new Error(`${path}: ${marker} needs the ${needed} map of the same session too: it is scored only where ${needed} is not 0`);
  }
  const store = await openFolderStore(storePath);
  onStatus(`Model store ${store.label}: ${store.family}, ${store.markers.join(", ")}, ${store.grid.nVox} voxels`);
  const tissueMaps = {};
  for (const name of TISSUE_COVARIATES) tissueMaps[name] = await loadSubjectMap(basename(tissue[name]), await readFile(tissue[name]));
  const tissueValues = tissueOnGrid(store.grid, tissueMaps);
  const inputs = [];
  for (const { path, marker } of chosen) {
    if (!store.markers.includes(marker)) throw new Error(`${path}: the store has no ${marker} models`);
    const map = await loadSubjectMap(basename(path), await readFile(path));
    gridMapping(map, store.grid);
    inputs.push({ path, marker, map, out: join(output, zmapFileName(marker)), outside: join(output, outsideFileName(marker)) });
  }
  const existing = inputs.flatMap((input) => [input.out, input.outside]).filter((path) => existsSync(path));
  if (existing.length) throw new Error(`Not overwriting ${existing.join(", ")}`);

  const scored = [];
  for (const { path, marker, map, out, outside } of inputs) {
    const fieldOfView = inputs.find((input) => input.marker === FIELD_OF_VIEW[marker])?.map;
    const result = await scoreMap({ store, map, marker, covariates, tissue: tissueValues, fieldOfView, onStatus });
    onStatus(`${marker}: ${result.scored} voxels scored at ${levelsText(result.levels)}`);
    for (const notice of result.notices) onStatus(`${marker}: ${notice}`);
    scored.push({ input: path, marker, output: out, outside, scored: result.scored, levels: result.levels, counts: result.counts, nifti: result.nifti, outsideNifti: result.outsideNifti });
  }
  await writeAll(output, scored.flatMap((file) => [{ output: file.output, bytes: file.nifti }, { output: file.outside, bytes: file.outsideNifti }]));
  return { store: store.label, family: store.family, covariates, files: scored.map(({ nifti, outsideNifti, ...file }) => file) };
}

/** Write every z-map or none: "wx" refuses an existing path (or a link) at write time, and a failure removes what this run wrote. */
async function writeAll(output, files) {
  const created = await mkdir(output, { recursive: true });
  const written = [];
  try {
    for (const file of files) {
      await writeFile(file.output, file.bytes, { flag: "wx" }).catch((error) => {
        throw error.code === "EEXIST" ? new Error(`Not overwriting ${file.output}`) : error;
      });
      written.push(file.output);
    }
  } catch (error) {
    await Promise.all(written.map((path) => rm(path, { force: true })));
    // The folders this run created, innermost first; rmdir leaves any that something else wrote into.
    if (created) {
      for (let dir = resolve(output); dir.startsWith(resolve(created)); dir = dirname(dir)) if (!(await rmdir(dir).then(() => true, () => false))) break;
    }
    throw error;
  }
}

/** Score a generated store and map in a temporary folder and check the written z-map against the float64 kernel. */
export async function checkInstallation() {
  const folder = await mkdtemp(join(tmpdir(), "normative-dwi-check-"));
  try {
    const model = syntheticModel({ markers: ["FA"] });
    await writeSyntheticStore(join(folder, "store"), model);
    const { bytes, y } = syntheticMap(model, "FA");
    const tissue = syntheticTissue(model);
    await writeFile(join(folder, "sub-01_FA.nii"), bytes);
    for (const name of ["probCSF", "probWM"]) await writeFile(join(folder, `sub-01_${name}.nii`), tissue[name].bytes);
    const covariates = { age: 66, sex: "female" };
    const { files } = await scoreFiles({
      store: join(folder, "store"),
      maps: [join(folder, "sub-01_FA.nii")],
      tissue: { probCSF: join(folder, "sub-01_probCSF.nii"), probWM: join(folder, "sub-01_probWM.nii") },
      covariates,
      output: join(folder, "out"),
    });
    const written = await loadSubjectMap("out", await readFile(files[0].output));
    const params = syntheticParams(model, "FA");
    const levels = applyLevels(params.beLevelColumns, params.levelTotals, sexLevel(covariates.sex));
    const expected = await zmapCpu(params, { age: covariates.age, levels, tissue: { probCSF: tissue.probCSF.p, probWM: tissue.probWM.p } }, y);
    const mapping = gridMapping(written, { ...model, affine: Float64Array.from(model.affine) });
    let mismatched = 0;
    for (let v = 0; v < model.nVox; v++) if (written.data[mapping[v]] !== (expected.valid[v] ? Math.fround(expected.z[v]) : 0)) mismatched++;
    if (mismatched || !files[0].scored) throw new Error(`self-check failed: ${mismatched} of ${model.nVox} voxels differ from the float64 kernel`);
    return { ok: true, node: process.version, voxels: model.nVox, scored: files[0].scored };
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
}
