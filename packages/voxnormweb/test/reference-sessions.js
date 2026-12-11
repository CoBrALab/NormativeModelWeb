// Tier-1 reference sessions: nm_pipeline's own apply-ukb z-maps for single
// sessions, written by validation/applyukb_reference.sh into VOXNORMWEB_E2E_DIR:
//   <dir>/<id>_<tp>/demographics.tsv   one row: id, timepoint, age, sex, ...
//   <dir>/<id>_<tp>/session/anat/maps_ukb_space/   step 1's maps, the inputs
//   <dir>/<id>_<tp>/session/maps_deviations/nm_zscore_<M>_UKB.nii.gz
//
// UK Biobank-derived data: local only, never committed.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { FIELD_OF_VIEW, MARKERS, TISSUE_COVARIATES } from "../src/model.js";
import { loadSubjectMap } from "../src/subject-image/index.js";
import { makeNifti } from "./nifti.js";

const STUBS = { FA: "dti_FA", MD: "dti_MD", ICVF: "noddi_ICVF", ISOVF: "noddi_ISOVF", OD: "noddi_OD", probCSF: "probCSF", probWM: "probWM" };
/** n02 clips z to ±Z_CLIP before writing. */
const Z_CLIP = 100;
const SEXES = { f: "female", female: "female", 0: "female", m: "male", male: "male", 1: "male" };

const readTsv = (path) => readFileSync(path, "utf8").trim().split("\n").map((line) => line.split("\t"));

/** Sessions in `dir` with at least one reference z-map, sorted by folder name. */
export function referenceSessions(dir) {
  return readdirSync(dir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && existsSync(join(dir, entry.name, "demographics.tsv")))
    .map((entry) => session(join(dir, entry.name)))
    .filter((s) => s.markers.length > 0)
    .sort((a, b) => (a.folder < b.folder ? -1 : 1));
}

/** The markers, plus the maps that bound their field of view (FA for ISOVF). */
const withFieldOfView = (markers) => MARKERS.filter((m) => markers.includes(m) || markers.some((other) => FIELD_OF_VIEW[other] === m));

function session(folder) {
  const [header, row] = readTsv(join(folder, "demographics.tsv"));
  const field = (name) => row[header.indexOf(name)];
  const [[id, tp]] = readTsv(join(folder, "manifest.tsv"));
  const sessionDir = join(folder, "session");
  const sex = SEXES[field("sex").trim().toLowerCase()];
  if (!sex) throw new Error(`${folder}: unknown sex ${field("sex")}`);
  const reference = (marker) => join(sessionDir, "maps_deviations", `nm_zscore_${marker}_UKB.nii.gz`);
  const input = (name) => join(sessionDir, "anat", "maps_ukb_space", `maps_UKB_${STUBS[name]}.nii.gz`);
  const markers = MARKERS.filter((m) => existsSync(reference(m)));
  return {
    folder,
    id,
    tp,
    // The text n01 parsed, as decimal digits the command line accepts.
    age: Number(field("age")),
    ageText: field("age"),
    sex,
    markers,
    /** The maps to score: the markers, with FA when ISOVF is among them. */
    scored: withFieldOfView(markers),
    reference,

    /**
     * Step 1's maps as float32, as m03 reads them: `scored` and the tissue
     * probabilities. ISOVF is not masked here: the scoring under test does
     * that. Returns {name: map}.
     */
    async inputs() {
      const out = {};
      for (const name of [...this.scored, ...TISSUE_COVARIATES]) out[name] = await loadSubjectMap(input(name), readFileSync(input(name)));
      for (const map of Object.values(out)) map.data = Float64Array.from(Float32Array.from(map.data));
      return out;
    },

    /** inputs(), written as NIfTI files into `target`; returns {name: path}. */
    async writeInputs(target) {
      await mkdir(target, { recursive: true });
      const paths = {};
      for (const [name, map] of Object.entries(await this.inputs())) {
        const dims = map.header.dims.slice(1, 4);
        paths[name] = join(target, `${name}.nii`);
        await writeFile(paths[name], makeNifti(dims, map.header.affine, Float32Array.from(map.data)));
      }
      return paths;
    },

    /**
     * Compare a z-map (a loaded subject map) with the reference, after n02's
     * clip. `worst` is the largest |Δz| / max(1, |z|); `mismatched` counts
     * voxels scored (nonzero) on one side only.
     */
    async compare(marker, got) {
      const ref = await loadSubjectMap("reference", readFileSync(reference(marker)));
      if (ref.data.length !== got.data.length) throw new Error(`${marker}: ${got.data.length} voxels, the reference ${ref.data.length}`);
      let worst = 0;
      let mismatched = 0;
      let scored = 0;
      for (let i = 0; i < ref.data.length; i++) {
        const g = Math.max(-Z_CLIP, Math.min(Z_CLIP, got.data[i]));
        const r = ref.data[i];
        if ((r === 0) !== (g === 0)) mismatched++;
        if (r !== 0) scored++;
        worst = Math.max(worst, Math.abs(g - r) / Math.max(1, Math.abs(r)));
      }
      return { worst, mismatched, scored };
    },
  };
}
