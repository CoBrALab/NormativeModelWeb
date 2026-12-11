// Tier 1: whole-brain z-maps against nm_pipeline itself. For each session
// validation/applyukb_reference.sh scored with --mode apply against the UK
// Biobank store, the same template-space maps (step 1's, unmasked) go
// through scoreMap, and the z-maps must match n02's. Local data only; skipped
// unless both
//   NMZARR_STORE=<models_v03.zarr>  and  VOXNORMWEB_E2E_DIR=<applyukb_reference.sh OUT>
// are set. VOXNORMWEB_E2E_SESSIONS limits the number of sessions (default 3).
import assert from "node:assert/strict";
import test from "node:test";
import { gunzipSync } from "fflate";
import { openModelStore } from "../src/model-store/index.js";
import { scoreMap, tissueOnGrid } from "../src/score.js";
import { loadSubjectMap } from "../src/subject-image/index.js";
import { folderDirectory } from "../src/node.js";
import { referenceSessions } from "./reference-sessions.js";

for (const [oldName, newName] of [
  ["NORMATIVE_E2E_DIR", "VOXNORMWEB_E2E_DIR"],
  ["NORMATIVE_E2E_SESSIONS", "VOXNORMWEB_E2E_SESSIONS"],
]) {
  if (process.env[oldName] && !process.env[newName]) {
    throw new Error(`${oldName} was renamed to ${newName}; update your environment.`);
  }
}

const STORE = process.env.NMZARR_STORE;
const DIR = process.env.VOXNORMWEB_E2E_DIR;
const skip = STORE && DIR ? false : "set NMZARR_STORE and VOXNORMWEB_E2E_DIR";
const sessions = skip ? [] : referenceSessions(DIR).slice(0, Number(process.env.VOXNORMWEB_E2E_SESSIONS ?? 3));

test("reference sessions are present", { skip }, () => {
  assert.ok(sessions.length > 0, `no finished session in ${DIR}`);
});

for (const session of sessions) {
  test(`${session.id} ${session.tp}: z-maps match nm_pipeline apply-ukb`, { timeout: 900000 }, async (t) => {
    const store = await openModelStore({ kind: "directory", handle: folderDirectory(STORE) });
    const maps = await session.inputs();
    const tissue = tissueOnGrid(store.grid, maps);
    const covariates = { age: session.age, sex: session.sex };
    for (const marker of session.markers) {
      await t.test(marker, async () => {
        const result = await scoreMap({ store, map: maps[marker], marker, covariates, tissue, fieldOfView: maps.FA });
        assert.deepEqual(result.levels, { Sex: session.sex === "female" ? "0" : "1", Scanner: "cheadle", Sequence: "UKB" });
        const got = await loadSubjectMap("out", gunzipSync(result.nifti));
        const { worst, mismatched, scored } = await session.compare(marker, got);
        assert.equal(mismatched, 0, `${marker}: voxels scored by one side only`);
        assert.ok(scored > 200000, `${marker}: only ${scored} voxels scored`);
        // The reference and our output are both float32 files.
        assert.ok(worst < 1e-5, `${marker}: max relative |Δz| ${worst}`);
      });
    }
  });
}
