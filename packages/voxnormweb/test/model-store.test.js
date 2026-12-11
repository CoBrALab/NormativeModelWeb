// ModelStore against a real nmzarr 0.3 store on disk, through the local-folder
// adapter (a fake directory handle backed by node:fs). Skipped unless
// NMZARR_STORE points at a store, e.g.
//   NMZARR_STORE=/scratch/parent41/voxel_nm/Analyses/norm_models_BLR_synthseg/results/models_v03.zarr
import assert from "node:assert/strict";
import test from "node:test";
import { openModelStore } from "../src/model-store/index.js";
import { applyLevels } from "../src/model-store/design.js";
import { directoryStore } from "../src/model-store/directory-store.js";
import { createScorer } from "../src/predictor/kernel.js";
import { caseHasTissue, caseSubject, FIXTURE_MARKERS, fixturesAvailable, loadFixture } from "./fixtures.js";
import { folderDirectory } from "../src/node.js";

const notFound = () => Object.assign(new Error("not found"), { name: "NotFoundError" });

const STORE = process.env.NMZARR_STORE;
const skip = STORE ? false : "set NMZARR_STORE to run against a real store";
const skipParity = skip || (fixturesAvailable() ? false : "no local fixtures (run validation/make_fixtures.py)");

test("opens the store and exposes template space", { skip }, async () => {
  const store = await openModelStore({ kind: "directory", handle: folderDirectory(STORE) });
  assert.deepEqual([...store.markers].sort(), [...FIXTURE_MARKERS].sort());
  assert.deepEqual(store.grid.shape, [97, 115, 97]);
  assert.equal(store.grid.nVox, 304327);
  // NIfTI (nibabel) axis order, unlike the 0.1 stores (MINC order).
  assert.deepEqual([...store.grid.affine], [2, 0, 0, -96, 0, 2, 0, -132, 0, 0, 2, -78, 0, 0, 0, 1]);
});

test("the UK Biobank models are applied at Scanner=cheadle, Sequence=UKB", { skip, timeout: 120000 }, async () => {
  const store = await openModelStore({ kind: "directory", handle: folderDirectory(STORE) });
  const model = await store.loadMarker("FA");
  assert.deepEqual(applyLevels(model.beLevelColumns, model.levelTotals, "0"), { Sex: "0", Scanner: "cheadle", Sequence: "UKB" });
});

for (const marker of FIXTURE_MARKERS) {
  test(`${marker}: rows streamed from the store reproduce the PCNtoolkit fixtures`, { skip: skipParity, timeout: 300000 }, async () => {
    const store = await openModelStore({ kind: "directory", handle: folderDirectory(STORE) });
    const model = await store.loadMarker(marker);
    assert.equal(model.nVox, store.grid.nVox);
    const fixture = loadFixture(marker);
    const byVoxel = new Map(fixture.voxels.map((r) => [r.voxel, r]));
    const unmodelled = new Set(fixture.unmodelled_voxels);
    let worst = 0;
    let checked = 0;
    const fractions = [];
    for await (const block of model.blocks({ onProgress: (f) => fractions.push(f) })) {
      for (let v = block.start; v < block.stop; v++) {
        if (unmodelled.has(v)) assert.equal(block.hasModel[v - block.start], 0);
        const record = byVoxel.get(v);
        if (!record) continue;
        const b = v - block.start;
        assert.equal(block.hasModel[b], 1);
        assert.deepEqual([...block.m.subarray(b * model.D, (b + 1) * model.D)], record.params.m);
        for (const c of record.cases.filter((k) => k.z !== null && caseHasTissue(k))) {
          const y = new Float64Array(model.nVox);
          y[v] = c.y;
          const subject = caseSubject(c);
          const tissue = Object.fromEntries(Object.entries(subject.tissue).map(([name, [p]]) => [name, new Float64Array(model.nVox).fill(p)]));
          const scorer = createScorer(model, { ...subject, tissue }, y);
          scorer.score(block, v, v + 1);
          assert.equal(scorer.result().valid[v], 1);
          worst = Math.max(worst, Math.abs(scorer.result().z[v] - c.z));
          checked++;
        }
      }
    }
    assert.ok(fractions.length > 9 && fractions.at(-1) === 1);
    assert.ok(checked > 500 && worst < 1e-6, `max |Δz| ${worst} over ${checked} cases`);
  });
}

test("a folder that is not a model store is rejected clearly", async () => {
  const empty = { name: "empty", getDirectoryHandle: async () => { throw notFound(); }, getFileHandle: async () => { throw notFound(); } };
  await assert.rejects(openModelStore({ kind: "directory", handle: empty }), /empty is not a readable model store/);
});

test("directory store reads suffix and offset ranges", { skip }, async () => {
  const store = directoryStore(folderDirectory(STORE));
  const whole = await store.get("/zarr.json");
  const tail = await store.getRange("/zarr.json", { suffixLength: 10 });
  const middle = await store.getRange("/zarr.json", { offset: 5, length: 7 });
  assert.deepEqual(tail, whole.subarray(whole.length - 10));
  assert.deepEqual(middle, whole.subarray(5, 12));
  assert.equal(await store.get("/no/such/key"), undefined);
});
