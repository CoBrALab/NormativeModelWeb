// The float64 kernel. Parity with PCNtoolkit (|Δz| < 1e-6) is checked against
// the committed, data-free reference on every run, and against the local
// fixtures from validation/make_fixtures.py (UK Biobank-derived, never
// committed) when they exist.
import assert from "node:assert/strict";
import test from "node:test";
import { covariateBit } from "../src/model.js";
import { applyLevels } from "../src/model-store/design.js";
import { bsplineBasis, choleskyLower, createScorer, levelColumns, zmapCpu } from "../src/predictor/kernel.js";
import { syntheticMap, syntheticModel, syntheticParams, syntheticTissue } from "../src/synthetic-store.js";
import { caseHasTissue, caseSubject, FIXTURE_MARKERS, fixtureModel, fixturesAvailable, loadFixture, loadReference } from "./fixtures.js";

const TOLERANCE = 1e-6;

/** Score every case of every voxel alone; returns the worst |Δz| and the case count. */
function checkCases(doc) {
  let worst = 0;
  let cases = 0;
  for (const record of doc.voxels) {
    const model = fixtureModel(doc, [record]);
    for (const c of record.cases) {
      const scorer = createScorer(model, caseSubject(c), [c.y]);
      scorer.score(model.block);
      const { z, valid, outside } = scorer.result();
      const label = `voxel ${record.voxel} ${JSON.stringify(c)}`;
      if (c.z === null || !caseHasTissue(c)) {
        assert.equal(valid[0], 0, label);
        continue;
      }
      assert.equal(valid[0], 1, label);
      const bits = c.clamped.reduce((sum, name) => sum | covariateBit(name), 0);
      assert.equal(outside[0], bits, label);
      worst = Math.max(worst, Math.abs(z[0] - c.z));
      cases++;
    }
  }
  return { worst, cases };
}

// Committed and data-free: the PCNtoolkit fork fitted these voxel models to
// simulated data, nm_pipeline's converter wrote them as store rows, and its
// numpy BLR scored the cases (validation/make_synthetic_reference.py).
test("z matches PCNtoolkit on its own fits to simulated data (committed reference)", () => {
  const reference = loadReference();
  const sets = new Set(reference.voxels.map((r) => r.covariates.join()));
  assert.equal(sets.size, 4, "every covariate set");
  assert.ok(new Set(reference.voxels.map((r) => r.params.be_map.join())).size > 3, "several level numberings");
  assert.ok(reference.voxels.some((r) => r.cases.some((c) => c.z === null)), "cases with no finite covariate");
  const { worst, cases } = checkCases(reference);
  assert.ok(cases >= 250 && worst < TOLERANCE, `max |Δz| ${worst} over ${cases} cases`);
});

const skip = fixturesAvailable() ? false : "no local fixtures (run validation/make_fixtures.py)";

for (const marker of FIXTURE_MARKERS) {
  test(`${marker}: z matches PCNtoolkit at every fixture case`, { skip }, () => {
    const { worst, cases } = checkCases(loadFixture(marker));
    assert.ok(worst < TOLERANCE, `max |Δz| ${worst} over ${cases} cases`);
  });
}

test("the subject's levels pick the right one-hot columns, and an unknown level is refused", () => {
  const model = fixtureModel(loadReference());
  const effects = levelColumns(model, { Sex: "1", Scanner: "reading", Sequence: "UKB" });
  assert.deepEqual(effects.map((e) => e.effect), ["Sex", "Scanner", "Sequence"]);
  assert.deepEqual(effects.map((e) => model.beLevelColumns[e.chosen]), ["Sex=1", "Scanner=reading", "Sequence=UKB"]);
  assert.throws(() => levelColumns(model, { Sex: "1", Scanner: "leeds", Sequence: "UKB" }), /no batch-effect level Scanner=leeds/);
  assert.throws(() => levelColumns(model, { Sex: "1", Sequence: "UKB" }), /No level given for batch effect Scanner/);
});

test("apply levels: the subject's sex, and each other effect's most common level", () => {
  const columns = ["Scanner=cheadle", "Scanner=newcastle", "Scanner=reading", "Sequence=UKB", "Sex=0", "Sex=1"];
  assert.deepEqual(applyLevels(columns, [900, 50, 900, 1, 0, 0], "1"), { Sex: "1", Scanner: "cheadle", Sequence: "UKB" });
  assert.deepEqual(applyLevels(columns, [10, 50, 20, 1, 0, 0], "0"), { Sex: "0", Scanner: "newcastle", Sequence: "UKB" });
  assert.throws(() => applyLevels(["Scanner=", ...columns.slice(1)], [10, 50, 20, 1, 0, 0], "0"), /level column Scanner= is not effect=level/);
});

test("a voxel trained without the subject's level is not scored", () => {
  const reference = loadReference();
  const record = structuredClone(reference.voxels[0]);
  record.params.be_map[reference.family.be_level_columns.indexOf("Scanner=reading")] = -1;
  const model = fixtureModel(reference, [record]);
  const c = record.cases[0];
  const scorer = createScorer(model, { ...caseSubject(c), levels: { Sex: c.sex, Scanner: "reading", Sequence: "UKB" } }, [c.y]);
  scorer.score(model.block);
  assert.equal(scorer.result().valid[0], 0);
  assert.equal(scorer.result().counts.unknownLevel, 1);
});

test("a store row whose weight count disagrees with its design is refused", () => {
  const reference = loadReference();
  const record = structuredClone(reference.voxels[0]);
  record.params.n_weights -= 1;
  const model = fixtureModel(reference, [record]);
  const c = record.cases.find((k) => k.z !== null);
  const scorer = createScorer(model, caseSubject(c), [c.y]);
  assert.throws(() => scorer.score(model.block), /the design has 25 weights and 4 variance weights, the store 24 and 4/);
});

test("a be_map that does not number an effect's levels one column each is refused", () => {
  const reference = loadReference();
  const columns = reference.family.be_level_columns;
  const c = reference.voxels[0].cases.find((k) => k.z !== null);
  const chosen = columns.indexOf(`Sex=${c.sex}`);
  const other = columns.indexOf(`Sex=${c.sex === "0" ? "1" : "0"}`);
  for (const bad of [(map) => (map[chosen] = 5), (map) => (map[chosen] = map[other])]) {
    const record = structuredClone(reference.voxels[0]);
    bad(record.params.be_map);
    const model = fixtureModel(reference, [record]);
    const scorer = createScorer(model, caseSubject(c), [c.y]);
    assert.throws(() => scorer.score(model.block), /be_map does not number the 2 Sex levels one column each/);
  }
});

test("a be_map whose other levels of an effect collide or leave its block is refused", () => {
  const reference = loadReference();
  const columns = reference.family.be_level_columns;
  const record0 = reference.voxels.find((r) => columns.filter((col, k) => col.startsWith("Scanner=") && r.params.be_map[k] >= 0).length === 3);
  assert.ok(record0, "a voxel trained at three scanners");
  const c = record0.cases.find((k) => k.z !== null);
  const scanners = columns.flatMap((col, k) => (col.startsWith("Scanner=") ? [k] : []));
  const others = scanners.filter((k) => k !== columns.indexOf(`Scanner=${c.scanner}`));
  for (const bad of [(map) => (map[others[0]] = map[others[1]]), (map) => (map[others[0]] = 3)]) {
    const record = structuredClone(record0);
    bad(record.params.be_map);
    const model = fixtureModel(reference, [record]);
    const scorer = createScorer(model, caseSubject(c), [c.y]);
    assert.throws(() => scorer.score(model.block), /be_map does not number the 3 Scanner levels one column each/);
  }
});

test("a store too small for the kernel's arrays is refused", () => {
  const reference = loadReference();
  const c = reference.voxels[0].cases[0];
  for (const [sizes, message] of [[{ nKnots: 7 }, /n_knots is 7, expected at least 8/], [{ nHyp: 6 }, /n_hyp is 6, expected at least 7 for 3 covariates/]]) {
    const model = { ...fixtureModel(reference, [reference.voxels[0]]), ...sizes };
    assert.throws(() => createScorer(model, caseSubject(c), [c.y]), message);
  }
});

test("Cholesky of a leading block equals Cholesky of that block alone", () => {
  // A 3×3 SPD matrix padded to 5×5 with an identity block, upper triangle row-major.
  const A = [[4, 2, 0.6], [2, 5, 1.5], [0.6, 1.5, 3]];
  const D = 5;
  const tri = [];
  for (let r = 0; r < D; r++) for (let c = r; c < D; c++) tri.push(r < 3 && c < 3 ? A[r][c] : r === c ? 1 : 0);
  const L = new Float64Array(9);
  choleskyLower(Float64Array.from(tri), 0, D, L, 3);
  for (let r = 0; r < 3; r++) for (let c = 0; c <= r; c++) {
    let s = 0;
    for (let k = 0; k < 3; k++) s += L[r * 3 + k] * L[c * 3 + k];
    assert.ok(Math.abs(s - A[r][c]) < 1e-12, `(${r},${c})`);
  }
});

const model = syntheticModel({ markers: ["FA"] });
const params = syntheticParams(model, "FA");
const tissue = syntheticTissue(model);
const subject = { age: 63, levels: applyLevels(params.beLevelColumns, params.levelTotals, "0"), tissue: { probCSF: tissue.probCSF.p, probWM: tissue.probWM.p } };

test("missing values and unmodelled voxels are not scored", async () => {
  const y = syntheticMap(model, "FA").y;
  // Values that are not numbers, at modelled voxels the map otherwise scores.
  const modelled = [...y.keys()].filter((v) => model.params.FA.hasModel[v] && y[v] !== 0);
  y[modelled[0]] = Number.NaN;
  y[modelled[1]] = Number.POSITIVE_INFINITY;
  y[modelled[2]] = Number.NEGATIVE_INFINITY;
  const { z, valid, counts } = await zmapCpu(params, subject, y);
  for (let v = 0; v < params.nVox; v++) {
    if (!model.params.FA.hasModel[v] || y[v] === 0 || !Number.isFinite(y[v])) assert.equal(valid[v], 0);
    if (!valid[v]) assert.equal(z[v], 0);
  }
  for (const v of modelled.slice(0, 3)) assert.equal(valid[v], 0, `y = ${y[v]}`);
  assert.ok(counts.scored > 0.5 * params.nVox);
  assert.ok(counts.missingCovariate > 0, "negative probabilities are missing");
  assert.ok(counts.clamped.probCSF > 0 && counts.clamped.probWM > 0, "zero probabilities are clamped");
});

test("a tissue probability with no finite log drops the voxel even if its model does not use it", async () => {
  const p = model.params.FA;
  const y = syntheticMap(model, "FA").y;
  const before = await zmapCpu(params, subject, y);
  const v = before.valid.findIndex((valid, i) => valid && !p.covUsed[i * 3 + 1] && !p.covUsed[i * 3 + 2]);
  assert.ok(v >= 0, "an age-only voxel");
  for (const name of ["probCSF", "probWM"]) {
    const probabilities = Float64Array.from(subject.tissue[name]);
    probabilities[v] = -0.01;
    const after = await zmapCpu(params, { ...subject, tissue: { ...subject.tissue, [name]: probabilities } }, y);
    assert.equal(after.valid[v], 0, name);
    assert.equal(after.counts.missingCovariate, before.counts.missingCovariate + 1, name);
  }
});

test("a value count that does not match the store is rejected", () => {
  assert.throws(() => createScorer(params, subject, [0.4]), new RegExp(`Expected ${params.nVox} values`));
});

test("a voxel whose precision is not positive definite is left unscored", async () => {
  const broken = syntheticModel({ markers: ["FA"] });
  const p = broken.params.FA;
  const v = p.hasModel.indexOf(1);
  const nTri = (25 * 26) / 2;
  p.aTriu.fill(0, v * nTri, (v + 1) * nTri);
  p.aTriu[v * nTri] = -1;
  const y = syntheticMap(broken, "FA").y;
  y[v] = 0.4;
  const brokenParams = syntheticParams(broken, "FA");
  const { z, valid } = await zmapCpu(brokenParams, { ...subject, levels: applyLevels(brokenParams.beLevelColumns, brokenParams.levelTotals, "0") }, y);
  assert.equal(valid[v], 0);
  assert.equal(z[v], 0);
});

test("scoring in blocks matches scoring at once, and an aborted signal cancels it", async () => {
  const y = syntheticMap(model, "FA").y;
  const whole = createScorer(params, subject, y);
  for await (const block of params.blocks()) whole.score(block);
  const blocked = await zmapCpu(params, subject, y);
  assert.deepEqual(blocked.z, whole.result().z);
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(zmapCpu(params, subject, y, { signal: controller.signal }), { name: "AbortError" });
});

// scipy BSpline.design_matrix(x, knots, 3, extrapolate=True) on made-up knots
// spanning [-3.36, 3.36], including the extended end pieces outside it.
const KNOTS = [-3.36, -3.36, -3.36, -3.36, -1.12, 1.1199999999999997, 3.36, 3.36, 3.36, 3.36];
const SCIPY = [
  [-5.0, [5.196980912900876, -5.295370296556124, 1.1637981922679788, -0.06540880861273082, 0.0, 0.0]],
  [-3.36, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
  [-1.0, [0.0, 0.21193541590743437, 0.5932285023384353, 0.1947976456207483, 3.8436133381924296e-05, 0.0]],
  [0.0, [0.0, 0.031249999999999986, 0.46875, 0.46875, 0.03125000000000001, 0.0]],
  [0.5, [0.0, 0.0053011613406523245, 0.3309953131643282, 0.5691362238254677, 0.09456730166955177, 0.0]],
  [3.359999999, [0.0, 0.0, 1.4828758843589808e-29, 2.9894775347016436e-19, 1.3392858242018678e-09, 0.9999999986607143]],
  [3.36, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
  [5.0, [0.0, 0.0, -0.06540880861273081, 1.1637981922679788, -5.295370296556122, 5.196980912900874]],
];

test("the cubic B-spline basis matches scipy, extrapolation included", () => {
  const knots = Float64Array.from(KNOTS);
  const out = new Float64Array(4), left = new Float64Array(4), right = new Float64Array(4);
  for (const [x, expected] of SCIPY) {
    const first = bsplineBasis(knots, 0, 10, x, out, left, right);
    const full = new Array(6).fill(0);
    for (let r = 0; r < 4; r++) full[first + r] = out[r];
    for (let i = 0; i < 6; i++) assert.ok(Math.abs(full[i] - expected[i]) < 1e-12, `x=${x} basis ${i}: ${full[i]} vs ${expected[i]}`);
  }
});
