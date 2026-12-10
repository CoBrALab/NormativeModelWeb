// The raw pipeline's arithmetic: gradient tables and shells (d01–d05), padding, reorientation,
// t1_norm, NIfTI round trips and the centre-of-mass start. The tools themselves run in
// validation/raw-pipeline.
import assert from "node:assert/strict";
import test from "node:test";
import { detectShells, padOddSlices, parseGradients, planFits, roundToShells, volumesOf } from "../src/pipeline/dwi.js";
import { comInit, maskedPercentile } from "../src/pipeline/index.js";
import { histogramQuantile, normalizeT1, reorientToStd } from "../src/pipeline/t1.js";
import { readVolume, toWorld, writeNifti } from "../src/pipeline/volume.js";

// One ADNI session's main series: b0 ×13, 500 ×6, 1000 ×48, 2000 ×60, with scanner jitter.
const BVALS = [
  ...Array(13).fill(5),
  ...Array(6).fill(500),
  ...Array.from({ length: 48 }, (_, k) => 995 + (k % 3) * 5),
  ...Array.from({ length: 60 }, (_, k) => 1990 + (k % 4) * 5),
];

test("shells are found as nm_dwi_detect_shells finds them", () => {
  assert.deepEqual(detectShells(BVALS), [
    { b: 5, count: 13 },
    { b: 500, count: 6 },
    { b: 1000, count: 48 },
    { b: 1998, count: 60 },
  ]);
});

test("DTI uses b0 + the shell nearest 1000; NODDI b0 + the shells nearest 1000 and 2000", () => {
  const plan = planFits(BVALS);
  assert.equal(plan.dtiShell, 1000);
  assert.equal(plan.dtiVolumes.length, 13 + 48);
  assert.deepEqual(plan.noddiShells, [1000, 1998]);
  assert.equal(plan.noddiVolumes.length, 13 + 48 + 60);
  assert.equal(plan.noddiError, null);
  assert.deepEqual(volumesOf([0, 1000, 2000, 1050], [1000]), [1, 3]);
});

test("NODDI is refused on one shell or too few directions", () => {
  assert.match(planFits([0, ...Array(30).fill(1000)]).noddiError, /two shells/);
  assert.match(planFits([0, ...Array(30).fill(1000), ...Array(8).fill(2000)]).noddiError, /≥ 12 directions/);
  assert.throws(() => planFits([1000, 1000]), /no volume with b < 50/);
});

test("b-values are rounded to the NODDI shells, as fsl2scheme(bStep) does", () => {
  assert.deepEqual(roundToShells([5, 995, 1005, 1990, 2005], [0, 1000, 1998]), [0, 1000, 1000, 1998, 1998]);
});

test("gradient files are checked against each other and the series", () => {
  assert.throws(() => parseGradients("0 1000", "0 1\n0 0\n", 2), /3 \(x, y, z\)/);
  assert.throws(() => parseGradients("0 1000", "0 1\n0 0\n0 0\n", 3), /3 volumes but the gradient files list 2/);
  assert.deepEqual(parseGradients("0 1000\n", "0 1\n0 0\n0 0\n", 2).bvecs, [[0, 0, 0], [1, 0, 0]]);
});

const AFFINE = [[-2, 0, 0, 100], [0, 2, 0, -50], [0, 0, 2, -30], [0, 0, 0, 1]];

test("an odd slice count gains an empty slice below the first, as fslroi from z = -1 gives", () => {
  const volume = { dims: [2, 1, 3], affine: AFFINE, frames: 2, data: Float32Array.from({ length: 12 }, (_, i) => i + 1) };
  const padded = padOddSlices(volume);
  assert.deepEqual(padded.dims, [2, 1, 4]);
  assert.deepEqual([...padded.data], [0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12]);
  // Voxel (0, 0, 1) of the padded grid is voxel (0, 0, 0) of the input.
  assert.deepEqual(toWorld(padded.affine, [0, 0, 1]), toWorld(AFFINE, [0, 0, 0]));
  assert.equal(padOddSlices({ ...volume, dims: [2, 1, 2], frames: 3 }).dims[2], 2);
});

test("reorienting to standard keeps handedness and moves no voxel in world space", () => {
  // RAS storage, axes permuted (x stored second).
  const affine = [[0, 1, 0, -10], [0.9, 0, 0, -20], [0, 0, 1.2, -30], [0, 0, 0, 1]];
  const dims = [3, 4, 5];
  const data = Float32Array.from({ length: 60 }, (_, i) => i);
  const out = reorientToStd({ dims, affine, frames: 1, data });
  assert.deepEqual(out.dims, [4, 3, 5]);
  // The permuted input is left-handed (det < 0), so the output runs L, A, S, as fslreorient2std gives.
  assert.ok(out.affine[0][0] < 0 && out.affine[1][1] > 0 && out.affine[2][2] > 0);
  for (let v = 0; v < 60; v++) {
    const [i, j, k] = [v % 4, Math.floor(v / 4) % 3, Math.floor(v / 12)];
    const source = data.indexOf(out.data[v]);
    const [si, sj, sk] = [source % 3, Math.floor(source / 3) % 4, Math.floor(source / 12)];
    assert.deepEqual(toWorld(out.affine, [i, j, k]).map((x) => x.toFixed(6)), toWorld(affine, [si, sj, sk]).map((x) => x.toFixed(6)));
  }
  assert.equal(reorientToStd(out), out);
  // A right-handed RAS image stays as it is (as in the ADNI validation sessions; nm_pipeline's t1_reorient too).
  const ras = { dims: [2, 2, 2], affine: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], frames: 1, data: new Float32Array(8) };
  assert.equal(reorientToStd(ras), ras);
  const rpi = reorientToStd({ ...ras, affine: [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]] });
  assert.ok(rpi.affine[0][0] > 0 && rpi.affine[1][1] > 0 && rpi.affine[2][2] > 0);
});

test("ITK's histogram quantile interpolates within the bin, from either end", () => {
  const values = Array.from({ length: 1000 }, (_, i) => i);
  assert.ok(Math.abs(histogramQuantile(values, 0.005, 100, 0, 999) - 5) < 0.1);
  assert.ok(Math.abs(histogramQuantile(values, 0.995, 100, 0, 999) - 994) < 0.1);
});

test("t1_norm clips to the masked quantiles and rescales the whole image to 0–100", () => {
  const n = 1000;
  const volume = { dims: [10, 10, 10], affine: AFFINE, frames: 1, data: Float32Array.from({ length: n }, (_, i) => (i < 500 ? 0 : i)) };
  const mask = { ...volume, data: Float32Array.from({ length: n }, (_, i) => (i >= 500 ? 1 : 0)) };
  const out = normalizeT1(volume, mask);
  assert.equal(Math.min(...out.data), 0);
  assert.equal(Math.max(...out.data), 100);
  // Above the 99.5 % point of the masked voxels everything is 100.
  assert.equal(out.data[999], 100);
  assert.equal(out.data[998], 100);
  assert.ok(out.data[996] < 100);
});

test("NIfTI round trip keeps geometry and voxels; the qform agrees with the sform", async () => {
  const affine = [[-0.9, 0.1, 0, 90], [0.1, 0.9, 0, -126], [0, 0, 1.1, -72], [0, 0, 0, 1]];
  const volume = { dims: [3, 2, 2], affine, frames: 2, data: Float32Array.from({ length: 24 }, (_, i) => i / 3) };
  const back = await readVolume(writeNifti(volume));
  assert.deepEqual(back.dims, [3, 2, 2]);
  assert.equal(back.frames, 2);
  assert.deepEqual([...back.data], [...volume.data]);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) assert.ok(Math.abs(back.affine[r][c] - affine[r][c]) < 1e-5);
  const mask = await readVolume(writeNifti({ ...volume, frames: 1, data: Float32Array.from({ length: 12 }, (_, i) => i % 2) }, { type: "uint8" }));
  assert.deepEqual([...mask.data], Array.from({ length: 12 }, (_, i) => i % 2));
});

test("the registration start translates the fixed mask's centre onto the moving mask's", () => {
  const grid = { dims: [4, 4, 4], affine: AFFINE, frames: 1 };
  const at = (voxels) => ({ ...grid, data: Float32Array.from({ length: 64 }, (_, i) => (voxels.includes(i) ? 1 : 0)) });
  const text = comInit(at([0]), at([1, 3]));
  // Moving centre is voxel x = 2 (world 100 - 4 = 96); fixed voxel x = 0 (world 100).
  assert.equal(text.split("\n")[0], "1 0 0 -4");
});

test("nm_denoise's p99 is numpy's linear percentile of |x| in the mask", () => {
  const values = Float32Array.from({ length: 101 }, (_, i) => (i % 2 ? -i : i));
  assert.equal(maskedPercentile(values, new Uint8Array(101).fill(1), 99), 99);
  assert.equal(maskedPercentile(values, new Uint8Array(101), 99), 0);
});
