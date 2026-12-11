// The raw pipeline's arithmetic: gradient tables and shells (d01–d05), padding, reorientation,
// t1_norm, NIfTI round trips and the centre-of-mass start. The tools themselves run in
// validation/raw-pipeline.
import assert from "node:assert/strict";
import test from "node:test";
import { detectShells, padOddSlices, parseBvals, parseBvecs, parseGradients, planFits, roundToShells, volumesOf } from "../src/pipeline/dwi.js";
import { comInit, maskedPercentile, runRawPipeline, STEPS } from "../src/pipeline/index.js";
import { cropForSynthseg, histogramQuantile, normalizeT1, planSynthsegCrop, reorientToStd, SYNTHSEG_BYTES_PER_VOXEL, SYNTHSEG_MAX_VOXELS } from "../src/pipeline/t1.js";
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
  assert.throws(() => parseGradients("0 1000", "0 x\n0 0\n0 0\n", 2), /not a number/);
  assert.throws(() => parseGradients("0 1000", "0 1\n0 0\n0\n", 2), /2 values \(one per volume\)/);
});

test("b-value text must list non-negative numbers; bvec rows must match the count", () => {
  assert.throws(() => parseBvals("  \n"), /lists no b-values/);
  assert.throws(() => parseBvals("0 nan"), /not a non-negative number/);
  assert.throws(() => parseBvals("0 -5"), /not a non-negative number/);
  assert.deepEqual(parseBvals("0 1000 2000\n"), [0, 1000, 2000]);
  assert.throws(() => parseBvecs("1 0\n0 1\n0 0\n", 3), /3 values/);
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

test("reorienting compares direction cosines, so an oblique anisotropic image keeps its axes", () => {
  // 0.5 × 0.5 × 4 mm, tilted 20° about A: the 4 mm column's x entry (4 sin 20° = 1.37) is larger
  // than the 0.5 mm column's (0.5 cos 20° = 0.47), but the 0.5 mm axis is the one that runs along x.
  const [c, s] = [Math.cos(Math.PI / 9), Math.sin(Math.PI / 9)];
  const affine = [[0.5 * c, 0, 4 * s, -40], [0, 0.5, 0, -50], [-0.5 * s, 0, 4 * c, -20], [0, 0, 0, 1]];
  const volume = { dims: [4, 3, 2], affine, frames: 1, data: Float32Array.from({ length: 24 }, (_, i) => i) };
  assert.equal(reorientToStd(volume), volume);
  // The same image stored z, y, x: brought back to x, y, z.
  const swapped = { ...volume, dims: [2, 3, 4], affine: affine.map((row) => [row[2], row[1], row[0], row[3]]) };
  assert.deepEqual(reorientToStd(swapped).dims, [4, 3, 2]);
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

test("t1_norm of a constant brain is finite: every quantile is the one value", () => {
  assert.equal(histogramQuantile([7, 7, 7], 0.005, 256, 7, 7), 7);
  assert.equal(histogramQuantile([7, 7, 7], 0.995, 256, 7, 7), 7);
  const volume = { dims: [2, 2, 2], affine: AFFINE, frames: 1, data: Float32Array.from([7, 7, 7, 7, 0, 0, 3, 9]) };
  const mask = { ...volume, data: Float32Array.from([1, 1, 1, 1, 0, 0, 0, 0]) };
  const out = normalizeT1(volume, mask);
  assert.deepEqual([...out.data], Array(8).fill(0));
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
  // readVolume prefers the sform: with sform_code 0 it reads the qform alone, which must agree.
  const bytes = writeNifti(volume);
  const header = new DataView(bytes.buffer);
  assert.equal(header.getUint8(123), 2 | 8, "xyzt_units: mm and s");
  header.setInt16(254, 0, true);
  const fromQform = await readVolume(bytes);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) assert.ok(Math.abs(fromQform.affine[r][c] - affine[r][c]) < 1e-5, `qform [${r}][${c}]`);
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

// --- runRawPipeline with mocked tools ---

const RAS = [[2, 0, 0, -6], [0, 2, 0, -6], [0, 0, 2, -4], [0, 0, 0, 1]];
const grid = (dims, affine, fill, frames = 1) => ({ dims, affine, frames, data: new Float32Array(dims[0] * dims[1] * dims[2] * frames).fill(fill) });
/** A NIfTI on the grid of NIfTI `bytes` (writeNifti's header: dims at 42, srow at 280), every voxel `fill`. */
function onGridOf(bytes, fill = 1) {
  const view = new DataView(bytes.buffer, bytes.byteOffset);
  const dims = [0, 1, 2].map((a) => view.getInt16(42 + 2 * a, true));
  const affine = [0, 1, 2].map((r) => [0, 1, 2, 3].map((c) => view.getFloat32(280 + 16 * r + 4 * c, true)));
  return writeNifti(grid(dims, [...affine, [0, 0, 0, 1]], fill));
}

/** One-shell inputs (b0 ×2, b1000 ×6), and tools that return plausible volumes and count their calls. */
function mockRun(overrides = {}) {
  const t1 = grid([8, 8, 8], [[1, 0, 0, -4], [0, 1, 0, -4], [0, 0, 1, -4], [0, 0, 0, 1]], 0);
  t1.data.forEach((_, i) => (t1.data[i] = 10 + (i % 17)));
  const bvals = [0, 0, ...Array(6).fill(1000)];
  const directions = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.7071, 0.7071, 0], [0.7071, 0, 0.7071], [0, 0.7071, 0.7071]];
  const bvecRows = [0, 1, 2].map((a) => [0, 0, ...directions.map((d) => d[a])].join(" ")).join("\n");
  const dwi = grid([6, 6, 4], RAS, 100, bvals.length);
  const template = writeNifti(grid([5, 5, 5], RAS, 1));
  const calls = {};
  const count = (name, value) => (...args) => {
    calls[name] = (calls[name] ?? 0) + 1;
    return typeof value === "function" ? value(...args) : value;
  };
  class RegistrationChannels {
    add_channel() {}
    set_fixed_mask() {}
    set_moving_mask() {}
    register_affine() {
      return "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
    }
    register_svf() {
      return { forward: new Uint8Array(0) };
    }
  }
  const tools = {
    greedy: {
      RegistrationChannels,
      reslice_affine_options: count("reslice", (fixed) => onGridOf(fixed)),
      reslice_affine_interpolated: count("reslice", (fixed) => onGridOf(fixed)),
      reslice_warp_affine_interpolated: count("reslice", (fixed) => onGridOf(fixed)),
      register_rigid_masked_wasm: count("rigid", "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n"),
    },
    synthstrip: count("synthstrip", (volume) => Float32Array.from(volume.data, (_, i) => (i % 8 > 1 && i % 8 < 6 ? 1 : 0))),
    n4: count("n4", async (image) => image),
    denoise: count("denoise", async (image) => image),
    synthseg: count("synthseg", async (image) => ({ gm: onGridOf(image, 0.3), wm: onGridOf(image, 0.4), csf: onGridOf(image, 0.3) })),
    bet: count("bet", async (volume) => new Float32Array(volume.dims[0] * volume.dims[1] * volume.dims[2]).fill(1)),
    fieldFromReverse: count("fieldFromReverse", async () => new Float32Array(6 * 6 * 4)),
    fieldFromT1: count("fieldFromT1", async () => new Float32Array(6 * 6 * 4)),
    shoreline: count("shoreline", async ({ files }) => ({ "out.nii": files["dwi.nii"] })),
    fitDti: count("fitDti", async ({ mask }) => ({ FA: new Float32Array(mask.length).fill(0.5), MD: new Float32Array(mask.length).fill(0.001) })),
    fitNoddi: count("fitNoddi", async () => {
      throw new Error("NODDI on one shell");
    }),
  };
  const inputs = {
    t1: writeNifti(t1),
    dwi: writeNifti(dwi),
    bval: `${bvals.join(" ")}\n`,
    bvec: `${bvecRows}\n`,
    phaseEncodingDirection: "j",
    totalReadoutTime: 0.05,
    correction: "none",
    ...overrides,
  };
  const templates = { t1: template, fa: template, t1_2mm: template, mask: template };
  return { inputs, templates, tools, calls, dwi };
}

test("runRawPipeline checks every input before the first tool runs", async () => {
  const run = (overrides) => {
    const { inputs, templates, tools, calls } = mockRun(overrides);
    return { calls, done: runRawPipeline({ inputs, templates, tools }) };
  };
  for (const [overrides, message] of [
    [{ correction: undefined }, /"undefined" is not one of reverse, syn, none/],
    [{ correction: "pyhysco" }, /"pyhysco" is not one of/],
    [{ correction: "syn", totalReadoutTime: undefined }, /total readout time/],
    [{ phaseEncodingDirection: "y" }, /not one of i, i-, j, j-, k, k-/],
    [{ correction: "reverse" }, /needs the reverse-PE image/],
  ]) {
    const { calls, done } = run(overrides);
    await assert.rejects(done, message);
    assert.deepEqual(calls, {});
  }
  const reverse = (affine, bval) => run({ correction: "reverse", reverseB0: writeNifti(grid([6, 6, 4], affine, 50)), ...(bval === undefined ? {} : { reverseBval: bval }) });
  const shifted = RAS.map((row, r) => (r === 0 ? [row[0], row[1], row[2], row[3] + 1] : row));
  for (const [affine, bval, message] of [
    [shifted, undefined, /not on the series' grid/],
    [RAS, "   \n", /reverse-PE image's bval file lists no b-values/],
    [RAS, "nan", /not a non-negative number/],
    [RAS, "1000", /no volume with b < 50/],
    [RAS, "0 0", /has 1 volumes but its bval file lists 2/],
  ]) {
    const { calls, done } = reverse(affine, bval);
    await assert.rejects(done, message);
    assert.deepEqual(calls, {});
  }
});

test("runRawPipeline on one shell fits DTI only and gives FA and MD in UK Biobank space", async () => {
  const { inputs, templates, tools, calls } = mockRun();
  const steps = [];
  const result = await runRawPipeline({ inputs, templates, tools, onStep: (id, state) => state === "done" && steps.push(id) });
  assert.deepEqual(steps, STEPS.map((s) => s.id));
  assert.match(result.plan.noddiError, /two shells/);
  assert.deepEqual(Object.keys(result.maps).sort(), ["FA", "MD", "mask", "probCSF", "probWM", "t1"]);
  for (const map of Object.values(result.maps)) assert.deepEqual(map.dims, [5, 5, 5]);
  assert.equal(calls.fitNoddi, undefined);
  assert.equal(calls.fieldFromReverse, undefined);
  assert.equal(calls.fieldFromT1, undefined);
  assert.equal(result.intermediate.field_hz, undefined);
  // With a reverse-PE b0 on the series' grid, PyHySCO's field goes to shoreline.
  const withReverse = mockRun({ correction: "reverse", reverseB0: writeNifti(grid([6, 6, 4], RAS, 50)), reverseBval: "0\n" });
  const corrected = await runRawPipeline(withReverse);
  assert.equal(withReverse.calls.fieldFromReverse, 1);
  assert.deepEqual(corrected.intermediate.field_hz.dims, [6, 6, 4]);
});

test("cropForSynthseg keeps SynthSeg's 32-voxel grid, its rescale, and the image when it fits", () => {
  const dims = [208, 240, 256];
  const affine = [[1, 0, 0, -100], [0, 1, 0, -120], [0, 0, 1, -110], [0, 0, 0, 1]];
  const n = dims[0] * dims[1] * dims[2];
  const data = Float32Array.from({ length: n }, (_, i) => (i * 7919) % 1000);
  const mask = new Float32Array(n);
  const at = (x, y, z) => x + dims[0] * (y + dims[1] * z);
  for (let z = 60; z < 200; z++) for (let y = 40; y < 200; y++) for (let x = 30; x < 170; x++) mask[at(x, y, z)] = 1;
  const volume = { dims, affine, frames: 1, data };
  const crop = cropForSynthseg(volume, { dims, affine, frames: 1, data: mask });
  for (const size of crop.dims) assert.equal(size % 32, 0, "whole blocks, so SynthSeg adds no padding");
  assert.ok(crop.dims.reduce((a, b) => a * b) <= SYNTHSEG_MAX_VOXELS);
  // The whole image is padded to 224×256×256 with 8, 8, 0 voxels before it: a voxel's padded place there
  // (x + 8) and in the crop (x − start) agree modulo 32.
  const start = [0, 1, 2].map((a) => crop.affine[a][3] - affine[a][3]);
  assert.deepEqual(start.map((s, a) => ((s + [8, 8, 0][a]) % 32 + 32) % 32), [0, 0, 0]);
  assert.ok(start.every((s, a) => s <= [30, 40, 60][a] && s + crop.dims[a] >= [170, 200, 200][a]), "the crop covers the mask's box");
  const small = { dims: [100, 100, 100], affine, frames: 1, data: new Float32Array(1e6) };
  assert.equal(cropForSynthseg(small, { ...small, data: new Float32Array(1e6).fill(1) }), small, "an image that fits is not cropped");
});

test("planSynthsegCrop follows the device's buffer limit, and crops plainly at a coarser voxel size", () => {
  const dims = [208, 240, 256];
  const affine = [[1, 0, 0, -100], [0, 1, 0, -120], [0, 0, 1, -110], [0, 0, 0, 1]];
  const n = dims[0] * dims[1] * dims[2];
  const mask = new Float32Array(n);
  const at = (x, y, z) => x + dims[0] * (y + dims[1] * z);
  for (let z = 60; z < 200; z++) for (let y = 40; y < 200; y++) for (let x = 30; x < 170; x++) mask[at(x, y, z)] = 1;
  const volume = { dims, affine, frames: 1, data: new Float32Array(n) };
  const maskVolume = { ...volume, data: mask };
  // SwiftShader's 1 GiB: no 1 mm crop of a 140×160×140 brain fits, but a 1.5 mm one does.
  const gib = Math.floor(2 ** 30 / SYNTHSEG_BYTES_PER_VOXEL);
  assert.equal(planSynthsegCrop(volume, maskVolume, { maxVoxels: gib }), null);
  const coarse = planSynthsegCrop(volume, maskVolume, { maxVoxels: gib, voxelSizeMm: 1.5 });
  assert.deepEqual(coarse, { start: [20, 30, 50], size: [160, 180, 160] }, "the mask's box and 10 mm");
  const crop = cropForSynthseg(volume, maskVolume, { maxVoxels: gib, voxelSizeMm: 1.5 });
  assert.deepEqual(crop.dims, [160, 180, 160]);
  assert.deepEqual([0, 1, 2].map((a) => crop.affine[a][3]), [-80, -90, -60]);
  assert.equal(planSynthsegCrop(volume, maskVolume, { maxVoxels: SYNTHSEG_MAX_VOXELS, voxelSizeMm: 2 }), "whole", "a whole head at 2 mm fits 2 GiB");
});

test("planSynthsegCrop sizes images SynthSeg resamples (not 1 mm) as SynthSeg will", () => {
  const maskOf = (volume, from, to) => {
    const data = new Float32Array(volume.dims[0] * volume.dims[1] * volume.dims[2]);
    const [X, Y] = volume.dims;
    for (let z = from[2]; z < to[2]; z++) for (let y = from[1]; y < to[1]; y++) for (let x = from[0]; x < to[0]; x++) data[x + X * (y + Y * z)] = 1;
    return { ...volume, data };
  };
  const iso = (dims, mm) => ({ dims, affine: [[mm, 0, 0, 0], [0, mm, 0, 0], [0, 0, mm, 0], [0, 0, 0, 1]], frames: 1, data: new Float32Array(dims[0] * dims[1] * dims[2]) });
  // 0.8 mm: the whole head resamples to 240×256×167 (3528 MiB), too big; the brain (144×172×156 mm) and 10 mm fit.
  const fine = iso([300, 320, 208], 0.8);
  const plan = planSynthsegCrop(fine, maskOf(fine, [60, 50, 5], [240, 265, 200]));
  assert.ok(plan && plan !== "whole", "a 0.8 mm brain is cropped, not refused");
  // 1.2 mm: 180×192×180 resamples to 216×231×216 → 224×256×224 (3528 MiB), so it is not "whole".
  const coarse = iso([180, 192, 180], 1.2);
  const crop = planSynthsegCrop(coarse, maskOf(coarse, [30, 25, 20], [150, 168, 150]));
  assert.notEqual(crop, "whole");
});

test("cropForSynthseg pads the percentiles in float32 and never over brain voxels", () => {
  const dims = [208, 240, 256];
  const affine = [[1, 0, 0, -100], [0, 1, 0, -120], [0, 0, 1, -110], [0, 0, 0, 1]];
  const n = dims[0] * dims[1] * dims[2];
  // Values whose percentiles float32 cannot hold exactly.
  const data = Float32Array.from({ length: n }, (_, i) => 0.1 + ((i * 7919) % 1000) / 3);
  const mask = new Float32Array(n);
  const at = (x, y, z) => x + dims[0] * (y + dims[1] * z);
  // A brain reaching the crop's last slices, where the high padding starts.
  for (let z = 60; z < 255; z++) for (let y = 40; y < 200; y++) for (let x = 30; x < 170; x++) mask[at(x, y, z)] = 1;
  const crop = cropForSynthseg({ dims, affine, frames: 1, data }, { dims, affine, frames: 1, data: mask });
  const sorted = Float64Array.from(data).sort();
  const percentile = (p) => {
    const position = (p / 100) * (n - 1);
    const below = Math.floor(position);
    return sorted[below] + (position - below) * (sorted[below + 1] - sorted[below]);
  };
  const low = Math.fround(percentile(0.5));
  const high = Math.fround(percentile(99.5));
  const start = [0, 1, 2].map((a) => crop.affine[a][3] - affine[a][3]);
  const [cx, cy, cz] = crop.dims;
  let brain = 0;
  let changed = 0;
  let atHigh = 0;
  for (let z = 0; z < cz; z++) for (let y = 0; y < cy; y++) for (let x = 0; x < cx; x++) {
    const v = crop.data[x + cx * (y + cy * z)];
    if (v >= high) atHigh++;
    const X = start[0] + x, Y = start[1] + y, Z = start[2] + z;
    if (X >= dims[0] || Y >= dims[1] || Z >= dims[2] || !mask[at(X, Y, Z)]) continue;
    brain++;
    if (v !== Math.fround(Math.min(high, Math.max(low, data[at(X, Y, Z)])))) changed++;
  }
  assert.ok(brain > 1e6);
  assert.equal(changed, 0, "brain voxels keep their clipped values");
  assert.ok(atHigh >= Math.ceil(0.005 * (crop.data.length - 1)) + 2, "enough voxels at the 99.5th percentile");
});
