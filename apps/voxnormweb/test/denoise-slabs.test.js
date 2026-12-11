import assert from "node:assert/strict";
import test from "node:test";
import { readVolume, writeNifti } from "@neurodesk/voxnormweb/pipeline";
import { HALO, cutSlab, denoiseInSlabs, planSlabs } from "../src/raw/denoise-slabs.js";

test("slabs cover every slice once, each with up to HALO slices of its neighbours", () => {
  for (const [slices, parts] of [[256, 22], [256, 8], [97, 4], [82, 3], [40, 8], [10, 4]]) {
    const slabs = planSlabs(slices, parts);
    assert.ok(slabs.length <= parts && slabs.length >= 1);
    assert.equal(slabs[0].start, 0);
    assert.equal(slabs.at(-1).end, slices);
    slabs.forEach((slab, k) => {
      if (k) assert.equal(slab.start, slabs[k - 1].end);
      assert.equal(slab.from, Math.max(0, slab.start - HALO));
      assert.equal(slab.to, Math.min(slices, slab.end + HALO));
      if (slabs.length > 1) assert.ok(slab.end - slab.start >= 2 * HALO - 1, `${slices}/${parts}: a slab of ${slab.end - slab.start}`);
    });
  }
  assert.equal(planSlabs(256, 22).length, 8, "256 slices make at most 8 slabs of 32");
  assert.equal(planSlabs(40, 8).length, 1, "a thin volume is one slab");
});

test("a slab keeps its voxels where they were", () => {
  const volume = { dims: [2, 3, 10], affine: [[2, 0, 0, -5], [0, 2, 0, -7], [0, 0, 3, -9], [0, 0, 0, 1]], frames: 1, data: Float32Array.from({ length: 60 }, (_, i) => i) };
  const slab = cutSlab(volume, 4, 7);
  assert.deepEqual(slab.dims, [2, 3, 3]);
  assert.deepEqual(slab.affine[2], [0, 0, 3, 3]);
  assert.deepEqual([...slab.data], Array.from({ length: 18 }, (_, i) => 24 + i));
});

// A stand-in for DenoiseImage with the properties the slabs rely on: each voxel depends on the
// input within a few voxels (here a 7-slice z-mean) and on the global maximum.
async function fakeDenoise(bytes) {
  const v = await readVolume(bytes);
  const [nx, ny, nz] = v.dims;
  const plane = nx * ny;
  let max = -Infinity;
  for (const x of v.data) if (x > max) max = x;
  const out = new Float32Array(v.data.length);
  for (let z = 0; z < nz; z++) for (let i = 0; i < plane; i++) {
    let sum = 0;
    let n = 0;
    for (let dz = -3; dz <= 3; dz++) if (z + dz >= 0 && z + dz < nz) { sum += v.data[(z + dz) * plane + i]; n++; }
    out[z * plane + i] = sum / n / max;
  }
  return writeNifti({ ...v, data: out });
}

test("slab denoising gives the whole-volume result and runs the slabs at once", async () => {
  let seed = 7;
  const random = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32;
  const data = Float32Array.from({ length: 4 * 5 * 120 }, () => 100 * random());
  data[3] = 500; // the maximum, in the first slab only
  const volume = { dims: [4, 5, 120], affine: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], frames: 1, data };
  const bytes = writeNifti(volume);
  const whole = await readVolume(await fakeDenoise(bytes));
  let running = 0;
  let most = 0;
  const denoise = async (b) => {
    most = Math.max(most, ++running);
    await new Promise((resolve) => setTimeout(resolve, 5));
    try { return await fakeDenoise(b); } finally { running--; }
  };
  const slabs = await readVolume(await denoiseInSlabs(bytes, { noiseModel: "Gaussian" }, { parts: 3, denoise }));
  assert.deepEqual(slabs.data, whole.data);
  assert.equal(most, 3);
});
