// The T1 steps of nm_pipeline's a01_preprocess_t1.sh that are arithmetic, not tools: the
// reorientation to standard and t1_norm (TruncateImageIntensity, then RescaleImage 0 100).
import { determinant3, spacing, toWorld, voxelCount, withData } from "./volume.js";

/**
 * fslreorient2std: the same voxels permuted and flipped (no interpolation) so the axes run
 * R or L (the input's handedness is kept), then A, then S; the affine changes to match.
 */
export function reorientToStd(volume) {
  const { dims, affine } = volume;
  // For each output axis (world x, y, z), the input axis most aligned with it: compared on unit
  // direction cosines, so a long voxel axis tilted towards a world axis does not outrank a short
  // one that runs along it.
  const step = spacing(affine);
  const cosine = (world, c) => Math.abs(affine[world][c]) / step[c];
  const used = new Set();
  const source = [0, 1, 2].map((world) => {
    let best = -1;
    for (let c = 0; c < 3; c++) {
      if (used.has(c)) continue;
      if (best < 0 || cosine(world, c) > cosine(world, best)) best = c;
    }
    used.add(best);
    return best;
  });
  // Output axes 1 and 2 run towards A and S. fslreorient2std never changes handedness, so axis 0
  // runs towards R when the input's voxel axes are right-handed (determinant > 0), else towards L.
  const rightHanded = determinant3(affine) > 0;
  const flip = source.map((c, world) => (world === 0 ? (rightHanded ? affine[world][c] < 0 : affine[world][c] > 0) : affine[world][c] < 0));
  const outDims = source.map((c) => dims[c]);
  if (source.every((c, i) => c === i) && !flip.some(Boolean)) return volume;
  // New affine: column a of the output = ±column source[a] of the input, origin moved to the flipped corner.
  const out = [0, 1, 2, 3].map((r) => [0, 0, 0, r === 3 ? 1 : affine[r]?.[3] ?? 0]);
  for (let a = 0; a < 3; a++) {
    const c = source[a];
    for (let r = 0; r < 3; r++) {
      out[r][a] = flip[a] ? -affine[r][c] : affine[r][c];
      if (flip[a]) out[r][3] += affine[r][c] * (dims[c] - 1);
    }
  }
  out[3] = [0, 0, 0, 1];
  const n = voxelCount(volume);
  const frames = volume.frames ?? 1;
  const data = new volume.data.constructor(n * frames);
  const stride = [1, dims[0], dims[0] * dims[1]];
  const index = [0, 0, 0];
  for (let f = 0; f < frames; f++) {
    let o = f * n;
    for (let z = 0; z < outDims[2]; z++) {
      for (let y = 0; y < outDims[1]; y++) {
        for (let x = 0; x < outDims[0]; x++, o++) {
          const p = [x, y, z];
          for (let a = 0; a < 3; a++) index[source[a]] = flip[a] ? outDims[a] - 1 - p[a] : p[a];
          data[o] = volume.data[f * n + index[0] * stride[0] + index[1] * stride[1] + index[2] * stride[2]];
        }
      }
    }
  }
  return { dims: outDims, affine: out, frames, data };
}

/**
 * ITK's Histogram::Quantile on `bins` equal bins over [min, max] of `values`: linear within the
 * bin, searched from the low end for p < 0.5 and from the high end otherwise.
 */
export function histogramQuantile(values, p, bins, min, max) {
  // One value only: every bin has zero width, and every quantile is that value.
  if (!(max > min)) return min;
  const width = (max - min) / bins;
  const counts = new Float64Array(bins);
  for (const v of values) counts[Math.min(bins - 1, Math.max(0, Math.floor((v - min) / width)))]++;
  const total = values.length;
  if (p < 0.5) {
    let n = 0;
    let cumulated = 0;
    let pn = 0;
    let previous = 0;
    let f = 0;
    do {
      f = counts[n];
      cumulated += f;
      previous = pn;
      pn = cumulated / total;
      n++;
    } while (n < bins && pn < p);
    return min + (n - 1) * width + ((p - previous) / (f / total)) * width;
  }
  let n = bins - 1;
  let cumulated = 0;
  let pn = 1;
  let previous = 1;
  let f = 0;
  do {
    f = counts[n];
    cumulated += f;
    previous = pn;
    pn = 1 - cumulated / total;
    n--;
  } while (n > 0 && pn > p);
  return min + (n + 2) * width - ((previous - p) / (f / total)) * width;
}

/**
 * a01's t1_norm: ImageMath TruncateImageIntensity 0.005 0.995 256 mask (quantiles of the masked
 * voxels; every voxel clipped to them), then RescaleImage 0 100 over the whole image.
 * Matches ANTs' bounds to within 0.02 % of the range on nm_pipeline's outputs.
 */
export function normalizeT1(volume, mask, { lower = 0.005, upper = 0.995, bins = 256 } = {}) {
  const n = voxelCount(volume);
  const inside = [];
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    if (!(mask.data[i] > 0)) continue;
    const v = volume.data[i];
    inside.push(v);
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!inside.length) throw new Error("The T1 brain mask is empty.");
  const lo = histogramQuantile(inside, lower, bins, min, max);
  const hi = histogramQuantile(inside, upper, bins, min, max);
  const out = new Float32Array(n);
  let outMin = Infinity;
  let outMax = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Math.min(hi, Math.max(lo, volume.data[i]));
    out[i] = v;
    if (v < outMin) outMin = v;
    if (v > outMax) outMax = v;
  }
  const scale = outMax > outMin ? 100 / (outMax - outMin) : 0;
  for (let i = 0; i < n; i++) out[i] = (out[i] - outMin) * scale;
  return withData(volume, out);
}

/** SynthSeg's browser limit: its largest GPU buffer, 288 bytes per padded voxel, at most 2 GiB. */
export const SYNTHSEG_BYTES_PER_VOXEL = 288;
export const SYNTHSEG_MAX_VOXELS = Math.floor((2 ** 31 - 1) / SYNTHSEG_BYTES_PER_VOXEL);

const synthsegPadded = (n) => Math.max(128, Math.ceil(n / 32) * 32);

/**
 * Whether SynthSeg resamples the image (exes/synthseg volume.rs prepare_at_resolution: a voxel
 * size other than 1 mm, or any axis spacing outside 0.95–1.05 mm), and the dims it resamples
 * `size` voxels to (planInputMemory in @neurodesk/synthseg).
 */
function synthsegGrid(affine, voxelSizeMm) {
  const step = spacing(affine);
  const resample = voxelSizeMm !== 1 || step.some((p) => !(p >= 0.95 && p <= 1.05));
  const resampled = (size, a) => {
    const factor = step[a] / voxelSizeMm;
    const start = -(factor - 1) / (2 * factor);
    return Math.ceil((start + (1 / factor) * Math.ceil(size * factor) - start) * factor);
  };
  return { step, resample, dims: (size) => (resample ? size.map(resampled) : [...size]) };
}

/** The brain mask's voxel box, or null when the mask is empty. */
function maskBox(volume, mask) {
  const A = volume.dims;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-1, -1, -1];
  for (let k = 0, i = 0; k < A[2]; k++) for (let j = 0; j < A[1]; j++) for (let x = 0; x < A[0]; x++, i++) {
    if (!(mask.data[i] > 0.5)) continue;
    const at = [x, j, k];
    for (let a = 0; a < 3; a++) {
      if (at[a] < lo[a]) lo[a] = at[a];
      if (at[a] > hi[a]) hi[a] = at[a];
    }
  }
  return hi[0] < 0 ? null : { lo, hi };
}

/**
 * Where cropForSynthseg cuts: "whole" when the image fits as it is, { start, size } for a crop
 * (voxel corner and dims), or null when even the smallest crop does not fit `maxVoxels` padded
 * voxels. Cheap enough to check before the T1 steps that come ahead of SynthSeg.
 */
export function planSynthsegCrop(volume, mask, { maxVoxels = SYNTHSEG_MAX_VOXELS, voxelSizeMm = 1 } = {}) {
  const A = volume.dims;
  const grid = synthsegGrid(volume.affine, voxelSizeMm);
  if (grid.resample) {
    // SynthSeg resamples, so its grid cannot be kept: a plain box around the brain, up to 10 mm
    // wider on each side (less when 10 mm tips it over SynthSeg's padding), sized as SynthSeg will
    // resample and pad it.
    const fits = (size) => grid.dims(size).reduce((n, c) => n * synthsegPadded(c), 1) <= maxVoxels;
    if (fits(A)) return "whole";
    const box = maskBox(volume, mask);
    if (!box) return null;
    for (const marginMm of [10, 5, 2, 0]) {
      const start = box.lo.map((v, a) => Math.max(0, v - Math.ceil(marginMm / grid.step[a])));
      const size = box.hi.map((v, a) => Math.min(A[a] - 1, v + Math.ceil(marginMm / grid.step[a])) - start[a] + 1);
      if (fits(size)) return { start, size };
    }
    return null;
  }
  if (synthsegPadded(A[0]) * synthsegPadded(A[1]) * synthsegPadded(A[2]) <= maxVoxels) return "whole";
  // Each voxel axis: its RAS row and whether SynthSeg flips it.
  const flip = [0, 1, 2].map((a) => {
    const column = [0, 1, 2].map((r) => volume.affine[r][a]);
    const row = column.reduce((best, v, i) => (Math.abs(v) > Math.abs(column[best]) ? i : best), 0);
    return column[row] < 0;
  });
  const box = maskBox(volume, mask);
  if (!box) return null;
  const { lo, hi } = box;
  // Per axis, the start that keeps the alignment for a crop of `c` voxels (c a multiple of 32, so
  // SynthSeg adds no padding): s ≡ −o (mod 32), or s ≡ A + o − c when SynthSeg flips the axis,
  // where o is the whole image's padding before it. The latest such start at or before the box.
  const options = [0, 1, 2].map((a) => {
    const o = Math.floor((synthsegPadded(A[a]) - A[a]) / 2);
    const first = Math.max(128, Math.ceil((hi[a] - lo[a] + 1) / 32) * 32);
    const out = [];
    for (const c of [first, first + 32]) {
      const want = flip[a] ? A[a] + o - c : -o;
      let s = lo[a] - ((((lo[a] - want) % 32) + 32) % 32);
      if (s + c - 1 < hi[a]) s += 32;
      if (s <= lo[a] && s + c - 1 >= hi[a]) out.push({ s, c });
    }
    return out;
  });
  let best = null;
  for (const x of options[0]) for (const y of options[1]) for (const z of options[2]) {
    const n = x.c * y.c * z.c;
    if (n <= maxVoxels && (!best || n > best.n)) best = { n, start: [x.s, y.s, z.s], size: [x.c, y.c, z.c] };
  }
  return best && { start: best.start, size: best.size };
}

/**
 * The T1 cut down for SynthSeg in the browser, so that it fits SynthSeg's GPU buffer and gives what
 * SynthSeg gives on the whole image (mri_synthseg in a01). The network pools by 32, so the crop
 * keeps every voxel at its place modulo 32 in SynthSeg's padded grid, and it is filled with the
 * image itself (no padding of SynthSeg's own): per axis a whole multiple of 32 that covers the
 * brain mask's box, one block more where the limit allows, the largest that fits. Intensities are
 * clipped to the whole image's 0.5th and 99.5th percentiles first and, where the crop holds too
 * few voxels at those values, its outermost voxels are set to them, so that SynthSeg's own
 * percentile rescale of the crop is its rescale of the whole image. Returns the image itself when
 * it already fits, or null when even the smallest crop does not.
 *
 * Where SynthSeg resamples (an image not at 1 mm, or voxelSizeMm other than 1, a testing setting
 * for small GPUs that is not nm_pipeline's segmentation), the alignment cannot hold: the crop is
 * a plain box around the brain, with the same clipping.
 */
export function cropForSynthseg(volume, mask, { maxVoxels = SYNTHSEG_MAX_VOXELS, voxelSizeMm = 1 } = {}) {
  const plan = planSynthsegCrop(volume, mask, { maxVoxels, voxelSizeMm });
  if (plan === "whole") return volume;
  if (!plan) return null;
  const A = volume.dims;
  const n = plan.size[0] * plan.size[1] * plan.size[2];
  const sorted = Float64Array.from(volume.data.subarray(0, A[0] * A[1] * A[2])).sort();
  const percentile = (p) => {
    const position = (p / 100) * (sorted.length - 1);
    const below = Math.floor(position);
    return sorted[below] + (position - below) * (sorted[Math.min(below + 1, sorted.length - 1)] - sorted[below]);
  };
  // The crop is float32: compare with the percentiles as float32 stores them.
  const low = Math.fround(percentile(0.5));
  const high = Math.fround(percentile(99.5));
  const { start, size } = plan;
  const data = new Float32Array(n);
  const brain = new Uint8Array(n);
  for (let k = 0, i = 0; k < size[2]; k++) for (let j = 0; j < size[1]; j++) for (let x = 0; x < size[0]; x++, i++) {
    const X = start[0] + x;
    const Y = start[1] + j;
    const Z = start[2] + k;
    const inside = X >= 0 && Y >= 0 && Z >= 0 && X < A[0] && Y < A[1] && Z < A[2];
    const at = X + A[0] * (Y + A[1] * Z);
    data[i] = inside ? Math.min(high, Math.max(low, volume.data[at])) : low;
    brain[i] = inside && mask.data[at] > 0.5 ? 1 : 0;
  }
  // SynthSeg takes numpy's linear percentiles of the crop: with more than 0.5% of its voxels at
  // `low` and at `high` (plus one), they land exactly on them. Only voxels outside the brain
  // mask are set, from the crop's edges inwards.
  const need = Math.ceil(0.005 * (data.length - 1)) + 2;
  let lacking = need - data.reduce((count, v) => count + (v <= low ? 1 : 0), 0);
  for (let i = 0; lacking > 0 && i < data.length; i++) if (!brain[i] && data[i] > low) { data[i] = low; lacking--; }
  lacking = need - data.reduce((count, v) => count + (v >= high ? 1 : 0), 0);
  for (let i = data.length - 1; lacking > 0 && i >= 0; i--) if (!brain[i] && data[i] < high) { data[i] = high; lacking--; }
  const origin = toWorld(volume.affine, start);
  return { dims: size, affine: volume.affine.map((row, r) => (r < 3 ? [row[0], row[1], row[2], origin[r]] : [...row])), frames: 1, data };
}
