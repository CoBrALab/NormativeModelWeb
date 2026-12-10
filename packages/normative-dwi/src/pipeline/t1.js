// The T1 steps of nm_pipeline's a01_preprocess_t1.sh that are arithmetic, not tools: the
// reorientation to standard and t1_norm (TruncateImageIntensity, then RescaleImage 0 100).
import { determinant3, spacing, voxelCount, withData } from "./volume.js";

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
