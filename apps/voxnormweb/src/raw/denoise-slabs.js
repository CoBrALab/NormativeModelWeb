// ANTs DenoiseImage on several threads, with the one-thread result: the volume is cut into z-slabs,
// each with a halo of its neighbours' slices on both sides, the slabs are denoised at once (one
// single-threaded module each) and their interiors are put back together.
//
// Why the voxels match: the adaptive non-local means filter (ITKAdaptiveDenoising, which
// DenoiseImage runs) gives each voxel a value that depends only on the input within a fixed reach
// (local mean and variance of radius 1, the search radius and two patch radii; for the Rician
// model, a Gaussian of variance 2 mm² on the bias image, whose reach in slices grows as the slices
// get thinner, up to ITK's 32-voxel GaussianOperator cap), plus one global number, the input's
// maximum. haloSlices() is beyond that reach, and a slab that does not hold the maximum gets it in
// its outermost halo slice, a halo away from anything kept. The pipeline's DenoiseImage runs with
// shrink factor 1. On axis-aligned grids with dyadic spacing and origin (the pipeline's T1 and
// 2 mm maps) the result is byte-identical; on oblique grids DenoiseImage's final float32 resample
// can round differently (well under 1e-5 relative). Same design as @neurodesk/ants-denoise/slabs
// (webapps#1064), which this file can be replaced by once vendor/webapps includes it. (ITK's own
// threads would not give this: the filter's threads add to shared voxels without locks, and the
// pinned ITK-Wasm toolchain builds ITK without threads anyway.)
import { readVolume, writeNifti } from "@neurodesk/voxnormweb/pipeline";

/** The pipeline's DenoiseImage patch and search radii (browser-tools.js). */
const PATCH_RADIUS = 1;
const SEARCH_RADIUS = 2;

/**
 * Slices of halo a slab carries on each side: two patch radii and the search radius, the local
 * mean and variance radius, and for the Rician model the bias smoothing (variance 2 mm², four
 * standard deviations, at most 32 voxels) along z of `spacingZ` mm. 16 for a 1 mm Rician T1.
 */
export function haloSlices({ noiseModel, spacingZ }) {
  const z = Number.isFinite(spacingZ) && spacingZ > 0 ? spacingZ : 1;
  const gaussian = noiseModel === "Gaussian" ? 0 : Math.min(Math.ceil((4 * Math.SQRT2) / z), 32);
  return 4 * PATCH_RADIUS + 2 * SEARCH_RADIUS + 2 + gaussian;
}

/**
 * The slabs for `slices` z-slices and at most `parts` workers: [{ start, end, from, to }], where
 * [start, end) is the slab's interior and [from, to) the slices it is denoised with. A slab keeps
 * at least two halos of interior: below that the halo costs more than it saves.
 */
export function planSlabs(slices, parts, halo) {
  const count = Math.max(1, Math.min(Math.floor(parts) || 1, Math.floor(slices / (2 * halo))));
  return Array.from({ length: count }, (_, k) => {
    const start = Math.round((k * slices) / count);
    const end = Math.round(((k + 1) * slices) / count);
    return { start, end, from: Math.max(0, start - halo), to: Math.min(slices, end + halo) };
  });
}

/** Slices [from, to) of a one-frame volume, with its affine moved to keep every voxel in place. */
export function cutSlab(volume, from, to) {
  const [nx, ny] = volume.dims;
  const plane = nx * ny;
  const affine = volume.affine.map((row) => [...row]);
  for (let r = 0; r < 3; r++) affine[r][3] += volume.affine[r][2] * from;
  return { dims: [nx, ny, to - from], affine, frames: 1, data: volume.data.slice(from * plane, to * plane) };
}

/**
 * Denoises NIfTI bytes in slabs. `denoise(bytes, options)` runs one DenoiseImage (a worker) and
 * resolves with its NIfTI bytes; at most `parts` run at once. Resolves with float32 NIfTI bytes on
 * the input's grid. One slab (a thin volume, or parts 1) is one plain call.
 */
export async function denoiseInSlabs(bytes, options, { parts, denoise }) {
  const volume = await readVolume(bytes);
  if (volume.frames !== 1) throw new Error("Slab denoising takes one 3D volume.");
  const spacingZ = Math.hypot(volume.affine[0][2], volume.affine[1][2], volume.affine[2][2]);
  const slabs = planSlabs(volume.dims[2], parts, haloSlices({ noiseModel: options.noiseModel, spacingZ }));
  if (slabs.length === 1) return denoise(bytes, options);
  let maximum = -Infinity;
  for (const v of volume.data) {
    // NaN or infinity: no maximum to plant, so one call.
    if (!Number.isFinite(v)) return denoise(bytes, options);
    if (v > maximum) maximum = v;
  }
  const plane = volume.dims[0] * volume.dims[1];
  const outputs = await Promise.all(slabs.map(async ({ from, to }) => {
    const slab = cutSlab(volume, from, to);
    let holds = false;
    for (const v of slab.data) if (v === maximum) { holds = true; break; }
    if (!holds) {
      // The outermost halo slice on a side that has one, a halo away from the interior.
      const z = to < volume.dims[2] ? to - from - 1 : 0;
      slab.data[z * plane] = maximum;
    }
    return (await readVolume(await denoise(writeNifti(slab), options))).data;
  }));
  const data = new Float32Array(volume.data.length);
  slabs.forEach(({ start, end, from }, k) => data.set(outputs[k].subarray((start - from) * plane, (end - from) * plane), start * plane));
  return writeNifti({ ...volume, data });
}
