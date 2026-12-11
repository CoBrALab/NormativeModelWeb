// ANTs DenoiseImage on several threads, with the one-thread result: the volume is cut into z-slabs,
// each with HALO slices of its neighbours on both sides, the slabs are denoised at once (one
// single-threaded module each) and their interiors are put back together.
//
// Why the result is the same bytes: the adaptive non-local means filter (ITKAdaptiveDenoising,
// which DenoiseImage runs) gives each voxel a value that depends only on the input within a few
// voxels (local mean and variance, radius 1; search radius 2 and patch radius 1, as the pipeline
// calls it; for the Rician model, a Gaussian of variance 2 mm² on the bias image), plus one global
// number, the input's maximum. HALO is well beyond that reach, and a slab that does not hold the
// maximum gets it in its outermost halo slice, HALO slices from its interior, where it changes
// nothing that is kept. The pipeline's DenoiseImage runs with shrink factor 1. (ITK's own threads
// would not give this: the filter's threads add to shared voxels without locks, and the pinned
// ITK-Wasm toolchain builds ITK without threads anyway.)
import { readVolume, writeNifti } from "@neurodesk/voxnormweb/pipeline";

/** Slices of each neighbour a slab carries. */
export const HALO = 16;
/** The fewest interior slices worth a slab of their own: below this the halo costs more than it saves. */
export const MIN_SLICES = 2 * HALO;

/**
 * The slabs for `slices` z-slices and at most `parts` workers: [{ start, end, from, to }], where
 * [start, end) is the slab's interior and [from, to) the slices it is denoised with.
 */
export function planSlabs(slices, parts, halo = HALO, minSlices = 2 * halo) {
  const count = Math.max(1, Math.min(Math.floor(parts) || 1, Math.floor(slices / minSlices)));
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
export async function denoiseInSlabs(bytes, options, { parts, denoise, halo = HALO }) {
  const volume = await readVolume(bytes);
  if (volume.frames !== 1) throw new Error("Slab denoising takes one 3D volume.");
  const slabs = planSlabs(volume.dims[2], parts, halo);
  if (slabs.length === 1) return denoise(bytes, options);
  let maximum = -Infinity;
  for (const v of volume.data) if (v > maximum) maximum = v;
  const plane = volume.dims[0] * volume.dims[1];
  const outputs = await Promise.all(slabs.map(async ({ from, to }) => {
    const slab = cutSlab(volume, from, to);
    let holds = false;
    for (const v of slab.data) if (v === maximum) { holds = true; break; }
    if (!holds) {
      // The outermost halo slice on a side that has one, HALO slices from the interior.
      const z = to < volume.dims[2] ? to - from - 1 : 0;
      slab.data[z * plane] = maximum;
    }
    return (await readVolume(await denoise(writeNifti(slab), options))).data;
  }));
  const data = new Float32Array(volume.data.length);
  slabs.forEach(({ start, end, from }, k) => data.set(outputs[k].subarray((start - from) * plane, (end - from) * plane), start * plane));
  return writeNifti({ ...volume, data });
}
