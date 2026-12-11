import type { Volume } from "./volume.js";

/** fslreorient2std: the same voxels permuted and flipped (no interpolation) onto RAS-like axes. */
export function reorientToStd(volume: Volume): Volume;
export function histogramQuantile(values: ArrayLike<number>, p: number, bins: number, min: number, max: number): number;
/** a01's t1_norm: truncate to the masked quantiles, then rescale the whole image to 0–100. */
export function normalizeT1(volume: Volume, mask: Volume, options?: { lower?: number; upper?: number; bins?: number }): Volume;

/** SynthSeg's largest GPU buffer per padded voxel, in bytes. */
export const SYNTHSEG_BYTES_PER_VOXEL: 288;
/** The most padded voxels SynthSeg's 2 GiB buffer limit allows. */
export const SYNTHSEG_MAX_VOXELS: number;

export interface SynthsegLimit {
  /** The most padded voxels SynthSeg may take (the device's buffer limit / SYNTHSEG_BYTES_PER_VOXEL). */
  maxVoxels?: number;
  /** SynthSeg's voxel size; anything but 1 is a testing setting that does not reproduce a01. */
  voxelSizeMm?: number;
}

/** "whole" when the image fits as it is, the crop's voxel corner and dims, or null when nothing fits. */
export function planSynthsegCrop(volume: Volume, mask: Volume, limit?: SynthsegLimit): "whole" | { start: [number, number, number]; size: [number, number, number] } | null;
/** The T1 cropped for SynthSeg (keeping its 32-voxel grid and rescale at 1 mm), the image itself when it fits, or null. */
export function cropForSynthseg(volume: Volume, mask: Volume, limit?: SynthsegLimit): Volume | null;
