/** A 3D or 4D image: voxel dims, the 4×4 voxel → RAS mm affine, and float32 voxels (x fastest, frames last). */
export interface Volume {
  dims: [number, number, number];
  affine: number[][];
  frames: number;
  data: Float32Array;
}

/** A volume from NIfTI bytes (gzipped or not), as float32. */
export function readVolume(bytes: Uint8Array): Promise<Volume>;
/** Uncompressed NIfTI-1 bytes, float32 or uint8; the sform and qform both hold the affine. */
export function writeNifti(volume: Pick<Volume, "dims" | "affine" | "data"> & { frames?: number }, options?: { type?: "float32" | "uint8" }): Uint8Array;
export function voxelCount(volume: Pick<Volume, "dims">): number;
/** `data` on `like`'s grid. */
export function withData(like: Volume, data: Float32Array, frames?: number): Volume;
/** The mask's box plus `marginMm` on each side, at the same world positions; null when the mask is empty. */
export function cropToMask(volume: Volume, mask: Volume, marginMm: number): Volume | null;
export function frame(volume: Volume, k: number): Volume;
export function selectFrames(volume: Volume, indices: number[]): Volume;
export function determinant3(matrix: number[][]): number;
/** Voxel sizes (mm): the lengths of the affine's first three columns. */
export function spacing(affine: number[][]): [number, number, number];
export function quaternion(affine: number[][]): unknown;
export function toWorld(affine: number[][], voxel: [number, number, number]): [number, number, number];
/** World centre of mass (mm) of the voxels above `threshold`. */
export function centerOfMass(volume: Volume, threshold?: number): [number, number, number];
