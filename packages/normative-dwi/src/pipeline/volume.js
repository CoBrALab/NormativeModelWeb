// Volumes for the raw-input pipeline: a grid (dims, 4×4 RAS affine) with one or more frames of
// voxels, volume-major, x fastest. Read from NIfTI bytes and written back as uncompressed NIfTI-1,
// which every tool the pipeline drives (greedy, N4, DenoiseImage, SynthStrip, SynthSeg, BET,
// shoreline, niimath) reads.
import { decodeNiftiBuffer, readNiftiFrames } from "@neurodesk/webapp-components/file-io/nifti";

/**
 * @typedef {{ dims: number[], affine: number[][], frames: number, data: Float32Array | Uint8Array }} Volume
 *   dims [nx, ny, nz]; affine four rows of four (voxel → RAS mm); data frames × nx·ny·nz.
 */

/** A volume from NIfTI bytes (gzipped or not), as float32. */
export async function readVolume(bytes) {
  const image = readNiftiFrames(await decodeNiftiBuffer(bytes));
  return { dims: [...image.dims], affine: image.header.affine.map((row) => [...row]), frames: image.frames, data: image.data };
}

export const voxelCount = (volume) => volume.dims[0] * volume.dims[1] * volume.dims[2];

/** A volume on `like`'s grid with new voxels. */
export function withData(like, data, frames = 1) {
  return { dims: [...like.dims], affine: like.affine.map((row) => [...row]), frames, data };
}

/**
 * The box of voxels where `mask` > 0.5, grown by `marginMm` on every side and clipped to the grid,
 * as a new one-frame volume of `volume` with the affine moved to the box's first voxel; null when
 * the mask is empty. The cropped image keeps its world positions, so maps made from it resample
 * back onto the full grid.
 */
export function cropToMask(volume, mask, marginMm) {
  const [nx, ny, nz] = volume.dims;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-1, -1, -1];
  for (let k = 0, i = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let x = 0; x < nx; x++, i++) {
    if (!(mask.data[i] > 0.5)) continue;
    const at = [x, j, k];
    for (let a = 0; a < 3; a++) {
      if (at[a] < lo[a]) lo[a] = at[a];
      if (at[a] > hi[a]) hi[a] = at[a];
    }
  }
  if (hi[0] < 0) return null;
  const step = spacing(volume.affine);
  const start = lo.map((v, a) => Math.max(0, v - Math.ceil(marginMm / step[a])));
  const end = hi.map((v, a) => Math.min(volume.dims[a] - 1, v + Math.ceil(marginMm / step[a])));
  const dims = start.map((v, a) => end[a] - v + 1);
  const data = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let k = 0, o = 0; k < dims[2]; k++) for (let j = 0; j < dims[1]; j++) {
    const from = start[0] + nx * (start[1] + j + ny * (start[2] + k));
    data.set(volume.data.subarray(from, from + dims[0]), o);
    o += dims[0];
  }
  const origin = toWorld(volume.affine, start);
  const affine = volume.affine.map((row, r) => (r < 3 ? [row[0], row[1], row[2], origin[r]] : [...row]));
  return { dims, affine, frames: 1, data };
}

/** Frame `k` of a volume, as a one-frame volume (a view, not a copy). */
export function frame(volume, k) {
  const n = voxelCount(volume);
  return withData(volume, volume.data.subarray(k * n, (k + 1) * n));
}

/** The given frames, in order, as a new volume. */
export function selectFrames(volume, indices) {
  const n = voxelCount(volume);
  const out = new volume.data.constructor(n * indices.length);
  indices.forEach((k, i) => out.set(volume.data.subarray(k * n, (k + 1) * n), i * n));
  return withData(volume, out, indices.length);
}

/** The determinant of the top-left 3×3 of a matrix. */
export const determinant3 = (a) =>
  a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);

/** Voxel spacing (mm) along each axis. */
export function spacing(affine) {
  return [0, 1, 2].map((c) => Math.hypot(affine[0][c], affine[1][c], affine[2][c]));
}

/**
 * Uncompressed NIfTI-1 bytes: float32, or uint8 when `type` is "uint8". The sform and the qform
 * both hold the affine (the qform up to its rotation-only form), so readers that prefer either
 * agree.
 */
export function writeNifti(volume, { type = "float32" } = {}) {
  const { dims, affine, frames = 1 } = volume;
  const bytesPer = type === "uint8" ? 1 : 4;
  const voxOffset = 352;
  const n = dims[0] * dims[1] * dims[2] * frames;
  const buffer = new ArrayBuffer(voxOffset + bytesPer * n);
  const view = new DataView(buffer);
  view.setInt32(0, 348, true);
  [frames > 1 ? 4 : 3, dims[0], dims[1], dims[2], frames, 1, 1, 1].forEach((d, i) => view.setInt16(40 + 2 * i, d, true));
  view.setInt16(70, type === "uint8" ? 2 : 16, true);
  view.setInt16(72, 8 * bytesPer, true);
  const { quatern, offset, qfac, pixdim } = quaternion(affine);
  [qfac, ...pixdim, 1, 1, 1, 1].forEach((p, i) => view.setFloat32(76 + 4 * i, p, true));
  view.setFloat32(108, voxOffset, true);
  view.setFloat32(112, 1, true); // scl_slope
  view.setUint8(123, 2 | 8); // xyzt_units: NIFTI_UNITS_MM | NIFTI_UNITS_SEC
  view.setInt16(252, 1, true); // qform_code: scanner
  view.setInt16(254, 1, true); // sform_code: scanner
  quatern.forEach((q, i) => view.setFloat32(256 + 4 * i, q, true));
  offset.forEach((o, i) => view.setFloat32(268 + 4 * i, o, true));
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) view.setFloat32(280 + 16 * r + 4 * c, affine[r][c], true);
  new Uint8Array(buffer, 344, 4).set([0x6e, 0x2b, 0x31, 0x00]); // "n+1\0"
  if (type === "uint8") new Uint8Array(buffer, voxOffset).set(Uint8Array.from(volume.data, (v) => (v > 0 ? Math.min(255, Math.round(v)) : 0)));
  else new Float32Array(buffer, voxOffset).set(volume.data);
  return new Uint8Array(buffer);
}

/** nifti1_io's nifti_mat44_to_quatern for an affine with orthogonal columns. */
export function quaternion(affine) {
  const pixdim = spacing(affine);
  const r = [0, 1, 2].map((row) => [0, 1, 2].map((c) => affine[row][c] / pixdim[c]));
  const qfac = determinant3(r) < 0 ? -1 : 1;
  if (qfac < 0) for (let row = 0; row < 3; row++) r[row][2] = -r[row][2];
  const trace = r[0][0] + r[1][1] + r[2][2] + 1;
  let a;
  let b;
  let c;
  let d;
  if (trace > 0.5) {
    a = 0.5 * Math.sqrt(trace);
    b = 0.25 * (r[2][1] - r[1][2]) / a;
    c = 0.25 * (r[0][2] - r[2][0]) / a;
    d = 0.25 * (r[1][0] - r[0][1]) / a;
  } else {
    const xd = 1 + r[0][0] - (r[1][1] + r[2][2]);
    const yd = 1 + r[1][1] - (r[0][0] + r[2][2]);
    const zd = 1 + r[2][2] - (r[0][0] + r[1][1]);
    if (xd > 1) {
      b = 0.5 * Math.sqrt(xd);
      c = 0.25 * (r[0][1] + r[1][0]) / b;
      d = 0.25 * (r[0][2] + r[2][0]) / b;
      a = 0.25 * (r[2][1] - r[1][2]) / b;
    } else if (yd > 1) {
      c = 0.5 * Math.sqrt(yd);
      b = 0.25 * (r[0][1] + r[1][0]) / c;
      d = 0.25 * (r[1][2] + r[2][1]) / c;
      a = 0.25 * (r[0][2] - r[2][0]) / c;
    } else {
      d = 0.5 * Math.sqrt(zd);
      b = 0.25 * (r[0][2] + r[2][0]) / d;
      c = 0.25 * (r[1][2] + r[2][1]) / d;
      a = 0.25 * (r[1][0] - r[0][1]) / d;
    }
    if (a < 0) [b, c, d] = [-b, -c, -d];
  }
  return { quatern: [b, c, d], offset: [affine[0][3], affine[1][3], affine[2][3]], qfac, pixdim };
}

/** The affine times a column vector [i, j, k, 1]. */
export function toWorld(affine, [i, j, k]) {
  return [0, 1, 2].map((r) => affine[r][0] * i + affine[r][1] * j + affine[r][2] * k + affine[r][3]);
}

/** Centre of mass (RAS mm) of the voxels above `threshold`, as nm_greedy.py com() takes it. */
export function centerOfMass(volume, threshold = 0.5) {
  const [nx, ny] = volume.dims;
  const sum = [0, 0, 0];
  let count = 0;
  const n = voxelCount(volume);
  for (let v = 0; v < n; v++) {
    if (!(volume.data[v] > threshold)) continue;
    sum[0] += v % nx;
    sum[1] += Math.floor(v / nx) % ny;
    sum[2] += Math.floor(v / (nx * ny));
    count++;
  }
  if (!count) throw new Error("Centre of mass of an empty mask.");
  return toWorld(volume.affine, sum.map((s) => s / count));
}
