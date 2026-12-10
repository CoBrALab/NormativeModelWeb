// The diffusion series' gradient table and the volume choices nm_pipeline makes from it
// (src/lib/lib_dwi.sh, src/dwi/d01–d05), on plain arrays.
import { selectFrames, voxelCount, withData } from "./volume.js";

/** b ≤ this counts as b = 0 (NM_DWI_B0_THRESHOLD; nm_pipeline's "< 50" for shells, "≤" for eddy). */
export const B0_THRESHOLD = 50;
/** b-values within this of a shell's first value belong to it (NM_DWI_SHELL_TOLERANCE). */
export const SHELL_TOLERANCE = 100;
/** The DTI shell and the NODDI shells nm_pipeline asks for; the nearest acquired shells are used. */
export const DTI_SHELL = 1000;
export const NODDI_SHELLS = [1000, 2000];
/** NODDI needs this many directions on each of its shells. */
export const NODDI_MIN_DIRECTIONS = 12;

const numbers = (text) => text.trim().split(/\s+/).filter(Boolean).map(Number);

/** FSL bval and bvec text → { bvals, bvecs: [n][3] }; throws on a mismatch with `frames`. */
export function parseGradients(bvalText, bvecText, frames) {
  const bvals = numbers(bvalText);
  const rows = bvecText.trim().split("\n").map(numbers).filter((row) => row.length);
  if (rows.length !== 3) throw new Error(`The bvec file has ${rows.length} rows; FSL's layout has 3 (x, y, z).`);
  if (rows.some((row) => row.length !== bvals.length)) throw new Error("The bval and bvec files list different numbers of volumes.");
  if (frames !== undefined && bvals.length !== frames) throw new Error(`The series has ${frames} volumes but the gradient files list ${bvals.length}.`);
  if (bvals.some((b) => !Number.isFinite(b) || b < 0)) throw new Error("The bval file has a value that is not a non-negative number.");
  return { bvals, bvecs: bvals.map((_, k) => [rows[0][k], rows[1][k], rows[2][k]]) };
}

/** Shells as nm_dwi_detect_shells finds them: [{ b (rounded mean), count }], ascending. */
export function detectShells(bvals, tolerance = SHELL_TOLERANCE) {
  const sorted = [...bvals].sort((a, b) => a - b);
  const shells = [];
  let anchor = sorted[0];
  let sum = 0;
  let count = 0;
  for (const b of sorted) {
    if (b - anchor <= tolerance) {
      sum += b;
      count++;
    } else {
      shells.push({ b: Math.floor(sum / count + 0.5), count });
      anchor = b;
      sum = b;
      count = 1;
    }
  }
  if (count) shells.push({ b: Math.floor(sum / count + 0.5), count });
  return shells;
}

/** The acquired non-zero shell nearest `want` (d04's target_shell), or null. */
export function nearestShell(shells, want) {
  let best = null;
  for (const shell of shells) {
    if (shell.b < B0_THRESHOLD) continue;
    if (!best || Math.abs(shell.b - want) < Math.abs(best.b - want)) best = shell;
  }
  return best;
}

/** Indices of the volumes within `tolerance` of any of `shellValues` (nm_dwi_vol_indices). */
export function volumesOf(bvals, shellValues, tolerance = SHELL_TOLERANCE) {
  return bvals.flatMap((b, k) => (shellValues.some((s) => Math.abs(b - s) <= tolerance) ? [k] : []));
}

/** The first b = 0 volume (nm_dwi_first_b0), or -1. */
export const firstB0 = (bvals) => bvals.findIndex((b) => b < B0_THRESHOLD);

/**
 * What the series supports: the DTI volumes (b0 + the shell nearest 1000) and, when both shells
 * near 1000 and 2000 are distinct and have ≥ 12 directions, the NODDI volumes (b0 + both).
 * `noddiError` says why NODDI is not possible.
 */
export function planFits(bvals) {
  const shells = detectShells(bvals);
  const b0 = shells.find((s) => s.b < B0_THRESHOLD);
  if (!b0) throw new Error(`The series has no volume with b < ${B0_THRESHOLD}.`);
  const dti = nearestShell(shells, DTI_SHELL);
  if (!dti) throw new Error("The series has no diffusion-weighted shell, so no tensor can be fitted.");
  const plan = { shells, b0: b0.b, dtiShell: dti.b, dtiVolumes: volumesOf(bvals, [b0.b, dti.b]), noddiShells: null, noddiVolumes: null, noddiError: null };
  const noddi = NODDI_SHELLS.map((want) => nearestShell(shells, want));
  if (noddi[0] === noddi[1]) plan.noddiError = `NODDI needs two shells (near b = ${NODDI_SHELLS.join(" and ")}); the series has one.`;
  else if (noddi.some((s) => s.count < NODDI_MIN_DIRECTIONS)) plan.noddiError = `NODDI needs ≥ ${NODDI_MIN_DIRECTIONS} directions on each shell (b = ${noddi.map((s) => `${s.b}: ${s.count}`).join(", ")}).`;
  else {
    plan.noddiShells = noddi.map((s) => s.b);
    plan.noddiVolumes = volumesOf(bvals, [b0.b, ...plan.noddiShells]);
  }
  return plan;
}

/** b-values rounded to the nearest of `shellValues`, as AMICO's fsl2scheme(bStep=shells) does. */
export function roundToShells(bvals, shellValues) {
  return bvals.map((b) => shellValues.reduce((best, s) => (Math.abs(b - s) < Math.abs(b - best) ? s : best)));
}

/** FSL bval/bvec text for the given volumes (all volumes when `indices` is omitted). */
export function gradientText(bvals, bvecs, indices = bvals.map((_, k) => k)) {
  return {
    bval: `${indices.map((k) => bvals[k]).join(" ")}\n`,
    bvec: `${[0, 1, 2].map((axis) => indices.map((k) => bvecs[k][axis]).join(" ")).join("\n")}\n`,
  };
}

/** eddy's rotated bvecs text (3 rows) → [n][3]. */
export function parseBvecs(text) {
  const rows = text.trim().split("\n").map(numbers).filter((row) => row.length);
  return rows[0].map((_, k) => [rows[0][k], rows[1][k], rows[2][k]]);
}

/**
 * d01's pad_if_odd: an odd slice count gets one empty slice below the first (fslroi from z = -1),
 * so the grid's origin moves down one slice. Even counts are returned unchanged.
 */
export function padOddSlices(volume) {
  const [nx, ny, nz] = volume.dims;
  if (nz % 2 === 0) return volume;
  const slice = nx * ny;
  const n = voxelCount(volume);
  const frames = volume.frames ?? 1;
  const out = new Float32Array((n + slice) * frames);
  for (let f = 0; f < frames; f++) out.set(volume.data.subarray(f * n, (f + 1) * n), f * (n + slice) + slice);
  const affine = volume.affine.map((row) => [...row]);
  for (let r = 0; r < 3; r++) affine[r][3] -= volume.affine[r][2];
  return { dims: [nx, ny, nz + 1], affine, frames, data: out };
}

/** BIDS PhaseEncodingDirection → topup's acqp vector, in FSL's voxel axes (nm_dwi_pe_to_vector). */
export function peVector(code) {
  const match = /^([ijk])(-?)$/.exec(code ?? "");
  if (!match) throw new Error(`Phase-encoding direction ${code} is not one of i, i-, j, j-, k, k-.`);
  const vector = [0, 0, 0];
  vector["ijk".indexOf(match[1])] = match[2] ? -1 : 1;
  return vector;
}

/** The first b0 of a series, as one frame. */
export function firstB0Volume(volume, bvals) {
  const k = firstB0(bvals);
  if (k < 0) throw new Error(`The series has no volume with b < ${B0_THRESHOLD}.`);
  return selectFrames(volume, [k]);
}

/** Frame 0 of a series with no gradient table (a b0-only reverse-PE image). */
export const leadingFrame = (volume) => withData(volume, volume.data.slice(0, voxelCount(volume)));
