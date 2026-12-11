import type { MarkerBlock, MarkerModel, Subject, ZmapResult } from "../model.js";

/**
 * Evaluate the 4 nonzero cubic B-spline basis functions at x into `out` and
 * return the index of the first one (end pieces extended outside the base interval).
 */
export function bsplineBasis(knots: Float64Array, offset: number, nKnots: number, x: number, out: Float64Array, left: Float64Array, right: Float64Array): number;
/** Cholesky factor of the leading n×n block of one voxel's precision A (D×D upper triangle at aTriu[offset…]) into the lower triangle of L (n×n, row-major). */
export function choleskyLower(aTriu: ArrayLike<number>, offset: number, D: number, L: Float64Array, n?: number): void;
/** Per batch effect, in design order: the subject's level column and the effect's columns. Throws when the store lacks a level. */
export function levelColumns(model: Pick<MarkerModel, "batchEffectDims" | "beLevelColumns">, levels: Record<string, string>): { effect: string; chosen: number; columns: number[] }[];
/** Voxels scored between checks for cancellation in zmapCpu. */
export const BLOCK: number;
/** A scorer for one subject and marker: score() each block (or part of one), then result(). */
export function createScorer(model: MarkerModel, subject: Subject, y: ArrayLike<number>): {
  score(block: MarkerBlock, from?: number, to?: number): void;
  result(): ZmapResult;
};
/** Z-scores of `y` (one value per store voxel), streaming the marker's blocks and yielding so `signal` can cancel. */
export function zmapCpu(model: MarkerModel, subject: Subject, y: ArrayLike<number>, options?: { signal?: AbortSignal; onProgress?: (fraction: number) => void }): Promise<ZmapResult>;
