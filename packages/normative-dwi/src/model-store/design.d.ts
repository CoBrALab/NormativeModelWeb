/** A level column's batch effect and level ("Scanner=cheadle"), or null when it has no "=" or the effect or the level is empty. */
export function parseLevelColumn(column: string): { effect: string; level: string } | null;
/** Throws unless a marker's sizes fit the kernel's arrays (enough knots for a cubic B-spline, hyp wide enough for every covariate). */
export function checkSizes(marker: string, sizes: { nCov: number; nHyp: number; nKnots: number }): void;
/** Throws unless the marker group was fitted with the design kernel.js implements. */
export function checkDesign(marker: string, attrs: Record<string, unknown>): void;
/**
 * The levels nm_pipeline --mode apply scores a subject from an unknown site
 * at: their sex, and for every other batch effect the level with the most
 * training rows (ties to the lexically smaller level).
 */
export function applyLevels(beLevelColumns: readonly string[], levelTotals: ArrayLike<number>, sex: string): Record<string, string>;
