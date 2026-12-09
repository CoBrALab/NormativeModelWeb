export const MARKERS: readonly ["FA", "MD", "ICVF", "ISOVF", "OD"];
export type Marker = (typeof MARKERS)[number];
/** Markers scored only where another marker's map is a number other than 0 (ISOVF: where FA is). */
export const FIELD_OF_VIEW: Readonly<Partial<Record<Marker, Marker>>>;

/** Every covariate a voxel model may use, in the store's n_cov order. */
export const COVARIATES: readonly ["Age", "probCSF", "probWM"];
export type Covariate = (typeof COVARIATES)[number];
export const TISSUE_COVARIATES: readonly ["probCSF", "probWM"];
export type TissueCovariate = (typeof TISSUE_COVARIATES)[number];
/** A tissue probability p enters the model as log(p + LOG_OFFSET). */
export const LOG_OFFSET: number;

export type Sex = "female" | "male";

/**
 * The subject's age (years) and sex as entered. Age is a covariate; sex picks
 * the subject's level of the Sex batch effect (sexLevel).
 */
export interface Covariates {
  age: number;
  sex: Sex;
}

/** Store batch-effect level for a sex ("Sex=0" is female in the UK Biobank models). */
export function sexLevel(sex: Sex): string;
/** Bit of a covariate in an out-of-range mask: Age 1, probCSF 2, probWM 4. */
export function covariateBit(name: Covariate): number;

/** Template space: the grid every map and voxel model lives on. */
export interface Grid {
  /** Array shape in store (C) order. */
  shape: readonly [number, number, number];
  /** Store voxel index (i, j, k in store order) → world mm, row-major 4×4. */
  affine: Float64Array;
  /** Store voxel index of each modelled-grid row, nVox × 3 (store order). */
  ijk: Int32Array;
  nVox: number;
}

/**
 * The voxel models of voxels [start, stop), struct-of-arrays, row r = store
 * voxel start + r. Layout and meaning follow nmzarr format 0.3
 * (nm_pipeline docs/nmzarr/reference/format.md); rows are padded to D.
 */
export interface MarkerBlock {
  start: number;
  stop: number;
  hasModel: Uint8Array;
  /** Which of the store's covariates each voxel uses, × nCov. */
  covUsed: Uint8Array;
  /** Mean and variance design widths actually used. */
  nWeights: Int16Array;
  nVarWeights: Int16Array;
  /** Posterior mean weights, × D. */
  m: Float64Array;
  /** Posterior precision, upper triangle row-major, × D(D+1)/2. */
  aTriu: Float64Array;
  /** [w_var (nUsed + 1), γ0, γ1, log α], padded, × nHyp. */
  hyp: Float64Array;
  /** Mean B-spline knots per covariate, × nCov × nKnots. */
  meanKnots: Float64Array;
  /** Covariate scalers [mean, sd, min, max], × nCov × 4. */
  inscaler: Float64Array;
  /** Response scaler [mean, sd, min, max], × 4. */
  outscaler: Float64Array;
  /** Design column of each batch-effect level within its effect's block, −1 where the voxel never saw it; × nBe. */
  beMap: Int16Array;
  /** Training range of each covariate [min, max] (tissue on the log scale), × nCov × 2. */
  covRanges: Float64Array;
}

/** One marker's voxel models, streamed in blocks. */
export interface MarkerModel {
  marker: string;
  nVox: number;
  D: number;
  nHyp: number;
  nKnots: number;
  nCov: number;
  nBe: number;
  covariates: readonly string[];
  /** Batch effects in design order, e.g. ["Sex", "Scanner", "Sequence"]. */
  batchEffectDims: readonly string[];
  /** Level names in be_map column order, e.g. ["Scanner=cheadle", …, "Sex=1"]. */
  beLevelColumns: readonly string[];
  /** Training rows of each level, summed over modelled voxels (be_counts). */
  levelTotals: Float64Array;
  blocks(options?: { signal?: AbortSignal; onProgress?: (fraction: number) => void }): AsyncIterable<MarkerBlock>;
}

/** The subject as the kernel scores them. */
export interface Subject {
  age: number;
  /** Level per batch effect, e.g. {Sex: "0", Scanner: "cheadle", Sequence: "UKB"}. */
  levels: Record<string, string>;
  /** probCSF and probWM per store voxel. */
  tissue?: Partial<Record<TissueCovariate, ArrayLike<number>>>;
}

export interface ScoreCounts {
  scored: number;
  /** Modelled voxels with a value but a covariate with no finite value. */
  missingCovariate: number;
  /** Modelled voxels never trained at the subject's levels. */
  unknownLevel: number;
  /** Scored voxels where each covariate was clamped into the training range. */
  clamped: Record<Covariate, number>;
}

export interface ZmapResult {
  /** Z-score per store voxel; 0 where not valid. */
  z: Float64Array;
  /** 1 where the voxel was scored. */
  valid: Uint8Array;
  /** covariateBit bits of the covariates clamped at each scored voxel. */
  outside: Uint8Array;
  counts: ScoreCounts;
}
