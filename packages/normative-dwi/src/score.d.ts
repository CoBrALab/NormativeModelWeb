import type { Covariates, Marker, ScoreCounts, TissueCovariate } from "./model.js";
import type { ModelStore } from "./model-store/index.js";
import type { SubjectMap } from "./subject-image/index.js";

export interface ScoredMap {
  marker: Marker;
  /** Store voxel → flat index in the map. */
  mapping: Int32Array;
  /** Z per store voxel, 0 where not valid. */
  z: Float64Array;
  valid: Uint8Array;
  /** covariateBit bits of the covariates clamped per store voxel. */
  outside: Uint8Array;
  scored: number;
  counts: ScoreCounts;
  /** The batch-effect levels the subject was scored at. */
  levels: Record<string, string>;
  /** One line per clamped covariate. */
  notices: string[];
  /** The z-map on the map's own grid, .nii.gz bytes. */
  nifti: Uint8Array;
  /** The out-of-range mask (uint8 bits: 1 age, 2 CSF, 4 WM) on the map's grid, .nii.gz bytes. */
  outsideNifti: Uint8Array;
}

export function zmapDescription(family: string, marker: Marker, covariates: Covariates): string;

/** The probCSF and probWM maps in store voxel order; throws when one is missing or off the grid. */
export function tissueOnGrid(grid: ModelStore["grid"], maps: Partial<Record<TissueCovariate, SubjectMap>>): Record<TissueCovariate, Float64Array>;

/** Throws GridMismatchError when the map is not on the store's grid. */
export function scoreMap(options: {
  store: ModelStore;
  map: SubjectMap;
  marker: Marker;
  covariates: Covariates;
  /** tissueOnGrid's result. */
  tissue: Record<TissueCovariate, Float64Array>;
  signal?: AbortSignal;
  onStatus?: (message: string) => void;
  /** 0–1 while the marker is scored. */
  onLoadProgress?: (fraction: number) => void;
}): Promise<ScoredMap>;
