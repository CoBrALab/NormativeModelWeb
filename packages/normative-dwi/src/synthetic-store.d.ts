import type { Marker, MarkerBlock, MarkerModel, TissueCovariate } from "./model.js";

/** A model with random parameters on a small grid, shaped like nm_pipeline's SynthSeg design (not fitted to anything). */
export interface SyntheticModel {
  shape: [number, number, number];
  mask: Uint8Array;
  ijk: Int32Array;
  nVox: number;
  /** Store voxel index → world mm, row-major 4×4. */
  affine: number[];
  markers: Marker[];
  /** Per marker: the store's rows (MarkerBlock without start/stop), plus gamma and beCounts. */
  params: Record<string, Omit<MarkerBlock, "start" | "stop"> & { gamma: Float64Array; beCounts: Int32Array }>;
}

export const SYNTHETIC_MARKERS: Marker[];
export const SYNTHETIC_FAMILY: string;
export const SYNTHETIC_COVARIATES: string[];
export const SYNTHETIC_LEVEL_COLUMNS: string[];
export const SHARD_VOXELS: number;
export const CHUNK_VOXELS: number;

/** A float32 NIfTI-1 image in memory. dims [nx, ny, nz]; affine 4 rows; data indexed x-fastest. */
export function makeNifti(dims: readonly number[], affine: readonly (readonly number[])[], data: ArrayLike<number>, options?: { voxOffset?: number }): Uint8Array;
/** Deterministic PRNG (mulberry32) and a normal sampler. */
export function random(seed: number): { uniform(): number; normal(): number };
export function syntheticModel(options?: { shape?: [number, number, number]; seed?: number; markers?: Marker[] }): SyntheticModel;
/** Write the model as an nmzarr store folder, sharded and compressed like the real store; returns the folder. */
export function writeSyntheticStore(dir: string, model: SyntheticModel, options?: { whole?: string[] }): Promise<string>;
/** A map of one marker on the model's grid, written in one of three layouts, with its values in store voxel order. */
export function syntheticMap(model: SyntheticModel, marker: Marker, seed?: number, layout?: "ras" | "minc" | "las"): { bytes: Uint8Array; y: Float64Array };
/** probCSF and probWM maps on the model's grid (a few 0, a few slightly negative), with their values in store voxel order. */
export function syntheticTissue(model: SyntheticModel, seed?: number, layout?: "ras" | "minc" | "las"): Record<TissueCovariate, { bytes: Uint8Array; p: Float64Array }>;
/** Store voxel at a world position (mm) of the model's grid, or -1. */
export function storeVoxelAt(model: SyntheticModel, mm: readonly [number, number, number]): number;
/** The store's models of one marker as the store reader gives them, in one block. */
export function syntheticParams(model: SyntheticModel, marker: Marker): MarkerModel;
