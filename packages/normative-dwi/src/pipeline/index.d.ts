import type { Volume } from "./volume.js";

export { readVolume, writeNifti } from "./volume.js";
export type { Volume } from "./volume.js";

export type StepId = "t1-mask" | "t1-n4" | "t1-denoise" | "t1-segment" | "dwi-field" | "dwi-correct" | "dwi-fit" | "register-fa" | "register-ukb" | "resample";
/** The steps in order, with weights (about a tenth of each step's seconds in the browser) for one overall progress fraction. */
export const STEPS: ReadonlyArray<{ id: StepId; label: string; weight: number }>;
export type Correction = "reverse" | "syn" | "none";
/** The susceptibility corrections: from a reverse-PE b0 (PyHySCO), from the T1 (SyN-SDC), or none. */
export const CORRECTIONS: readonly Correction[];

export interface RawInputs {
  /** NIfTI bytes. */
  t1: Uint8Array;
  /** NIfTI bytes; bval and bvec as FSL text. */
  dwi: Uint8Array;
  bval: string;
  bvec: string;
  /** BIDS code: i, i-, j, j-, k or k-. */
  phaseEncodingDirection: string;
  /** Seconds; needed by the "reverse" and "syn" corrections. */
  totalReadoutTime: number | null;
  correction: Correction;
  /** NIfTI bytes of the reverse-PE image on the series' grid, for "reverse" (its first b0 is used). */
  reverseB0?: Uint8Array;
  /** The reverse image's bval text; without it, its frame 0 is taken as the b0. */
  reverseBval?: string;
}

/** NIfTI bytes of the UK Biobank templates. */
export interface RawTemplates {
  t1: Uint8Array;
  fa: Uint8Array;
  t1_2mm: Uint8Array;
  mask: Uint8Array;
}

/**
 * The injected tools. validation/raw-pipeline/node-tools.mjs is the Node set and
 * apps/normative-dwi/src/raw/browser-tools.js the browser set. Images go in and out as NIfTI bytes or
 * voxel arrays, as each signature says.
 */
export interface RawTools {
  /** The greedy-rs WebAssembly module (@neurodesk/greedy): registration and reslicing. */
  greedy: any;
  /** With a GPU buffer limit (the browser): SynthSeg's padded-voxel limit, so the T1 is cropped for it. */
  synthsegMaxVoxels?: number;
  /** SynthSeg's voxel size, for testing on small GPUs only (default 1). */
  synthsegVoxelSizeMm?: number;
  /** The brain mask (no CSF) on the volume's grid. */
  synthstrip(volume: Volume): Promise<ArrayLike<number>>;
  n4(image: Uint8Array, weight: Uint8Array): Promise<Uint8Array>;
  denoise(image: Uint8Array, options: { noiseModel: "Rician" | "Gaussian" }): Promise<Uint8Array>;
  /** P(GM), P(WM) and P(CSF) as NIfTI bytes on SynthSeg's grid. */
  synthseg(image: Uint8Array): Promise<{ gm: Uint8Array; wm: Uint8Array; csf: Uint8Array }>;
  bet(volume: Volume, fractionalIntensity: number): Promise<Float32Array>;
  /** The field in Hz on the series' grid. */
  fieldFromReverse(options: { image1: Float32Array; image2: Float32Array; dims: number[]; voxel: number[]; phaseEncodingDirection: string; totalReadoutTime: number }): Promise<Float32Array>;
  fieldFromT1(options: { dwi: Uint8Array; bval: string; bvec: string; t1: Uint8Array; t1Mask: Uint8Array; phaseEncodingDirection: string; totalReadoutTime: number }): Promise<Float32Array>;
  shoreline(options: { files: Record<string, Uint8Array | string>; args: string[] }): Promise<any>;
  fitDti(options: { volume: Volume; bvals: number[]; bvecs: number[][]; mask: Float32Array }): Promise<{ FA: Float32Array; MD: Float32Array }>;
  fitNoddi(options: { volume: Volume; bvals: number[]; bvecs: number[][]; mask: Float32Array }): Promise<{ ICVF: Float32Array; ISOVF: Float32Array; OD: Float32Array }>;
}

export type UkbMapName = "FA" | "MD" | "ICVF" | "ISOVF" | "OD" | "probCSF" | "probWM" | "mask" | "t1";

export interface RawResult {
  /** UK Biobank 2 mm maps (ICVF, ISOVF and OD only with NODDI's shells). */
  maps: Partial<Record<UkbMapName, Volume>>;
  /** Named volumes, NIfTI bytes and transform texts, for QC and validation. */
  intermediate: Record<string, Volume | Uint8Array | string>;
  plan: unknown;
  /** Seconds per step. */
  timings: Partial<Record<StepId, number>>;
  shorelineLog: unknown;
}

/** Runs the whole pipeline. Every input is checked before the first tool runs. */
export function runRawPipeline(options: {
  inputs: RawInputs;
  templates: RawTemplates;
  tools: RawTools;
  onStep?: (id: StepId, state: "start" | "done", seconds?: number) => void;
  onLog?: (line: string) => void;
  signal?: AbortSignal;
}): Promise<RawResult>;

/** greedy's initial-matrix text: identity rotation, translation com(moving) − com(fixed). */
export function comInit(fixedMask: Volume, movingMask: Volume): string;
/** numpy.percentile(|x[mask]|, q) with linear interpolation. */
export function maskedPercentile(values: ArrayLike<number>, mask: ArrayLike<number>, q: number): number;
/** nm_denoise: scale to 1000 / p99(|x|) in the mask, DenoiseImage Gaussian, scale back. */
export function nmDenoise(volume: Volume, mask: Volume, denoise: RawTools["denoise"]): Promise<Volume>;
export function resampleToUkb(options: Record<string, unknown>): Promise<Partial<Record<UkbMapName, Volume>>>;
export function faInT1(fa: Volume, rigid: string, t1: Volume, t1Mask: Volume, tools: RawTools): Promise<Volume>;
/** The reverse-PE image's first b0, padded as the series is; throws unless it is on the series' grid. */
export function reverseFirstB0(reverseRaw: Volume, bvalText: string | undefined, dwi: Volume): Volume;
