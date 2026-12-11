import type { Covariates, Marker, ScoreCounts, TissueCovariate } from "./model.js";
import type { DirectoryLike } from "./model-store/directory-store.js";
import type { ModelStore } from "./model-store/index.js";

/** A DirectoryLike over a local folder. */
export function folderDirectory(path: string, name?: string): DirectoryLike;
/** Open the nmzarr model store in a local folder. */
export function openFolderStore(path: string): Promise<ModelStore>;
/** The marker of each map: from `markers` (keyed by the path as given, or its file name; a marker or an alias), else from the file name. */
export function mapMarkers(maps: readonly string[], markers?: Record<string, string>): { path: string; marker: Marker }[];

export interface ScoredFile {
  input: string;
  marker: Marker;
  output: string;
  /** The out-of-range mask written next to it. */
  outside: string;
  scored: number;
  levels: Record<string, string>;
  counts: ScoreCounts;
}

/**
 * Score each map against the store and write OUTPUT/<MARKER>_zscore.nii.gz
 * and OUTPUT/<MARKER>_outside_range.nii.gz. `tissue` gives the paths of the
 * probCSF and probWM maps.
 * Every input is checked before any is scored, and the z-maps are written only
 * once every map is scored: a run that fails leaves nothing behind. An existing
 * file is never overwritten.
 */
export function scoreFiles(options: {
  store: string;
  maps: readonly string[];
  markers?: Record<string, string>;
  tissue: Record<TissueCovariate, string>;
  covariates: Covariates;
  output: string;
  onStatus?: (message: string) => void;
}): Promise<{ store: string; family: string; covariates: Covariates; files: ScoredFile[] }>;

/** Score a generated store and map in a temporary folder and check the written z-map against the float64 kernel. */
export function checkInstallation(): Promise<{ ok: true; node: string; voxels: number; scored: number }>;
