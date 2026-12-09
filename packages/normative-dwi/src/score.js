// One map scored against its marker's voxel models: the steps the web app and
// the command line share, so their z-maps cannot drift apart.
import { clampingNotices, skippedNotices } from "./config.js";
import { FIELD_OF_VIEW, sexLevel, TISSUE_COVARIATES } from "./model.js";
import { applyLevels } from "./model-store/design.js";
import { zmapCpu } from "./predictor/kernel.js";
import { gatherToStore, gridMapping, scatterMaskToNifti, scatterToNifti } from "./subject-image/index.js";

/** A marker in which no voxel could be scored (every voxel unmodelled, empty, or missing a covariate or level). */
export class NothingScoredError extends Error {
  constructor(message) {
    super(message);
    this.name = "NothingScoredError";
  }
}

/** The descrip a z-map NIfTI carries (≤ 79 characters for the store families in use). */
export const zmapDescription = (family, marker, covariates) => `normative z (${family} ${marker}, age ${covariates.age}, ${covariates.sex})`;

/**
 * The subject's tissue probabilities (probCSF and probWM maps, on the store's
 * grid like the marker maps) in store voxel order. Throws GridMismatchError
 * when a map is not on the grid.
 */
export function tissueOnGrid(grid, maps) {
  return Object.fromEntries(TISSUE_COVARIATES.map((name) => {
    const map = maps?.[name];
    if (!map) throw new Error(`The ${name} map is required: the models use the tissue probabilities as covariates`);
    return [name, gatherToStore(map, gridMapping(map, grid))];
  }));
}

/**
 * Score one map. `tissue` is tissueOnGrid's result. The subject is scored at
 * their sex and, for every other batch effect, at the level nm_pipeline's
 * --mode apply would use for a site the store does not know (applyLevels).
 * A marker in FIELD_OF_VIEW (ISOVF) also needs `fieldOfView`, the named map of
 * the same session (FA), and is missing where that map is 0 or not a
 * number, as the kernel treats a map's own missing values.
 * Throws GridMismatchError when a map is not on the store's grid, and
 * NothingScoredError when no voxel could be scored.
 */
export async function scoreMap({ store, map, marker, covariates, tissue, fieldOfView, signal, onStatus, onLoadProgress }) {
  const mapping = gridMapping(map, store.grid);
  const y = gatherToStore(map, mapping);
  const needed = FIELD_OF_VIEW[marker];
  if (needed) {
    if (!fieldOfView) throw new Error(`${marker} needs the ${needed} map of the same session: it is scored only where ${needed} is not 0`);
    const inside = gatherToStore(fieldOfView, gridMapping(fieldOfView, store.grid));
    for (let v = 0; v < y.length; v++) if (inside[v] === 0 || !Number.isFinite(inside[v])) y[v] = 0;
  }
  onStatus?.(`Reading ${marker} models…`);
  const model = await store.loadMarker(marker, { signal });
  const levels = applyLevels(model.beLevelColumns, model.levelTotals, sexLevel(covariates.sex));
  onStatus?.(`Scoring ${marker}…`);
  const { z, valid, outside, counts } = await zmapCpu(model, { age: covariates.age, levels, tissue }, y, { signal, onProgress: onLoadProgress });
  if (!counts.scored) {
    const why = skippedNotices(counts).join("; ") || "the map has no value at any modelled voxel";
    throw new NothingScoredError(`${marker}: no voxel could be scored (${why})`);
  }
  const description = zmapDescription(store.family, marker, covariates);
  return {
    marker,
    mapping,
    z,
    valid,
    outside,
    scored: counts.scored,
    counts,
    levels,
    notices: [...skippedNotices(counts), ...clampingNotices(covariates, counts)],
    nifti: scatterToNifti(z, valid, mapping, map, description),
    outsideNifti: scatterMaskToNifti(outside, valid, mapping, map, `covariates clamped (1 age, 2 CSF, 4 WM), ${marker}`),
  };
}
