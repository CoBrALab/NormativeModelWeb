// One map scored against its marker's voxel models: the steps the web app and
// the command line share, so their z-maps cannot drift apart.
import { clampingNotices } from "./config.js";
import { sexLevel, TISSUE_COVARIATES } from "./model.js";
import { applyLevels } from "./model-store/design.js";
import { zmapCpu } from "./predictor/kernel.js";
import { gatherToStore, gridMapping, scatterMaskToNifti, scatterToNifti } from "./subject-image/index.js";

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
 * Throws GridMismatchError when the map is not on the store's grid.
 */
export async function scoreMap({ store, map, marker, covariates, tissue, signal, onStatus, onLoadProgress }) {
  const mapping = gridMapping(map, store.grid);
  onStatus?.(`Reading ${marker} models…`);
  const model = await store.loadMarker(marker, { signal });
  const levels = applyLevels(model.beLevelColumns, model.levelTotals, sexLevel(covariates.sex));
  onStatus?.(`Scoring ${marker}…`);
  const { z, valid, outside, counts } = await zmapCpu(model, { age: covariates.age, levels, tissue }, gatherToStore(map, mapping), { signal, onProgress: onLoadProgress });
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
    notices: clampingNotices(covariates, counts),
    nifti: scatterToNifti(z, valid, mapping, map, description),
    outsideNifti: scatterMaskToNifti(outside, valid, mapping, map, `covariates clamped (1 age, 2 CSF, 4 WM), ${marker}`),
  };
}
