// Domain types shared by the store reader, the kernel and the image I/O
// (declared in model.d.ts). Vocabulary: see apps/normative-dwi/docs/GLOSSARY.md.

export const MARKERS = Object.freeze(["FA", "MD", "ICVF", "ISOVF", "OD"]);

/**
 * Markers scored only inside another marker's field of view: where that map is
 * exactly 0 the marker is missing (nm_pipeline m03_build_matrices.py). ISOVF
 * keeps small nonzero values outside the diffusion field of view. A value that
 * is not a number counts as missing too, as in any map; m03 would keep it,
 * but step 1's maps have none.
 */
export const FIELD_OF_VIEW = Object.freeze({ ISOVF: "FA" });

/**
 * Every covariate a voxel model may use, in the store's n_cov order. A tissue
 * probability p enters the model as log(p + LOG_OFFSET).
 */
export const COVARIATES = Object.freeze(["Age", "probCSF", "probWM"]);
export const TISSUE_COVARIATES = Object.freeze(["probCSF", "probWM"]);
export const LOG_OFFSET = 1e-6;

/** Store batch-effect level for a sex ("Sex=0" is female in the UK Biobank models). */
export function sexLevel(sex) {
  return sex === "female" ? "0" : "1";
}

/** Bit of a covariate in an out-of-range mask: Age 1, probCSF 2, probWM 4. */
export const covariateBit = (name) => 1 << COVARIATES.indexOf(name);
