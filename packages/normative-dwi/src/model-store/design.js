// The one model design the kernel implements (predictor/kernel.js), checked
// against a marker group's metadata before any parameter is read. A store
// fitted with a different PCNtoolkit configuration must be refused, not
// silently mis-scored. The design is nm_pipeline's SynthSeg family
// (src/normative/n01_design.py): per voxel a cubic B-spline in each covariate
// it uses (Age, log probCSF, log probWM), an intercept and one-hot fixed
// batch effects; heteroskedastic noise linear in every covariate; a
// reparametrised SinhArcsinh warp.
import { COVARIATES } from "../model.js";

const REGRESSION = {
  type: "BLR",
  warp_name: "warpsinharcsinh",
  warp_reparam: true,
  heteroskedastic: true,
  fixed_effect: true,
  fixed_effect_slope: false,
  fixed_effect_var: false,
  ard: false,
  n_gamma: 2,
};

const BSPLINE = { basis_name: "bspline", degree: 3, include_linear: false };

// Options a writer may leave out: absent means PCNtoolkit's default, which is
// the value the kernel needs. Every other expected key must be present.
const ABSENT_MEANS = {
  fixed_effect_slope: false,
  fixed_effect_var: false,
  ard: false,
  include_linear: false,
  y_transform: null,
  transfered: false,
  basis_column: 0,
};

function mismatches(actual, expected, prefix) {
  const value = (key) => (actual && key in actual ? actual[key] : ABSENT_MEANS[key]);
  return Object.entries(expected)
    .filter(([key, wanted]) => value(key) !== wanted)
    .map(([key, wanted]) => `${prefix}${key} is ${actual && key in actual ? JSON.stringify(actual[key]) : "missing"}, expected ${JSON.stringify(wanted)}`);
}

/** Throws unless the marker group was fitted with the design kernel.js implements. */
export function checkDesign(marker, attrs) {
  const mean = attrs.basis_mean ?? {};
  const part = mean.basis_function === "CompositeBasis" ? mean.part : mean;
  const problems = [
    ...mismatches(attrs.regression, REGRESSION, "regression."),
    // A transferred model shifts and scales its predictions per batch level
    // (BLR.predictive_ys_s2); the kernel does not.
    ...mismatches(attrs.regression_state, { transfered: false }, "regression_state."),
    ...mismatches(part, BSPLINE, "basis_mean."),
    ...mismatches(attrs.basis_var, { basis_name: "linear", basis_column: 0 }, "basis_var."),
    ...mismatches(attrs, { inscaler: "standardize", outscaler: "standardize", y_transform: null }, ""),
  ];
  const covariates = attrs.covariates ?? [];
  if (covariates[0] !== "Age" || covariates.some((c) => !COVARIATES.includes(c)) || new Set(covariates).size !== covariates.length) {
    problems.push(`covariates are ${JSON.stringify(covariates)}, expected Age first, then any of ${COVARIATES.slice(1).join(", ")}`);
  }
  const dims = attrs.batch_effect_dims ?? [];
  if (!dims.includes("Sex")) problems.push(`batch effects are ${JSON.stringify(dims)}, expected Sex among them`);
  for (const column of attrs.be_level_columns ?? []) {
    if (!dims.includes(column.split("=", 1)[0])) problems.push(`level column ${column} names no batch effect`);
  }
  if (problems.length) throw new Error(`${marker}: unsupported model design (${problems.join("; ")})`);
}

/**
 * The batch levels nm_pipeline's --mode apply scores a new subject at when
 * the store knows none of the subject's own (n01_transfer_models.py,
 * relabel_unknown_batch): the subject's sex, and for every other batch
 * effect the level with the most training rows summed over the modelled
 * voxels (ties: the first level name in sorted order). For the UK Biobank
 * models that is Scanner=cheadle, Sequence=UKB.
 */
export function applyLevels(beLevelColumns, levelTotals, sex) {
  const best = {};
  beLevelColumns.forEach((column, c) => {
    const [effect, level] = column.split(/=(.*)/s);
    if (effect === "Sex") return;
    const current = best[effect];
    const total = levelTotals[c];
    if (!current || total > current.total || (total === current.total && level < current.level)) best[effect] = { level, total };
  });
  return { Sex: sex, ...Object.fromEntries(Object.entries(best).map(([effect, { level }]) => [effect, level])) };
}
