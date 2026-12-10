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

/**
 * A level column's batch effect and level ("Scanner=cheadle"), or null when
 * it has no "=" or the effect or the level is empty.
 */
export function parseLevelColumn(column) {
  const at = column.indexOf("=");
  return at <= 0 || at === column.length - 1 ? null : { effect: column.slice(0, at), level: column.slice(at + 1) };
}

/**
 * Throws unless a marker's sizes fit the kernel's arrays: a cubic B-spline
 * needs at least 2 × (degree + 1) knots (degree + 1 basis functions), and hyp
 * holds a variance weight per covariate and the intercept, then γ0, γ1 and
 * log α.
 */
export function checkSizes(marker, { nCov, nHyp, nKnots }) {
  const problems = [];
  const knots = 2 * (BSPLINE.degree + 1);
  if (!(nKnots >= knots)) problems.push(`n_knots is ${nKnots}, expected at least ${knots}`);
  if (!(nHyp >= nCov + 4)) problems.push(`n_hyp is ${nHyp}, expected at least ${nCov + 4} for ${nCov} covariates`);
  if (problems.length) throw new Error(`${marker}: unsupported model sizes (${problems.join("; ")})`);
}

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
    const parsed = parseLevelColumn(column);
    if (!parsed) problems.push(`level column ${column} is not effect=level`);
    else if (!dims.includes(parsed.effect)) problems.push(`level column ${column} names no batch effect`);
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
    const parsed = parseLevelColumn(column);
    if (!parsed) throw new Error(`level column ${column} is not effect=level`);
    const { effect, level } = parsed;
    if (effect === "Sex") return;
    const current = best[effect];
    const total = levelTotals[c];
    if (!current || total > current.total || (total === current.total && level < current.level)) best[effect] = { level, total };
  });
  return { Sex: sex, ...Object.fromEntries(Object.entries(best).map(([effect, { level }]) => [effect, level])) };
}
