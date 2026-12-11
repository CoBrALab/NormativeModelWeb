// Fixture voxels (validation/make_synthetic_reference.py, validation/make_fixtures.py)
// → a marker model as the store reader gives it, every voxel in one block.
const num = (x) => (x === null ? Number.NaN : x);
const flat = (records, key, Type) => Type.from(records.flatMap((r) => [r.params[key]].flat(2).map(num)));

/** Pack fixture voxels into one marker model, row v = records[v]. */
export function fixtureModel(doc, records = doc.voxels) {
  const { dims, covariates, batch_effect_dims: batchEffectDims, be_level_columns: beLevelColumns } = doc.family;
  const block = {
    start: 0,
    stop: records.length,
    hasModel: Uint8Array.from(records.map((r) => (r.params.has_model ? 1 : 0))),
    covUsed: flat(records, "cov_used", Uint8Array),
    nWeights: flat(records, "n_weights", Int16Array),
    nVarWeights: flat(records, "n_var_weights", Int16Array),
    m: flat(records, "m", Float64Array),
    aTriu: flat(records, "A_triu", Float64Array),
    hyp: flat(records, "hyp", Float64Array),
    meanKnots: flat(records, "mean_knots", Float64Array),
    inscaler: flat(records, "inscaler", Float64Array),
    outscaler: flat(records, "outscaler", Float64Array),
    beMap: flat(records, "be_map", Int16Array),
    covRanges: flat(records, "cov_ranges", Float64Array),
  };
  const counts = flat(records, "be_counts", Float64Array);
  const levelTotals = new Float64Array(beLevelColumns.length);
  records.forEach((_, v) => beLevelColumns.forEach((_, c) => (levelTotals[c] += block.hasModel[v] ? counts[v * beLevelColumns.length + c] : 0)));
  return {
    marker: doc.marker,
    nVox: records.length,
    D: dims.D,
    nHyp: dims.n_hyp,
    nCov: dims.n_cov,
    nKnots: dims.n_knots,
    nBe: beLevelColumns.length,
    covariates,
    batchEffectDims,
    beLevelColumns,
    levelTotals,
    block,
    async *blocks() {
      yield block;
    },
  };
}

/** A fixture case as the kernel's subject, for one voxel scored alone. */
export function caseSubject(c) {
  return {
    age: c.age,
    levels: { Sex: c.sex, Scanner: c.scanner, Sequence: c.sequence },
    tissue: { probCSF: [num(c.probCSF)], probWM: [num(c.probWM)] },
  };
}
