// Float64 z-score kernel (apps/normative-dwi/docs/adr/0003).
//
// Reproduces PCNtoolkit 1.4.0 BLR prediction (fork gdevenyi/PCNToolkit@4219457,
// not released; nm_pipeline src/normative/n01_blr.py) for nm_pipeline's
// SynthSeg design, nmzarr 0.3. A voxel uses Age and any of log probCSF and
// log probWM (cov_used); with x_p its covariates in use, in store order:
//
//   c_p  = clamp(raw_p, cov_ranges_p)       raw = age, or log(p + 1e-6) for a tissue
//                                           probability (nm_pipeline --mode apply)
//   x_p  = (c_p − in_m_p) / in_s_p
//   Φ    = [B(x_1) … B(x_n), 1, onehot(Sex), onehot(Scanner), …]
//   Φv   = [x_1 … x_n, 1]
//   b    = exp(γ1),  a = −γ0·b,  β = exp(Φv·w) / b²      hyp = [w, γ0, γ1, log α]
//   μ    = Φ·m,      s² = 1/β + Φ A⁻¹ Φᵀ               A = posterior precision
//   z    = (sinh(b·asinh((y − out_m)/out_s) − a) − μ) / √s²
//
// B is the cubic B-spline of the covariate's own knots (6 functions for the
// 4-knot basis). Each batch effect's one-hot block has a column per level the
// voxel was trained with (be_map ≥ 0), numbered by be_map. Rows are padded to
// the store's D; the padding (m = 0, A = identity) is never read.
import { COVARIATES, covariateBit, LOG_OFFSET } from "../model.js";
import { checkSizes, parseLevelColumn } from "../model-store/design.js";

const DEGREE = 3;

/**
 * Evaluate the DEGREE+1 nonzero cubic B-spline basis functions at x into `out`
 * and return the index of the first one. Outside the base interval the end
 * polynomial pieces are extended (scipy BSpline extrapolate=True).
 */
export function bsplineBasis(knots, offset, nKnots, x, out, left, right) {
  const nBasis = nKnots - DEGREE - 1;
  let i = DEGREE;
  while (i < nBasis - 1 && knots[offset + i + 1] <= x) i++;
  out[0] = 1;
  for (let j = 1; j <= DEGREE; j++) {
    left[j] = x - knots[offset + i + 1 - j];
    right[j] = knots[offset + i + j] - x;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      const temp = out[r] / (right[r + 1] + left[j - r]);
      out[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    out[j] = saved;
  }
  return i - DEGREE;
}

/**
 * Cholesky factor of the leading n×n block of one voxel's precision A (upper
 * triangle of the D×D matrix at aTriu[offset…], row-major) into the lower
 * triangle of the n×n row-major array L.
 */
export function choleskyLower(aTriu, offset, D, L, n = D) {
  for (let r = 0; r < n; r++) {
    const row = offset + r * D - (r * (r - 1)) / 2; // A[r][r] in the D×D upper triangle
    for (let c = r; c < n; c++) L[c * n + r] = aTriu[row + c - r];
  }
  for (let c = 0; c < n; c++) {
    let diag = L[c * n + c];
    for (let k = 0; k < c; k++) diag -= L[c * n + k] * L[c * n + k];
    diag = Math.sqrt(diag);
    L[c * n + c] = diag;
    for (let r = c + 1; r < n; r++) {
      let s = L[r * n + c];
      for (let k = 0; k < c; k++) s -= L[r * n + k] * L[c * n + k];
      L[r * n + c] = s / diag;
    }
  }
}

/**
 * For each batch effect in the design's column order, the level column the
 * subject's level is in and the columns of that effect. Throws when the store
 * has no such level.
 */
export function levelColumns(model, levels) {
  return model.batchEffectDims.map((effect) => {
    const columns = [];
    model.beLevelColumns.forEach((column, c) => parseLevelColumn(column)?.effect === effect && columns.push(c));
    const level = levels[effect];
    if (level === undefined) throw new Error(`No level given for batch effect ${effect}`);
    const chosen = model.beLevelColumns.indexOf(`${effect}=${level}`);
    if (chosen < 0) throw new Error(`Store has no batch-effect level ${effect}=${level}`);
    return { effect, chosen, columns };
  });
}

/** Voxels scored between checks for cancellation in zmapCpu (~5 ms of work). */
export const BLOCK = 4096;

/**
 * A scorer for one subject and one marker. `subject.levels` maps every batch
 * effect to the subject's level ({Sex: "0", Scanner: "cheadle", ...});
 * `subject.tissue` holds probCSF and probWM per store voxel. `y` holds the
 * map per store voxel.
 *
 * A voxel is scored when it is modelled, y is finite and nonzero (0 =
 * missing), every covariate of the store is finite, used by the voxel or not
 * (a probability whose log is not is missing; nm_pipeline drops the row), it
 * was trained at the subject's levels, and z is finite. Each
 * covariate is clamped into the voxel's training range, never extrapolated;
 * `outside` records which, as covariateBit bits.
 */
export function createScorer(model, subject, y) {
  const { nVox, D, nHyp, nCov, nKnots } = model;
  if (y.length !== nVox) throw new Error(`Expected ${nVox} values, got ${y.length}`);
  // Enough knots that the B-spline basis stays inside its covariate's
  // columns of Φ, and hyp wide enough that no voxel reads the next one's.
  checkSizes(model.marker ?? "model", model);
  const nBasis = nKnots - DEGREE - 1;
  const nBe = model.beLevelColumns.length;
  const effects = levelColumns(model, subject.levels);
  // Per store covariate: where its raw value comes from, and its bit.
  const sources = model.covariates.map((name) => {
    const bit = covariateBit(name);
    if (name === "Age") return { bit, value: () => subject.age };
    const values = subject.tissue?.[name];
    if (values && values.length !== nVox) throw new Error(`${name}: expected ${nVox} values, got ${values.length}`);
    return { bit, value: values ? (v) => Math.log(values[v] + LOG_OFFSET) : () => Number.NaN };
  });

  const z = new Float64Array(nVox);
  const valid = new Uint8Array(nVox);
  const outside = new Uint8Array(nVox);
  const counts = { scored: 0, missingCovariate: 0, unknownLevel: 0, clamped: Object.fromEntries(COVARIATES.map((c) => [c, 0])) };
  const raw = new Float64Array(nCov);
  const xs = new Float64Array(nCov);
  const knotAt = new Int32Array(nCov);
  const phi = new Float64Array(D);
  const basis = new Float64Array(DEGREE + 1);
  const left = new Float64Array(DEGREE + 1);
  const right = new Float64Array(DEGREE + 1);
  const L = new Float64Array(D * D);
  const seen = new Uint8Array(nBe);

  /** Score the voxels of one block (model-store blocks: start, stop and that range's arrays). */
  function score(block, from = block.start, to = block.stop) {
    const nTri = (D * (D + 1)) / 2;
    for (let v = from; v < to; v++) {
      const b = v - block.start;
      const value = y[v];
      if (!block.hasModel[b] || value === 0 || !Number.isFinite(value)) continue;

      let missing = false;
      for (let c = 0; c < nCov; c++) {
        raw[c] = sources[c].value(v);
        if (!Number.isFinite(raw[c])) missing = true;
      }
      if (missing) {
        counts.missingCovariate++;
        continue;
      }

      // Covariates in use: clamp, scale; remember where their knots are.
      let nUsed = 0;
      let flags = 0;
      for (let c = 0; c < nCov; c++) {
        if (!block.covUsed[b * nCov + c]) continue;
        let x = raw[c];
        const lo = block.covRanges[(b * nCov + c) * 2];
        const hi = block.covRanges[(b * nCov + c) * 2 + 1];
        if (x < lo) {
          x = lo;
          flags |= sources[c].bit;
        } else if (x > hi) {
          x = hi;
          flags |= sources[c].bit;
        }
        xs[nUsed] = (x - block.inscaler[(b * nCov + c) * 4]) / block.inscaler[(b * nCov + c) * 4 + 1];
        knotAt[nUsed] = (b * nCov + c) * nKnots;
        nUsed++;
      }

      // Design row Φ: the splines, the intercept, the one-hot batch blocks.
      phi.fill(0);
      for (let p = 0; p < nUsed; p++) {
        const first = bsplineBasis(block.meanKnots, knotAt[p], nKnots, xs[p], basis, left, right);
        for (let r = 0; r <= DEGREE; r++) phi[p * nBasis + first + r] = basis[r];
      }
      let col = nUsed * nBasis;
      phi[col++] = 1;
      let known = true;
      for (const { effect, chosen, columns } of effects) {
        const k = block.beMap[b * nBe + chosen];
        if (k < 0) {
          known = false;
          break;
        }
        // The effect's levels this voxel was trained with must number its
        // columns 0..width-1, one each: otherwise the 1 lands outside the
        // effect's block or on another level's column, and z is wrong.
        let width = 0;
        for (const c of columns) if (block.beMap[b * nBe + c] >= 0) width++;
        seen.fill(0, 0, width);
        for (const c of columns) {
          const j = block.beMap[b * nBe + c];
          if (j < 0) continue;
          if (j >= width || seen[j]) throw new Error(`voxel ${v}: the store's be_map does not number the ${width} ${effect} levels one column each`);
          seen[j] = 1;
        }
        phi[col + k] = 1;
        col += width;
      }
      if (!known) {
        counts.unknownLevel++;
        continue;
      }
      const n = col;
      const nVar = block.nVarWeights[b];
      if (n > D || n !== block.nWeights[b] || nVar !== nUsed + 1) {
        throw new Error(`voxel ${v}: the design has ${n} weights and ${nUsed + 1} variance weights, the store ${block.nWeights[b]} and ${nVar}`);
      }

      // μ = Φ·m
      let mu = 0;
      for (let d = 0; d < n; d++) mu += phi[d] * block.m[b * D + d];

      // Φ A⁻¹ Φᵀ via Cholesky A = L Lᵀ and forward substitution L w = Φ.
      choleskyLower(block.aTriu, b * nTri, D, L, n);
      let quad = 0;
      for (let r = 0; r < n; r++) {
        let s = phi[r];
        for (let k = 0; k < r; k++) s -= L[r * n + k] * phi[k];
        const w = s / L[r * n + r];
        phi[r] = w; // reuse Φ storage for w; Φ[r] is no longer needed
        quad += w * w;
      }

      const h = b * nHyp;
      let linear = block.hyp[h + nUsed];
      for (let p = 0; p < nUsed; p++) linear += xs[p] * block.hyp[h + p];
      const bw = Math.exp(block.hyp[h + nVar + 1]);
      const a = -block.hyp[h + nVar] * bw;
      const beta = Math.exp(linear) / (bw * bw);
      const s2 = 1 / beta + quad;

      const ys = (value - block.outscaler[b * 4]) / block.outscaler[b * 4 + 1];
      const zv = (Math.sinh(bw * Math.asinh(ys) - a) - mu) / Math.sqrt(s2);
      if (!Number.isFinite(zv)) continue;
      z[v] = zv;
      valid[v] = 1;
      outside[v] = flags;
      counts.scored++;
      for (const name of COVARIATES) if (flags & covariateBit(name)) counts.clamped[name]++;
    }
  }

  return { score, result: () => ({ z, valid, outside, counts }) };
}

/**
 * Z-scores of `y` (one value per store voxel) for one subject, streaming the
 * marker's blocks and yielding to the event loop every BLOCK voxels so
 * `signal` can cancel.
 */
export async function zmapCpu(model, subject, y, { signal, onProgress } = {}) {
  const scorer = createScorer(model, subject, y);
  for await (const block of model.blocks({ signal, onProgress })) {
    for (let start = block.start; start < block.stop; start += BLOCK) {
      signal?.throwIfAborted();
      scorer.score(block, start, Math.min(start + BLOCK, block.stop));
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  signal?.throwIfAborted();
  return scorer.result();
}

