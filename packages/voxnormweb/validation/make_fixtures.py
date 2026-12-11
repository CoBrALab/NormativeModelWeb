"""Parity fixtures for the browser kernel, from a real nmzarr 0.3 store.

For a sample of voxels per marker this writes, to
test/fixtures/predict-<MARKER>.json (in this package):

  - the voxel's store row, exactly as the browser reads it, and
  - cases (raw age, tissue probabilities, levels, y) with the z-score
    nm_pipeline computes for them: n01_store rebuilds the voxel's
    NormativeModel from its row (docs + model_from_docs, the reader
    --mode apply uses) and n01_blr.predict scores the rows after n01's
    log and clamp.

So the fixtures check the whole chain on real models -- store layout,
cov_used, padding, be_map, scalers, the splines, the warp -- against code
the browser kernel shares nothing with.

The voxels: random ones of each covariate set, every shard's first and last
modelled voxel, voxels missing a batch level, and the worst-conditioned
precision matrices. The cases include ages and probabilities outside the
voxel's range, probabilities with no finite log, every scanner level the
voxel knows, and |ys| deep in the warp's tails.

DATA: only the cases are synthetic. The parameters derive from UK Biobank,
which is not cleared for redistribution. The output directory is gitignored:
never commit it.

Usage, with nm_pipeline's env/.venv:
  python -I packages/voxnormweb/validation/make_fixtures.py \\
    --store /scratch/parent41/voxel_nm/Analyses/norm_models_BLR_synthseg/results/models_v03.zarr
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I leaves the script's folder off sys.path
import nm03  # noqa: E402

SEXES = ["0", "1"]


def condition_numbers(group, voxels):
    D = group.attrs["dims"]["D"]
    r, c = np.triu_indices(D)
    n_w = group["n_weights"].oindex[voxels]
    tri = group["A_triu"].oindex[voxels]
    out = np.empty(len(voxels))
    for k in range(len(voxels)):
        A = np.zeros((D, D))
        A[r, c] = tri[k]
        A[c, r] = tri[k]
        d = int(n_w[k])
        out[k] = np.linalg.cond(A[:d, :d])
    return out


def pick_voxels(group, n, rng):
    has = group["has_model"][:]
    cov_used = group["cov_used"][:]
    be_map = group["be_map"][:]
    modelled = np.flatnonzero(has)
    picks = []
    for combo in {tuple(row) for row in cov_used[modelled]}:
        rows = modelled[(cov_used[modelled] == combo).all(axis=1)]
        picks.append(rng.choice(rows, size=min(len(rows), n // 4), replace=False))
    missing_level = modelled[(be_map[modelled] < 0).any(axis=1)]
    if len(missing_level):
        picks.append(
            rng.choice(
                missing_level, size=min(len(missing_level), n // 8), replace=False
            )
        )
    shard = group["has_model"].shards[0]
    for s in range(0, has.shape[0], shard):
        inside = modelled[(modelled >= s) & (modelled < s + shard)]
        if len(inside):
            picks.append(inside[[0, -1]])
    sample = rng.choice(modelled, size=min(len(modelled), 20 * n), replace=False)
    cond = condition_numbers(group, sample)
    worst = sample[np.argsort(cond)[::-1][: max(1, n // 8)]]
    print(f"worst cond(A) in a sample of {len(sample)}: {cond.max():.2e}", flush=True)
    picks.append(worst)
    return np.unique(np.concatenate(picks)), np.flatnonzero(~has)[:3]


def cases_for(rows, i, fam, rng):
    covs = fam.covariates
    used = [c for c, u in zip(covs, rows["cov_used"][i]) if u]
    ranges = {c: rows["cov_ranges"][i, j] for j, c in enumerate(covs)}
    out_m, out_s = rows["outscaler"][i, 0], rows["outscaler"][i, 1]
    scanners = [
        level for col, level in fam.level_cols["Scanner"] if rows["be_map"][i, col] >= 0
    ]

    def prob(c, where):
        lo, hi = ranges[c] if c in used else (np.log(0.05), np.log(0.6))
        return float(np.exp(lo + where * (hi - lo)) - nm03.LOG_OFFSET)

    lo_age, hi_age = ranges["Age"]
    cases = []
    for age in (
        lo_age - 15.0,
        lo_age,
        (2 * lo_age + hi_age) / 3,
        (lo_age + 2 * hi_age) / 3,
        hi_age,
        hi_age + 9.0,
    ):
        for sex in SEXES:
            cases.append(
                {
                    "age": float(age),
                    "probCSF": prob("probCSF", rng.uniform()),
                    "probWM": prob("probWM", rng.uniform()),
                    "sex": sex,
                    "scanner": scanners[len(cases) % len(scanners)],
                }
            )
    for csf, wm in ((-0.3, 0.5), (1.4, 0.5), (0.5, -0.3), (0.5, 1.4)):
        cases.append(
            {
                "age": float(lo_age + 0.4 * (hi_age - lo_age)),
                "probCSF": prob("probCSF", csf),
                "probWM": prob("probWM", wm),
                "sex": "1",
                "scanner": scanners[0],
            }
        )
    cases.append(
        {
            "age": 60.0,
            "probCSF": 0.0,
            "probWM": 0.0,
            "sex": "0",
            "scanner": scanners[-1],
        }
    )
    cases.append(
        {
            "age": 60.0,
            "probCSF": -0.5,
            "probWM": prob("probWM", 0.5),
            "sex": "0",
            "scanner": scanners[0],
        }
    )
    for case in cases:
        y = out_m + out_s * rng.normal(0.0, 1.5)
        case["y"] = float(y if y != 0.0 else out_m)
    for ys in (-12.0, -8.0, 8.0, 12.0):
        cases.append(
            {
                "age": float(0.5 * (lo_age + hi_age)),
                "probCSF": prob("probCSF", 0.5),
                "probWM": prob("probWM", 0.5),
                "sex": SEXES[int(ys > 0)],
                "scanner": scanners[0],
                "y": float(out_m + out_s * ys),
            }
        )
    for case in cases:
        case["sequence"] = "UKB"
    return cases


def score(model, cases):
    """n01's apply arithmetic on each case: log, NaN check, clamp, predict."""
    import n01_store  # noqa: F401  (n01_blr needs its path set up)

    covs = list(model.covariates)
    batch = list(model.batch_effect_dims)
    rows, keep = [], []
    for k, case in enumerate(cases):
        values = nm03.covariate_values(
            case["age"], case["probCSF"], case["probWM"], covs
        )
        if any(np.isnan(values)):
            case["z"], case["clamped"] = None, []
            continue
        values, clamped = nm03.clamp(values, model.covariate_ranges, covs)
        case["clamped"] = clamped
        rows.append((*values, case["y"], *(case[effect.lower()] for effect in batch)))
        keep.append(k)
    z = nm03.oracle_z(model, rows, batch)
    for k, zk in zip(keep, z, strict=True):
        cases[k]["z"] = float(zk)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--nm-pipeline", default=None)
    ap.add_argument("--out", type=Path, default=HERE.parent / "test/fixtures")
    ap.add_argument("--per-marker", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--markers", nargs="*", default=["FA", "MD", "ICVF", "ISOVF", "OD"])
    args = ap.parse_args()
    nm03.use_nm_pipeline(args.nm_pipeline)
    import n01_store

    root = zarr.open_group(str(args.store), mode="r")
    attrs = dict(root.attrs)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for marker in args.markers:
        group = root[marker]
        gattrs = dict(group.attrs)
        fam = n01_store.Family(gattrs)
        voxels, unmodelled = pick_voxels(group, args.per_marker, rng)
        rows = {
            name: group[name].oindex[voxels]
            for name in [
                *nm03.PREDICT_ARRAYS,
                "gamma",
                "mean_minmax",
                "var_minmax",
                "be_cov_ranges",
                "N",
                "nlZ",
            ]
        }
        records = []
        for k, voxel in enumerate(voxels):
            norm, reg_doc = n01_store.docs(fam, rows, k)
            model = n01_store.model_from_docs(norm, reg_doc)
            cases = cases_for(rows, k, fam, rng)
            score(model, cases)
            for case in cases:
                case.update(
                    {c: None for c in ("probCSF", "probWM") if not np.isfinite(case[c])}
                )
            records.append(
                {
                    "voxel": int(voxel),
                    "covariates": list(model.covariates),
                    "params": nm03.row_params(rows, k),
                    "cases": cases,
                }
            )
        doc = {
            "source": {
                "store_family": attrs["family"],
                "nmzarr_format_version": attrs["nmzarr_format_version"],
                "mask_sha256": attrs.get("mask_sha256"),
                "oracle": "nm_pipeline n01_store.docs + model_from_docs, n01_blr.predict",
                "seed": args.seed,
            },
            "marker": marker,
            "family": {
                "covariates": gattrs["covariates"],
                "batch_effect_dims": gattrs["batch_effect_dims"],
                "be_level_columns": gattrs["be_level_columns"],
                "dims": gattrs["dims"],
            },
            "unmodelled_voxels": unmodelled.tolist(),
            "voxels": records,
        }
        path = args.out / f"predict-{marker}.json"
        path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n")
        print(f"wrote {path} ({len(records)} voxels)", flush=True)


if __name__ == "__main__":
    main()
