"""A committed, data-free reference for the nmzarr 0.3 z-score kernel.

Fits voxel models with the PCNtoolkit fork on SIMULATED data, using the design
of the UK Biobank SynthSeg models (nm_pipeline n01_design.build_template):
covariates Age, log(probCSF + 1e-6) and log(probWM + 1e-6), a cubic B-spline
per covariate, heteroskedastic noise, a SinhArcsinh warp, fixed batch effects
Sex, Scanner and Sequence. The voxels cycle through the four covariate sets
the real store has ([Age], [Age, CSF], [Age, WM], all three), and their first
rows vary so that PCNtoolkit numbers the levels in different orders (be_map).

Each fitted model goes into store rows the way nm_pipeline's converter writes
them (n01_store.record_from_model + pad_records, padded to the real store's
D = 25), and each case is scored by nm_pipeline's numpy BLR
(n01_blr.predict). The script also rebuilds every model from its padded row
(n01_store.docs + model_from_docs) and checks that it scores the same, so the
rows are known to hold the whole model.

The cases give the RAW inputs (age in years, tissue probabilities, the
subject's levels), some outside the voxel's training range or with a probability
that has no finite log. The expected z comes from clamping the way n01's
--mode apply does: log, then clip into cov_ranges. The browser must do the
same.

Nothing here comes from UK Biobank, so the output is committed. Regenerating
it in another environment changes the fitted parameters (the L-BFGS-B fit is
not reproducible across BLAS builds), which does not weaken the test.

Usage, from the repository root, with nm_pipeline's env/.venv:
  python -I packages/voxnormweb/validation/make_synthetic_reference.py [--nm-pipeline DIR]
"""

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I leaves the script's folder off sys.path
import nm03  # noqa: E402

warnings.filterwarnings("ignore")

SEXES = ["0", "1"]
SCANNERS = ["cheadle", "newcastle", "reading"]
SEQUENCES = ["UKB"]
BE_DIMS = ["Sex", "Scanner", "Sequence"]
COV_SETS = [
    ["Age", "probCSF", "probWM"],
    ["Age", "probCSF"],
    ["Age", "probWM"],
    ["Age"],
]
# The real store's marker dims (models_v03.zarr FA): rows are padded to these.
DIMS = {"D": 25, "n_hyp": 7, "n_gamma": 2, "n_knots": 10, "n_cov": 3, "n_be_levels": 6}


def level_columns():
    from nmzarr import convert

    return convert.level_columns(
        {
            f"{d}={lv}"
            for d, levels in (
                ("Sex", SEXES),
                ("Scanner", SCANNERS),
                ("Sequence", SEQUENCES),
            )
            for lv in levels
        }
    )


def simulate(rng, n, v):
    """A marker-like response with age, tissue, sex and scanner effects and skewed, age-dependent noise."""
    age = rng.uniform(45, 81, n)
    sex = rng.choice(SEXES, n)
    scanner = rng.choice(SCANNERS, n, p=[0.55, 0.3, 0.15])
    # Vary the first rows, so PCNtoolkit numbers the levels in other orders.
    sex[0] = SEXES[v % 2]
    scanner[0], scanner[1] = SCANNERS[v % 3], SCANNERS[(v + 1) % 3]
    p_csf = rng.beta(2.0, 6.0, n)
    p_wm = rng.beta(5.0, 3.0, n)
    y = (
        0.45
        + 0.03 * rng.normal()
        + (-0.004 + 0.001 * rng.normal()) * (age - 60)
        + 0.00015 * rng.normal() * (age - 60) ** 2
        + 0.02 * np.log(p_csf + nm03.LOG_OFFSET)
        - 0.03 * np.log(p_wm + nm03.LOG_OFFSET)
        + np.where(sex == "1", 0.02 * rng.normal(), 0.0)
        + np.select([scanner == "newcastle", scanner == "reading"], [0.01, -0.015], 0.0)
        + np.sinh(0.35 * rng.normal(size=n) + 0.15) * (0.03 + 0.0006 * (age - 45))
    )
    return pd.DataFrame(
        {
            "Age": age,
            "Sex": sex,
            "Scanner": scanner,
            "Sequence": "UKB",
            "probCSF": p_csf,
            "probWM": p_wm,
            "micro": y,
        }
    )


def fit_voxel(frame, cov_list):
    import n01_blr
    import n01_design

    X = np.column_stack(
        [
            np.log(frame[c].to_numpy() + nm03.LOG_OFFSET)
            if c in nm03.TISSUE
            else frame[c].to_numpy()
            for c in cov_list
        ]
    )
    Y = frame[["micro"]].to_numpy()
    be = frame[BE_DIMS].to_numpy().astype(str)
    return n01_blr.fit(
        n01_design.build_template(cov_list),
        X,
        Y,
        be,
        BE_DIMS,
        cov_list,
        n01_design.INSCALER,
        n01_design.OUTSCALER,
        n01_design.Y_TRANSFORM,
    )


def store_row(model, columns):
    """The model as one padded store row, and the model rebuilt from that row."""
    import n01_store

    rec = n01_store.record_from_model(model)
    layout = {
        "dims": DIMS,
        "cov_ix": {c: i for i, c in enumerate(nm03.COVARIATES)},
        "levels": {lv: i for i, lv in enumerate(columns)},
    }
    rows, dims = n01_store.pad_records([rec], layout)
    if dims != BE_DIMS:
        raise RuntimeError(f"batch-effect dims {dims}, expected {BE_DIMS}")
    attrs = {
        **n01_store.family_config(model),
        "covariates": nm03.COVARIATES,
        "batch_effect_dims": BE_DIMS,
        "be_level_columns": columns,
        "dims": DIMS,
    }
    # The family records the CompositeBasis form even for an Age-only voxel
    # (docs/nmzarr format: "A family with more than one covariate always
    # records the CompositeBasis form").
    if attrs["basis_mean"].get("basis_function") != "CompositeBasis":
        attrs["basis_mean"] = {
            "basis_function": "CompositeBasis",
            "part": attrs["basis_mean"],
        }
    norm, reg_doc = n01_store.docs(n01_store.Family(attrs), rows, 0)
    return rows, n01_store.model_from_docs(norm, reg_doc)


def cases_for(rows, cov_list, rng):
    """Raw inputs for one voxel: in range, outside it, and with no finite log."""
    ranges = {c: rows["cov_ranges"][0, i] for i, c in enumerate(nm03.COVARIATES)}
    lo_age, hi_age = ranges["Age"]
    out_m, out_s = rows["outscaler"][0, 0], rows["outscaler"][0, 1]

    def prob(c, where):
        # A probability whose log sits at `where` of the covariate's range
        # (unused covariates get a plausible value the kernel must ignore).
        lo, hi = ranges[c] if c in cov_list else (np.log(0.05), np.log(0.6))
        return float(np.exp(lo + where * (hi - lo)) - nm03.LOG_OFFSET)

    cases = []
    for age in (
        lo_age - 12.0,
        lo_age,
        0.5 * (lo_age + hi_age),
        63.3,
        hi_age,
        hi_age + 7.0,
    ):
        for sex in SEXES:
            scanner = SCANNERS[len(cases) % 3]
            cases.append(
                {
                    "age": age,
                    "probCSF": prob("probCSF", 0.4),
                    "probWM": prob("probWM", 0.6),
                    "sex": sex,
                    "scanner": scanner,
                }
            )
    for csf, wm in ((-0.2, 0.5), (1.3, 0.5), (0.5, -0.2), (0.5, 1.3), (-0.3, 1.2)):
        cases.append(
            {
                "age": 60.0,
                "probCSF": prob("probCSF", csf),
                "probWM": prob("probWM", wm),
                "sex": "1",
                "scanner": "cheadle",
            }
        )
    # Exact zero probability: log(1e-6), far below any range.
    cases.append(
        {"age": 60.0, "probCSF": 0.0, "probWM": 0.0, "sex": "0", "scanner": "reading"}
    )
    # No finite log. PCNtoolkit's predict scores these when the voxel does not
    # use that covariate, so the oracle gives a z; nm_pipeline (n01
    # prepare_voxel_frames, dropna) and the kernel drop the row instead, and
    # test/fixtures.js caseHasTissue expects them unscored.
    cases.append(
        {
            "age": 60.0,
            "probCSF": -0.5,
            "probWM": prob("probWM", 0.5),
            "sex": "0",
            "scanner": "cheadle",
        }
    )
    cases.append(
        {
            "age": 60.0,
            "probCSF": prob("probCSF", 0.5),
            "probWM": float("nan"),
            "sex": "1",
            "scanner": "newcastle",
        }
    )
    for case in cases:
        case["y"] = float(out_m + out_s * rng.normal(0, 1.5))
    for ys in (-10.0, -6.0, 6.0, 10.0):
        cases.append(
            {
                "age": 60.0,
                "probCSF": prob("probCSF", 0.5),
                "probWM": prob("probWM", 0.5),
                "sex": SEXES[int(ys > 0)],
                "scanner": "cheadle",
                "y": float(out_m + out_s * ys),
            }
        )
    for case in cases:
        case["sequence"] = "UKB"
    return cases


def score_cases(model, rebuilt, cases, cov_list):
    ranges = model.covariate_ranges
    rows, keep = [], []
    for k, case in enumerate(cases):
        values = nm03.covariate_values(
            case["age"], case["probCSF"], case["probWM"], cov_list
        )
        if any(np.isnan(values)):
            case["z"] = None
            case["clamped"] = []
            continue
        values, clamped = nm03.clamp(values, ranges, cov_list)
        case["clamped"] = clamped
        rows.append(
            (*values, case["y"], case["sex"], case["scanner"], case["sequence"])
        )
        keep.append(k)
    z = nm03.oracle_z(model, rows, BE_DIMS)
    z_rebuilt = nm03.oracle_z(rebuilt, rows, BE_DIMS)
    worst = float(np.max(np.abs(z - z_rebuilt)))
    if worst > 1e-10:
        raise RuntimeError(
            f"the model rebuilt from its store row scores differently (max |dz| {worst})"
        )
    for k, zk in zip(keep, z, strict=True):
        cases[k]["z"] = float(zk)
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nm-pipeline", default=None)
    ap.add_argument("--voxels", type=int, default=12)
    ap.add_argument("--subjects", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument(
        "--out", type=Path, default=HERE.parent / "test/reference/synthetic-pcn.json"
    )
    args = ap.parse_args()
    nm_root = nm03.use_nm_pipeline(args.nm_pipeline)
    columns = level_columns()

    rng = np.random.default_rng(args.seed)
    records = []
    for v in range(args.voxels):
        cov_list = COV_SETS[v % len(COV_SETS)]
        model = fit_voxel(simulate(rng, args.subjects, v), cov_list)
        rows, rebuilt = store_row(model, columns)
        cases = cases_for(rows, cov_list, rng)
        worst = score_cases(model, rebuilt, cases, cov_list)
        for case in cases:  # NaN is not JSON; the test reads null as NaN
            case.update(
                {k: None for k in ("probCSF", "probWM") if not np.isfinite(case[k])}
            )
        records.append(
            {
                "voxel": v,
                "covariates": cov_list,
                "params": nm03.row_params(rows, 0),
                "cases": cases,
            }
        )
        print(
            f"voxel {v}: {cov_list}, n_weights {int(rows['n_weights'][0])}, "
            f"be_map {rows['be_map'][0].tolist()}, {len(cases)} cases, rebuilt |dz| {worst:.1e}",
            flush=True,
        )

    commit = (
        subprocess.run(
            ["git", "-C", str(nm_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        or None
    )
    doc = {
        "source": {
            "data": "simulated; no UK Biobank or subject data",
            "oracle": "nm_pipeline src/normative/n01_blr.predict on models the PCNtoolkit fork fitted "
            "to the simulated data; rows written by n01_store.record_from_model + pad_records",
            "nm_pipeline_commit": commit,
            "pcntoolkit": importlib.metadata.version("pcntoolkit"),
            "pcntoolkit_source": "git+https://github.com/gdevenyi/PCNToolkit.git@4219457a92a9313f48482158d329d7ff59edd082",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "seed": args.seed,
            "command": "python -I packages/voxnormweb/validation/make_synthetic_reference.py",
        },
        "marker": "synthetic",
        "family": {
            "covariates": nm03.COVARIATES,
            "batch_effect_dims": BE_DIMS,
            "be_level_columns": columns,
            "dims": DIMS,
        },
        "voxels": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
