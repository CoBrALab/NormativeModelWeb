"""Shared helpers for the nmzarr 0.3 validation scripts.

The oracle is nm_pipeline itself: its numpy BLR (src/normative/n01_blr.py,
bit-identical to the PCNtoolkit fork gdevenyi/PCNToolkit@4219457), its
store reader (n01_store.docs + model_from_docs, which rebuild a voxel's
NormativeModel from a store row) and its converter (n01_store.record_from_model
+ pad_records, which take a fitted model apart into store rows). The browser
kernel is written separately from all of these.

The nm_pipeline checkout is found from --nm-pipeline, else $NM_PIPELINE,
else ../nm_pipeline next to this repository. Run with its step-4
environment (env/.venv).
"""

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
COVARIATES = ["Age", "probCSF", "probWM"]
TISSUE = ("probCSF", "probWM")
LOG_OFFSET = 1e-6
# What the browser reads of each marker row (packages/voxnormweb/src/model-store).
PREDICT_ARRAYS = [
    "has_model",
    "cov_used",
    "n_weights",
    "n_var_weights",
    "m",
    "A_triu",
    "hyp",
    "mean_knots",
    "inscaler",
    "outscaler",
    "be_map",
    "be_counts",
    "cov_ranges",
]


def use_nm_pipeline(path=None):
    """Put nm_pipeline's src/ and src/normative/ on sys.path; return the checkout."""
    root = Path(
        path or os.environ.get("NM_PIPELINE") or REPO.parent / "nm_pipeline"
    ).resolve()
    if not (root / "src/normative/n01_blr.py").is_file():
        raise SystemExit(
            f"Error: no nm_pipeline checkout at {root} (give --nm-pipeline)"
        )
    for sub in ("src", "src/normative"):
        if str(root / sub) not in sys.path:
            sys.path.insert(0, str(root / sub))
    return root


def covariate_values(age, p_csf, p_wm, cov_list):
    """One row of covariates in the model's units: age, log(p + 1e-6).

    NaN when a probability gives no finite log (n01 drops such rows).
    """
    raw = {"Age": float(age), "probCSF": p_csf, "probWM": p_wm}
    out = []
    for c in cov_list:
        x = raw[c]
        if c in TISSUE:
            with np.errstate(invalid="ignore", divide="ignore"):
                x = float(np.log(np.float64(x) + LOG_OFFSET))
        out.append(x if np.isfinite(x) else np.nan)
    return out


def clamp(values, ranges, cov_list):
    """n01's clamp_to_ranges for one row: (clamped values, covariates clamped)."""
    out, clamped = [], []
    for c, x in zip(cov_list, values):
        lo, hi = float(ranges[c]["min"]), float(ranges[c]["max"])
        if x < lo:
            out.append(lo)
            clamped.append(c)
        elif x > hi:
            out.append(hi)
            clamped.append(c)
        else:
            out.append(x)
    return out, clamped


def oracle_z(model, rows, be_cols):
    """n01_blr.predict's Z for rows [(covariate values..., y, *levels)]."""
    import n01_blr

    covs = list(model.covariates)
    X = np.array([r[: len(covs)] for r in rows], dtype=np.float64)
    Y = np.array([[r[len(covs)]] for r in rows], dtype=np.float64)
    be = np.array([r[len(covs) + 1 :] for r in rows]).astype(str)
    return n01_blr.predict(model, X, Y, be, be_cols)["Z"].astype(np.float64)


def row_params(rows, i):
    """The browser's arrays of store row i, as JSON-ready lists."""
    out = {}
    for name in PREDICT_ARRAYS:
        value = rows[name][i]
        if value.dtype == np.bool_:
            value = value.astype(int)
        out[name] = np.asarray(value).tolist()

    # NaN is not JSON: the browser never reads a padded hyp or an unused
    # covariate's knots, scaler or range, so null stands in for them.
    def clean(v):
        if isinstance(v, list):
            return [clean(x) for x in v]
        return None if isinstance(v, float) and not np.isfinite(v) else v

    return {k: clean(v) for k, v in out.items()}
