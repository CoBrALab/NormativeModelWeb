"""Compare one raw-pipeline run with nm_pipeline's outputs for the same session, stage by stage.

usage: python -I compare.py <run dir> <nm_pipeline session results dir> <nm_pipeline dwi dir> [<z dir ours> <z dir reference>]

Prints one row per map: voxels compared, Pearson r, median and 95th percentile |difference|,
the mean of each (their difference is the bias), and for masks the Dice overlap. Native DWI maps are compared on the DWI grid (both pad the
same slice), T1-space maps on t1_reorient's grid, UK Biobank maps on the 2 mm template grid.
The optional z directories hold <M>_zscore.nii.gz (ours, and the reference scored by
the same CLI from nm_pipeline's own maps_UKB_*). There is no pass/fail threshold: the aim is
to match nm_pipeline as closely as possible and to know where each difference comes from.
"""
import json
import os
import sys

import nibabel as nib
import numpy as np


def finite_or_none(value):
    """A float for JSON, or None (null) where it is not finite (r of a constant map)."""
    value = float(value)
    return value if np.isfinite(value) else None


def load(path):
    img = nib.load(path)
    return np.asarray(img.dataobj, dtype=np.float64), img.affine


def same_grid(a, b):
    return a[0].shape[:3] == b[0].shape[:3] and np.allclose(a[1], b[1], atol=1e-3)


def stats(ours, ref, within):
    within = within & np.isfinite(ours) & np.isfinite(ref)
    x, y = ours[within], ref[within]
    if x.size < 2:
        return {"n": int(x.size)}
    d = np.abs(x - y)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.corrcoef(x, y)[0, 1]
    return {
        "n": int(x.size),
        "r": finite_or_none(r),
        "median_abs": float(np.median(d)),
        "p95_abs": float(np.percentile(d, 95)),
        "mean_ours": float(x.mean()),
        "mean_ref": float(y.mean()),
    }


def dice(a, b):
    a, b = a > 0.5, b > 0.5
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def row(name, ours_path, ref_path, mask=None, kind="map"):
    if not (os.path.exists(ours_path) and os.path.exists(ref_path)):
        return None
    ours, ref = load(ours_path), load(ref_path)
    if not same_grid(ours, ref):
        print(f"{name:22s} skipped: not on the reference grid")
        return None
    if kind == "mask":
        return {"name": name, "dice": dice(ours[0], ref[0]), "voxels_ours": int((ours[0] > 0.5).sum()), "voxels_ref": int((ref[0] > 0.5).sum())}
    within = (ours[0] != 0) & (ref[0] != 0) if mask is None else mask
    return {"name": name, **stats(ours[0], ref[0], within)}


def main(argv):
    run, nm, dwi = argv[1:4]
    z_ours, z_ref = (argv[4], argv[5]) if len(argv) > 5 else (None, None)
    inter = os.path.join(run, "intermediate")
    rows = []

    def add(r):
        if r:
            rows.append(r)

    # T1 (a01): masks and maps on t1_reorient's grid.
    add(row("t1_mask_nocsf", f"{inter}/t1_mask_nocsf.nii.gz", f"{nm}/anat/t1/t1_mask_nocsf.nii.gz", kind="mask"))
    for name in ["t1_reorient", "t1_n4", "t1_n4_denoise", "t1_norm"]:
        add(row(name, f"{inter}/{name}.nii.gz", f"{nm}/anat/t1/{name}.nii.gz"))
    for c in ["GM", "WM", "CSF"]:
        add(row(f"synthseg_prob{c}", f"{inter}/synthseg_prob{c}.nii.gz", f"{nm}/anat/segmentation/synthseg_prob{c}.nii.gz"))

    # DWI (d02–d05): masks and native maps on the padded DWI grid.
    add(row("eddy_mask", f"{inter}/eddy_mask.nii.gz", f"{dwi}/topup/b0_all_topup_avg_brain_mask.nii.gz", kind="mask"))
    add(row("fit_mask", f"{inter}/fit_mask.nii.gz", f"{dwi}/eddy/b0_brain_mask.nii.gz", kind="mask"))
    native = {"FA": "dti/dti_FA", "MD": "dti/dti_MD", "ICVF": "noddi/noddi_ICVF", "ISOVF": "noddi/noddi_ISOVF", "OD": "noddi/noddi_OD"}
    for m, ref in native.items():
        add(row(f"native_{m}", f"{inter}/native_{m}.nii.gz", f"{dwi}/{ref}.nii.gz"))

    # UK Biobank space (a05).
    add(row("maps_UKB_mask", f"{run}/maps_UKB_mask.nii.gz", f"{nm}/anat/maps_ukb_space/maps_UKB_mask.nii.gz", kind="mask"))
    add(row("maps_UKB_t1", f"{run}/maps_UKB_t1.nii.gz", f"{nm}/anat/maps_ukb_space/maps_UKB_t1.nii.gz"))
    ukb = {"FA": "dti_FA", "MD": "dti_MD", "ICVF": "noddi_ICVF", "ISOVF": "noddi_ISOVF", "OD": "noddi_OD", "probCSF": "probCSF", "probWM": "probWM"}
    for m, stub in ukb.items():
        add(row(f"maps_UKB_{m}", f"{run}/maps_UKB_{m}.nii.gz", f"{nm}/anat/maps_ukb_space/maps_UKB_{stub}.nii.gz"))

    # z-maps.
    if z_ours:
        for m in ["FA", "MD", "ICVF", "ISOVF", "OD"]:
            add(row(f"z_{m}", f"{z_ours}/{m}_zscore.nii.gz", f"{z_ref}/{m}_zscore.nii.gz"))

    for r in rows:
        if "dice" in r:
            print(f"{r['name']:22s} dice {r['dice']:.3f}  voxels ours {r['voxels_ours']:>8d} ref {r['voxels_ref']:>8d}")
        elif "r" in r:
            rho = "  nan" if r["r"] is None else f"{r['r']:.3f}"
            print(f"{r['name']:22s} n {r['n']:>8d}  r {rho}  median|d| {r['median_abs']:.4g}  p95|d| {r['p95_abs']:.4g}  mean {r['mean_ours']:.4g} vs {r['mean_ref']:.4g}")
    with open(os.path.join(run, "compare.json"), "w") as f:
        json.dump({"rows": rows}, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main(sys.argv)
