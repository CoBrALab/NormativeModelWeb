"""Cohort summary of raw-pipeline runs: per marker and route, z agreement with nm_pipeline (r, median
|dz| and mean dz, the bias), map-level r, and step runtimes. usage: report.py <runs dir> <cohort inputs.tsv>"""
import glob
import json
import os
import sys

import numpy as np

MARKERS = ["FA", "MD", "ICVF", "ISOVF", "OD"]


def main(runs, inputs):
    route = {}
    with open(inputs) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            route[f"{row['id']}_{row['timepoint']}"] = row["dwi_route"]
    sessions = []
    for path in sorted(glob.glob(os.path.join(runs, "*", "compare.json"))):
        name = os.path.basename(os.path.dirname(path))
        compare = json.load(open(path))
        run = json.load(open(os.path.join(os.path.dirname(path), "run.json")))
        rows = {r["name"]: r for r in compare["rows"]}
        sessions.append({"name": name, "route": route.get(name, "?"), "rows": rows, "timings": run["timings"], "total": run["totalSeconds"]})
    print(f"{len(sessions)} sessions scored\n")
    for group in ["topup", "synb0", "all"]:
        chosen = [s for s in sessions if group == "all" or s["route"] == group]
        if not chosen:
            continue
        print(f"== {group} ({len(chosen)} sessions; {'PyHySCO' if group == 'topup' else 'SyN-SDC' if group == 'synb0' else 'both'})")
        for m in MARKERS:
            zr = [s["rows"][f"z_{m}"]["r"] for s in chosen if f"z_{m}" in s["rows"]]
            zd = [s["rows"][f"z_{m}"]["median_abs"] for s in chosen if f"z_{m}" in s["rows"]]
            mr = [s["rows"][f"maps_UKB_{m}"]["r"] for s in chosen if f"maps_UKB_{m}" in s["rows"]]
            bias = [s["rows"][f"z_{m}"]["mean_ours"] - s["rows"][f"z_{m}"]["mean_ref"] for s in chosen if f"z_{m}" in s["rows"]]
            if zr:
                print(f"  {m:6s} z r median {np.median(zr):.3f} [{min(zr):.3f}, {max(zr):.3f}]  median|dz| median {np.median(zd):.3f}  mean dz median {np.median(bias):+.3f}  map r median {np.median(mr):.3f}")
        total = [s["total"] / 60 for s in chosen]
        print(f"  runtime min median {np.median(total):.1f} [{min(total):.1f}, {max(total):.1f}]")
        steps = sorted({k for s in chosen for k in s["timings"]}, key=lambda k: -np.median([s["timings"].get(k, 0) for s in chosen]))
        print("  steps (median s): " + ", ".join(f"{k} {np.median([s['timings'].get(k, 0) for s in chosen]):.0f}" for k in steps))
        print()


if __name__ == "__main__":
    main(*sys.argv[1:3])
