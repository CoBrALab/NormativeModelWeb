# Raw pipeline validation

These scripts run the raw DWI + T1 pipeline (`src/pipeline/`) in Node and compare it with nm_pipeline, stage by stage, on the same sessions.
They need the cluster's data, and their outputs are UK Biobank-derived: keep them local and never commit them.

## Scripts

| Script | What it does |
|---|---|
| `run.mjs <bids session> <out dir> [reverse\|syn\|none]` | Runs the pipeline on one BIDS session and writes the UKB-space maps, every intermediate, and `run.json` (timings). |
| `node-tools.mjs` | The tools in Node, from `vendor/webapps`. |
| `score.sh <run> <nm session> <nm dwi dir> <age> <sex>` | Scores our maps and nm_pipeline's maps with the same CLI, then runs `compare.py`. Markers missing on either side (NODDI on one shell) are left out. |
| `compare.py` | One row per stage: r, median and 95th percentile \|difference\|, both means (the bias), and Dice for masks. |
| `score_all.sh <runs> <nm results> <nm dwi root> <cohort dir>` | Scores every run, then runs `report.py`, which gives per-marker medians for each SDC route. `demographics.tsv`'s sex is F/female/0 or M/male/1 in any case; other values are skipped. |

## Environment

| Variable | Use | Default |
|---|---|---|
| `NMZARR_STORE` | The nmzarr 0.3 store | Required |
| `NM_PIPELINE` | The nm_pipeline checkout | `../nm_pipeline`, next to this repository |
| `NM_PYTHON` | The Python to use | nm_pipeline's `env/.venv` |
| `NM_UKB_TEMPLATES` | The UKB templates | nm_pipeline's `templates/UKB` |
| `THREADS` | Threads per run | |
| `GREEDY_DIR`, `SDC_DIR`, `SYNTHSEG_DIR` | Use a neurodesk/webapps package checkout instead of the vendored one | The vendored packages |
| `SDC_REGISTRATION` | The SyN-SDC backend: `ants` or `greedy` | `ants` |
| `SYNTHSEG_MODE` | The SynthSeg mode | `default`, as in a01 |

`SYNTHSEG_MODE=default` needs neurodesk/webapps#1054. Until the vendored pin includes it, point `SYNTHSEG_DIR` at a checkout that has the fix.

## Reference

Compare against nm_pipeline run directly to UKB (`data/results/test_adni_direct`), not through the ADNI intermediate template, because the app has no intermediate step.
There are no pass/fail thresholds: the aim is to match nm_pipeline as closely as possible and to know where each remaining difference comes from.
