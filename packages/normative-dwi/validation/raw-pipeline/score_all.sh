#!/bin/bash
# Scores every finished raw-pipeline run in <runs dir> against nm_pipeline (score.sh), then
# writes the cohort report (report.py).
#   score_all.sh <runs dir> <nm_pipeline results dir> <nm_pipeline dwi results root> <cohort dir>
# <cohort dir> holds demographics.tsv and inputs.tsv. NMZARR_STORE and NM_PIPELINE as score.sh.
set -euo pipefail
runs=$1 nm=$2 dwiroot=$3 cohort=$4
here=$(cd "$(dirname "$0")" && pwd)
# nm_pipeline checkout (NM_PIPELINE, else next to this repository) and its Python environment.
python=${NM_PYTHON:-${NM_PIPELINE:-${here}/../../../../../nm_pipeline}/env/.venv/bin/python}
tail -n +2 "${cohort}/demographics.tsv" | while IFS=$'\t' read -r id tp age sex _; do
  run=${runs}/${id}_${tp}
  [ -f "${run}/run.json" ] || { echo "${id}_${tp}: no run"; continue; }
  [ -f "${run}/compare.json" ] && continue
  case "${sex}" in F|f|female|0) s=female ;; *) s=male ;; esac
  "${here}/score.sh" "${run}" "${nm}/${id}/${tp}" "${dwiroot}/${id}/${tp}/dwi" "${age}" "${s}" > "${run}/compare.txt" 2>&1 || echo "${id}_${tp}: scoring failed (see compare.txt)"
done
"${python}" -I "${here}/report.py" "${runs}" "${cohort}/inputs.tsv"
