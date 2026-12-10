#!/bin/bash
# Scores one raw-pipeline run and nm_pipeline's own UKB maps for the same session with the
# same CLI (tier 1 showed the CLI reproduces nm_pipeline's z exactly), then compares them.
#   score.sh <run dir> <nm_pipeline session results dir> <nm_pipeline dwi dir> <age> <female|male>
# NMZARR_STORE points at the nmzarr 0.3 store; NM_PIPELINE at the nm_pipeline checkout (default:
# next to this repository), or NM_PYTHON at its env/.venv Python. Markers whose map is missing on
# either side (NODDI on a single-shell series) are left out of both.
set -euo pipefail
run=$1 nm=$2 dwi=$3 age=$4 sex=$5
here=$(cd "$(dirname "$0")" && pwd)
# nm_pipeline checkout (NM_PIPELINE, else next to this repository) and its Python environment.
python=${NM_PYTHON:-${NM_PIPELINE:-${here}/../../../../../nm_pipeline}/env/.venv/bin/python}
cli=(node "${here}/../../bin/normative-dwi.js" --store "${NMZARR_STORE:?set NMZARR_STORE}" --age "${age}" --sex "${sex}")
u=${nm}/anat/maps_ukb_space
declare -A ref_stub=([FA]=dti_FA [MD]=dti_MD [ICVF]=noddi_ICVF [ISOVF]=noddi_ISOVF [OD]=noddi_OD)
ours=() ref=()
for m in FA MD ICVF ISOVF OD; do
  if [[ -f "${run}/maps_UKB_${m}.nii.gz" && -f "${u}/maps_UKB_${ref_stub[${m}]}.nii.gz" ]]; then
    ours+=("${run}/maps_UKB_${m}.nii.gz")
    ref+=("${u}/maps_UKB_${ref_stub[${m}]}.nii.gz")
  fi
done
(( ${#ours[@]} )) || { echo "score.sh: no marker map on both sides" >&2; exit 1; }
rm -rf "${run}/z_ours" "${run}/z_ref"
"${cli[@]}" --prob-csf "${run}/maps_UKB_probCSF.nii.gz" --prob-wm "${run}/maps_UKB_probWM.nii.gz" -o "${run}/z_ours" "${ours[@]}" >/dev/null
"${cli[@]}" --prob-csf "${u}/maps_UKB_probCSF.nii.gz" --prob-wm "${u}/maps_UKB_probWM.nii.gz" -o "${run}/z_ref" "${ref[@]}" >/dev/null
"${python}" -I "${here}/compare.py" "${run}" "${nm}" "${dwi}" "${run}/z_ours" "${run}/z_ref"
