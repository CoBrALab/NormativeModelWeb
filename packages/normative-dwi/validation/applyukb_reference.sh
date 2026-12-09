#!/usr/bin/env bash
# applyukb_reference.sh -- tier-1 reference z-maps: nm_pipeline itself scoring
# each session against the UK Biobank priors with --mode apply (apply-ukb).
#
# Each session is scored ON ITS OWN, as the browser scores one person: n01
# clips log probCSF/probWM to median +- 4 MAD over the rows it is given, which
# is a no-op for a single row but not for a cohort. The demographics row has
# scanner and sequence levels the store does not know, so n01 relabels them
# to the store's most common levels (relabel_unknown_batch), as the browser
# does.
#
# For every session listed (id, timepoint), from step 1's template-space maps in
# NM_RESULTS/<id>/<timepoint>/anat/maps_ukb_space, it writes
#   OUT/<id>_<timepoint>/matrices/   one-row matrices (m03_build_matrices.py)
#   OUT/<id>_<timepoint>/session/    symlinks to the inputs; n02 writes
#     maps_deviations/nm_zscore_<MARKER>_UKB.nii.gz here
#   OUT/<id>_<timepoint>/results/    n01 output (z_mat, qc, logs)
# Nothing is written under NM_RESULTS.
# Sessions whose results exist are skipped. UK Biobank-derived output: keep it
# on the cluster; never commit it.
#
# Usage (on a compute node; nm_pipeline's modules and env as in its README):
#   applyukb_reference.sh SESSIONS.tsv OUT [N_JOBS]
# n02 needs ANTs on PATH; on Trillium, before calling:
#   export NM_ENV_MODE=modules NM_MODULE_LIST_STR="StdEnv/2023 gcc/12.3 ants/2.6.5"
# SESSIONS.tsv: headerless or headed (id, timepoint, age, sex, ...), as the
# cohort's demographics.tsv; only those four columns are read.
set -euo pipefail

sessions=${1:?sessions TSV}
out=${2:?output folder}
n_jobs=${3:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}
NM=${NM_PIPELINE:-$(cd "$(dirname "$0")/../../../.." && pwd)/nm_pipeline}
STORE=${NM_STORE:-/scratch/parent41/voxel_nm/Analyses/norm_models_BLR_synthseg/results/models_v03.zarr}
NM_RESULTS=${NM_RESULTS:-${NM}/data/results/adni}
MARKERS=(FA MD ICVF ISOVF OD)

# shellcheck source=/dev/null
source "${NM}/bin/nm_config.sh"
nm_setup_env
nm_activate_venv dwi  # what nm_2_matrices.sh runs m03 with
mkdir -p "${out}"

# Read from fd 3 so the pipeline's commands cannot take the list's stdin, and
# "|| [[ -n ... ]]" keeps a last line that has no newline.
while IFS=$'\t' read -r -u 3 id tp age sex _ || [[ -n "${id}" ]]; do
  [[ "${id}" == "id" || -z "${id}" ]] && continue
  dir="${out}/${id}_${tp}"
  done_marker="${dir}/session/maps_deviations/nm_zscore_OD_UKB.nii.gz"
  if [[ -f "${done_marker}" ]]; then echo "skip ${id} ${tp}"; continue; fi
  # n02 writes into the manifest's session folder (maps_deviations/), so the
  # manifest names a folder of our own: symlinks to the step-0/1 outputs m02
  # and m03 read, never the original session folder.
  src="${NM_RESULTS}/${id}/${tp}"
  ses="${dir}/session"
  mkdir -p "${ses}/anat" "${ses}/qc" "${ses}/logs/.state"
  ln -sfn "${src}/anat/maps_ukb_space" "${ses}/anat/maps_ukb_space"
  for q in anat dwi; do
    if [[ -d "${src}/qc/${q}" ]]; then ln -sfn "${src}/qc/${q}" "${ses}/qc/${q}"; fi
  done
  if [[ -e "${src}/logs/.state/done_a06" ]]; then
    ln -sfn "${src}/logs/.state/done_a06" "${ses}/logs/.state/done_a06"
  fi
  printf '%s\t%s\t%s\n' "${id}" "${tp}" "${ses}" > "${dir}/manifest.tsv"
  # Scanner and sequence the store does not know: n01 relabels them.
  printf 'id\ttimepoint\tage\tsex\tscanner\tsequence\thc_adaptation\tqc\n%s\t%s\t%s\t%s\tunknown_site\tunknown_sequence\t0\t1\n' \
    "${id}" "${tp}" "${age}" "${sex}" > "${dir}/demographics.tsv"
  echo "== ${id} ${tp} (age ${age}, sex ${sex})"
  # Step 2's QC summary: n01 reads it to leave out incomplete scans.
  "${NM_PYTHON}" "${NM}/src/matrices/m02_collect_qc.py" "${dir}/manifest.tsv" --output-dir "${dir}"
  "${NM_PYTHON}" "${NM}/src/matrices/m03_build_matrices.py" "${dir}/manifest.tsv" \
    --output-dir "${dir}" --voxel-index "${NM_MASK_2MM_VOXEL_INDEX}" \
    --maps-subdir anat/maps_ukb_space --markers "${MARKERS[@]}" --cores 4
  marker_args=()
  for m in "${MARKERS[@]}"; do marker_args+=(--marker "${m}"); done
  "${NM}/bin/nm_4_normative.sh" --demographics "${dir}/demographics.tsv" --mode apply \
    --models "${STORE}" --matrices "${dir}" --results "${dir}/results" \
    --manifest "${dir}/manifest.tsv" --space ukb --n-jobs "${n_jobs}" "${marker_args[@]}"
done 3< "${sessions}"
