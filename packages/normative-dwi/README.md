# @neurodesk/normative-dwi

The science of the Normative DWI web app: it reads the model store, computes the float64 z-scores and reads and writes the images. The web app imports it from here, and a command line runs it in Node. The terms are defined in the app's [glossary](../../apps/normative-dwi/docs/GLOSSARY.md), and the design decisions are in its [ADRs](../../apps/normative-dwi/docs/adr/).

## Code

| Path | Role |
|---|---|
| `src/model-store/` | Opens an nmzarr store (format 0.3) from a URL, a folder or any zarrita store, checks its model design and layout, and streams one marker's voxel models in blocks. `design.js` also picks the levels a subject is scored at |
| `src/predictor/kernel.js` | The float64 z-score kernel: nm_pipeline's BLR prediction for its SynthSeg design (age, log probCSF, log probWM), with every covariate clamped to the training range |
| `src/subject-image/` | Reads a map, matches it to the store grid through the affines, and writes the z-map and out-of-range NIfTIs |
| `src/score.js` | Scores one map against one marker's models. The web app and the command line both call it |
| `src/node.js` | Node only: a store in a local folder, maps and z-maps as files, `self-check` |
| `src/synthetic-store.js` | A small store with random parameters and maps on its grid, for `self-check` and the tests |
| `bin/normative-dwi.js` | The command line |
| `validation/` | The Python oracle, which runs nm_pipeline's own code: the committed reference, the parity fixtures and the whole-brain apply-ukb reference z-maps |
| `scripts/prepare_store_release.py` | Writes the store's release manifest |

The modules are plain JavaScript. Their types are in the `.d.ts` file next to each one.

## Command line

`normative-dwi` scores maps the way the web app does, and writes the same files:

```bash
normative-dwi --store models_v03.zarr --age 72 --sex female \
  --prob-csf sub-01_probCSF.nii.gz --prob-wm sub-01_probWM.nii.gz -o results \
  sub-01_FA.nii.gz sub-01_MD.nii.gz sub-01_ICVF.nii.gz sub-01_ISOVF.nii.gz sub-01_OD.nii.gz
```

- **Store:** `--store` takes a local nmzarr 0.3 store folder, such as nm_pipeline's `models_v03.zarr`. There is no default: the UK Biobank-derived store is not cleared for redistribution.
- **Maps:** the inputs are FA, MD, ICVF, ISOVF or OD maps, in any subset, on the UK Biobank 2 mm grid. ISOVF needs the FA map in the same run: as in nm_pipeline, it is scored only where FA is a number other than 0. The marker comes from the file name (`FA`, `MD`, `ICVF`/`NDI`, `ISOVF`/`FWF`/`FISO` or `OD`/`ODI` as a separate word). For any other name, or one that also names a tissue probability (`space-FA_label-WM_probseg`), give it with `--marker FILE=MARKER`, which takes the same names and aliases.
- **Tissue maps:** `--prob-csf` and `--prob-wm` are required. They are the subject's SynthSeg CSF and white-matter probabilities on the same grid, which the models use as covariates (as log(p + 10⁻⁶)). A voxel where either one is −10⁻⁶ or less, or not a number, has no log and is not scored, whether or not its model uses it.
- **Site:** the subject is scored as nm_pipeline's `--mode apply` scores a site the store does not know: at their sex and at the store's most common scanner and sequence (for the UK Biobank models, Scanner=cheadle and Sequence=UKB). Site effects are **not** removed.
- **Never extrapolated:** an age or tissue probability outside a voxel's training range is scored at the range's nearest end. A warning says how many voxels this affected.
- **Output:** in the output folder (`-o`, by default the current folder), on the map's own grid:
  - `<MARKER>_zscore.nii.gz`: the z-map, 0 where unscored.
  - `<MARKER>_outside_range.nii.gz`: a uint8 mask of the covariates that were clamped at each voxel (1 age, 2 CSF, 4 WM, summed).

  An existing file is never overwritten: the write itself refuses one (`wx`), even one that appears during the run.
- **Checks:** every input is checked before any is scored: the covariates, the tissue maps, each map's marker, the store's markers and each map's grid. The z-maps are held until every map is scored, so a map that fails later (for example, a marker fitted with another design) stops the run with nothing written. If a write fails, the z-maps this run already wrote are removed. A map in which no voxel can be scored is a failure.
- **Exit status:** 0 on success, 1 when the inputs or the scoring fail, 2 on a usage error (a missing or repeated option, an age not written as decimal digits, no tissue maps, no map).
- **Messages:** progress, the levels each marker was scored at and the warnings (voxels left unscored, covariates clamped) go to standard error. The z-map paths go to standard output; each out-of-range mask is written next to its z-map and not listed.
- **Speed:** it runs on one CPU core. One marker over the whole brain takes about 4 s, with about 420 MB peak memory: the store is read in blocks of 16,384 voxels.

`normative-dwi self-check` writes a generated store and map to a temporary folder, scores them, and checks the z-map against the kernel.

There is no packaged release yet. `release.json` and the `normative-dwi-native.yml` workflow come with the public store, together with a `download-models` command that fetches it. Until then, run the command line from a checkout:

```bash
node packages/normative-dwi/bin/normative-dwi.js --help
```

## Tests

```bash
pnpm --filter @neurodesk/normative-dwi test
```

The tests need no data:

- They check the kernel against nm_pipeline's own fits to simulated data, in `test/reference/synthetic-pcn.json`, made by `validation/make_synthetic_reference.py`. Its voxels use every covariate subset, and its cases include ages and probabilities outside the training range.
- They check the store reader and the image I/O on a generated store.
- They run the command line end to end on a generated store, and compare each z-map with the kernel voxel by voxel.

Tests that need real data skip without it:

- `test/fixtures/` comes from `validation/make_fixtures.py`. It holds UK Biobank-derived parameters, so it is never committed.
- `NMZARR_STORE` points at the real store.
- `NORMATIVE_E2E_DIR` points at the output of `validation/applyukb_reference.sh`: nm_pipeline's own `--mode apply` z-maps, one session at a time. With it, both the module chain and the command line are compared with them (tier 1). `NORMATIVE_E2E_SESSIONS` sets how many sessions `end-to-end.test.js` checks (default 3).
- `NORMATIVE_TEMPLATE_NIFTI` points at a UK Biobank 2 mm template.
