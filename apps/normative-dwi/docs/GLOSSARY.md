# Normative DWI

Scoring one person's diffusion microstructure against voxelwise normative models of the UK Biobank population.

## Inputs

**Marker**:
One diffusion microstructure measure with its own normative models: FA, MD (from DTI), ICVF, ISOVF or OD (from NODDI).
_Avoid_: modality, metric, measure, response variable

**Map**:
One subject's image of one marker, already in template space.
_Avoid_: scan, volume, image (alone)

**Template space**:
The UK Biobank 2 mm grid (97×115×97) that every map and every model shares.
_Avoid_: UKB space, MNI space, standard space

**Tissue map**:
One subject's SynthSeg probability of CSF (probCSF) or of white matter (probWM) in template space. The models use its log as a covariate.
_Avoid_: segmentation, tissue mask, posterior

**Background image**:
A structural image of the subject (T1-weighted or FLAIR), registered to template space at any resolution, shown under a z-map for display only.
_Avoid_: anatomy, underlay, template

**Covariates**:
What the voxel models condition on: the subject's age, and at each voxel the log of the tissue maps' CSF and WM probabilities. Sex is a batch effect.
_Avoid_: demographics, metadata

**Batch effect**:
A grouping the models fit an offset for: sex, scanner and sequence. A subject is scored at their sex and at the store's most common scanner and sequence (apply mode), so site effects are not removed.
_Avoid_: site correction, harmonisation

## Models

**Store**:
The published set of trained voxel models for every marker, together with the template-space grid they live on.
_Avoid_: model file, database, zarr (alone)

**Voxel model**:
The fitted normative distribution of one marker at one voxel, as a function of the covariates.
_Avoid_: regression, fit, BLR (alone)

**Modelled voxel**:
A voxel of template space for which the store holds a voxel model of the marker in question.
_Avoid_: valid voxel, in-mask voxel

**Training range**:
The span of each covariate a voxel model was fitted on. A value outside it is clamped: scored at the range's nearest end, never extrapolated.
_Avoid_: covariate range, support

## Outputs

**Z-score**:
How many standard deviations a map's value lies from the voxel model's expectation for the subject's covariates.
_Avoid_: deviation, deviation score, centile

**Z-map**:
The image of z-scores for one map, zero wherever the voxel is not modelled, the map has no value, or either tissue probability has no finite log. An ISOVF z-map is also zero wherever FA is zero or not a number (outside the diffusion field of view).
_Avoid_: deviation map, result

**Out-of-range mask**:
For one marker, which covariates were clamped at each scored voxel: 1 age, 2 CSF, 4 WM, summed.
_Avoid_: extrapolation map, flag map
