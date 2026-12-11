# UK Biobank templates

The raw-data mode registers each subject to these templates, as nm_pipeline does (`nm_pipeline/templates/UKB`). The app ships them as build assets (imported in `src/raw/pipeline.ts`).

| File | Use |
|---|---|
| `UKB_template_T1.nii.gz` | T1 → UKB registration (1 mm) |
| `UKB_template_FA.nii.gz` | The FA channel of the registration |
| `UKB_template_T1_2mm.nii.gz` | The 2 mm output grid |
| `UKB_template_mask.nii.gz` | The registration mask |

They derive from UK Biobank data. Redistributing them with this app was confirmed with UK Biobank; they are the only UK Biobank-derived files in this repository. The MIT licence does not cover them.
