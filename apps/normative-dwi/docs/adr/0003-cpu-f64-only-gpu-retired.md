# ADR-0003: one float64 kernel on the CPU; the WebGPU predictor is retired

- Status: accepted
- Date: 2026-12-08
- Supersedes: [ADR-0001](0001-cpu-f64-reference-gpu-f32.md)

The app and the command line score with one kernel, `packages/normative-dwi/src/predictor/kernel.js`, in float64 on the CPU. The WebGPU float32 adapter, the Compute choice under Advanced settings and the GPU parity tests are removed.

## Why

The models changed with the move to nm_pipeline's nmzarr 0.3 store. Each voxel now uses its own subset of three covariates (age, log CSF probability, log WM probability), so the design width varies from voxel to voxel (13, 19 or 25 weights), and every covariate is clamped to its training range. Porting that to WGSL would mean a second implementation with a looser tolerance (1e-3), kept in step with the first. ADR-0001 already measured that the GPU did not make a run faster, because reading the parameters takes most of the time. With 0.3 the kernel scores one marker over the whole brain in about 4 s, again mostly spent reading the store. The GPU gave no speed and cost a second implementation.

## Consequences

- One implementation is checked against nm_pipeline at three levels:
  - in CI, on nm_pipeline's fits to simulated data (`test/reference/synthetic-pcn.json`, |Δz| ≤ 1.1e-14);
  - locally, on the real-store fixtures (`validation/make_fixtures.py`, about 1,175 cases per marker);
  - locally, on whole brains, against nm_pipeline's own `--mode apply` z-maps (`validation/applyukb_reference.sh`, tier 1).
- The app's z-maps are the command line's, byte for byte before compression.
- The store is read in blocks of 16,384 voxels (about 420 MB peak for one marker), not all at once: a marker's precision matrices alone are about 790 MB.
- A GPU path could come back for a model whose prediction is heavy enough to need one. It would then be checked against this kernel, as ADR-0001 describes.
