# VoxNormWeb

VoxNormWeb scores one person's diffusion microstructure maps against voxelwise normative models of the UK Biobank population and writes a z-score map for each. It starts from raw DWI and T1 data or from maps already in UK Biobank space. Everything runs in the browser: the data are never uploaded, and the only downloads are the model store and, for raw data, pinned model files.

- **Raw data** (*Raw DWI and T1*): see [Raw data](#raw-data).
- **Inputs** (*Maps in UK Biobank space*):
  - FA and MD (DTI), and ICVF, ISOVF and OD (NODDI) maps, any subset (ISOVF needs FA too: it is scored only where FA is a number other than 0), processed as in nm_pipeline and on the UK Biobank 2 mm grid (97×115×97);
  - the subject's SynthSeg CSF and white-matter probability maps (`probCSF`, `probWM`) on the same grid, which are required;
  - the subject's age and sex.
- **Models:** a model store in nmzarr format 0.3 (Zarr v3), such as nm_pipeline's `models_v03.zarr`. Each voxel and marker has a PCNtoolkit 1.4.0 (fork gdevenyi/PCNToolkit@4219457, not released) Bayesian linear regression:
  - a sinh-arcsinh warp and covariate-dependent noise;
  - cubic B-splines in age and, where they improved the fit, in log CSF and log WM probability;
  - sex, scanner and sequence as batch effects.

  The app refuses a store fitted with any other design.
- **Site:** the subject is scored as nm_pipeline's `--mode apply` scores an unknown site: at their sex, and at the store's most common scanner and sequence (for UK Biobank, cheadle and UKB). **Site effects are not removed**; the page says so next to the inputs.
- **Never extrapolated:** an age or tissue probability outside a voxel's training range is scored at the range's nearest end, as nm_pipeline does. The log says how many voxels this affected.
- **Output:** on the input's grid:
  - `<MARKER>_zscore.nii.gz`, with NIfTI intent 5 (z-score). Voxels that were not scored are written as 0 ([ADR-0002](docs/adr/0002-missing-voxels-written-as-zero.md)).
  - `<MARKER>_outside_range.nii.gz`, a uint8 mask of the covariates clamped at each voxel (1 age, 2 CSF, 4 WM, summed). It is download only.
- **Display:** colour saturates at |z| = L, 3 by default (as in the proc_nm figures). The **±|z|** box in the viewer toolbar sets L from 0.5 to 20. Downloads keep the true values.
- **Background (optional):** a T1-weighted or FLAIR image registered to UK Biobank space, at any resolution, shown under the z-map. Over it, each voxel's opacity is min(1, |z|/L), with L the colour limit, so near-normal voxels let the anatomy through; with **From |z|** off (viewer toolbar, top right), the **Overlay** slider sets one opacity for every scored voxel instead. Unscored voxels stay transparent either way. The display is interpolated between the 2 mm voxels; the readout gives each voxel's true z. It is for display only. The app checks that it covers the maps' field of view, not that it is registered.
- **Compute:** one float64 kernel on the CPU ([ADR-0003](docs/adr/0003-cpu-f64-only-gpu-retired.md)). On real subjects, it reproduces nm_pipeline's own z-maps voxel for voxel.
- **Command line:** [`@neurodesk/voxnormweb`](../../packages/voxnormweb/README.md) holds the store reader, the CPU kernel and the image I/O this app uses. Its `voxnormweb` command line writes the same z-maps from a local store folder.

Terms are defined in [docs/GLOSSARY.md](docs/GLOSSARY.md).

## Raw data

Drop or pick, in one go or in turn (for example `anat/`, then `dwi/`):

- the DWI series with its `.bval`, `.bvec` and BIDS `.json` (the phase-encoding direction and total readout time come from the sidecar, or are entered by hand);
- a T1-weighted image (`*_T1w`, or the one other image);
- optionally a reverse phase-encoding image: a second, shorter series with its `.bval`, or a BIDS field map `*_epi` (its first volume is the b0). It must be on the series' grid.

The page runs [`runRawPipeline`](../../packages/voxnormweb/src/pipeline/index.js) in a worker, with each neurodesk package's browser build as its tools (`src/raw/browser-tools.js`), then scores the maps it makes as in maps mode. The UK Biobank-space T1 becomes the viewer's background, for checking the registration.

| Stage | Tools |
|---|---|
| T1 | SynthStrip (no CSF), N4, Rician denoising, SynthSeg (WebGPU) |
| Susceptibility field | PyHySCO with the reverse image; otherwise SyN-SDC with the T1; or none |
| Eddy currents and motion | shoreline, with the field |
| Fits | DTI (niimath dtifit) and NODDI (AMICO), in BET masks |
| Registration | greedy: FA → T1 rigid, then T1 + FA → UK Biobank affine and deformable |

- **WebGPU** is needed for SynthSeg. Its largest GPU buffer is 288 bytes per padded voxel, so a whole 1 mm head (about 4 GiB) does not fit: SynthSeg runs on a crop around the brain that keeps its 32-voxel grid and intensity rescale, sized to the device's buffer limit. A brain too large even for that is refused right after SynthStrip.
- **Templates:** the four UK Biobank templates nm_pipeline registers to ship with the app ([`assets/`](assets/README.md)).
- **Time:** about 20 minutes on one ADNI session in headless Chromium without a GPU; the denoising, the fits and the registration take most of it.
- **Threads:** **Advanced settings → Threads** (raw mode) sets how many CPU threads preprocessing may use (empty: all the threads the browser reports). The steps run one after another, so each threaded tool gets the whole budget within its own limit ([`src/raw/threads.js`](src/raw/threads.js)): SynthStrip (ONNX Runtime); DenoiseImage, which runs in z-slabs with a 16-slice halo, one single-threaded module per slab, and gives the one-thread result ([`src/raw/denoise-slabs.js`](src/raw/denoise-slabs.js)); SyN-SDC, at most two registrations at once; shoreline (at most 8); the NODDI fit's chunk workers; and greedy (its threaded build, at most 8 threads as upstream's greedy app; one thread runs the single-threaded build). The DTI fit (one niimath dtifit worker), N4, BET and PyHySCO run on one thread (N4: the pinned ITK-Wasm toolchain builds ITK without threads); MindGrab's CPU backend sizes its own pool. Every tool but the NODDI workers is WebAssembly with shared memory, which needs cross-origin isolation; without it they run on one thread.
- **Fidelity:** every step but SynthSeg gives the Node pipeline's output exactly; how the Node pipeline compares with nm_pipeline is in [validation/raw-pipeline](../../packages/voxnormweb/validation/raw-pipeline/README.md).
- **Testing settings** (page address, never set by the app): `?synthsegVoxelSize=1.5` runs SynthSeg at 1.5 mm for software WebGPU, whose 1 GiB buffers are too small at 1 mm (its tissue maps do not match nm_pipeline's); `?keepIntermediate` downloads every intermediate as one zip.

## Model store

Until a public store is pinned (`DEFAULT_STORE_URL` in `src/config.ts`), choose one under **Advanced settings**. You can pick a local copy of the store folder, or enter a URL served with HTTP Range requests and CORS:

```bash
node e2e/serve-store.mjs /path/to/models_v03.zarr 8765
```

Only stores at commit-pinned Hugging Face URLs (`https://huggingface.co/…/resolve/<40-hex commit>/…`) are cached in the browser, so a second visit downloads nothing. **Clear cached models** empties that cache.

## Code

The store reader, the CPU kernel, the image I/O and the per-map scoring step are in [`packages/voxnormweb`](../../packages/voxnormweb/README.md), with their tests and the Python oracle. This app adds:

| Path | Role |
|---|---|
| `src/main.ts` | The workflow: maps, covariates, store choice, runs, downloads and automation |
| `src/model-store/persistent-cache.ts` | Cache Storage for stores at commit-pinned Hugging Face URLs, passed to the store reader as its fetch |
| `src/viewer.ts` | NiiVue view of one z-map: CET-D1 at ±L (L = 3 by default, the toolbar's ±\|z\| box), unscored voxels transparent, true-z readout; over a background, alpha modulation by a hidden layer: \|z\| for opacity from \|z\|, the scored mask for uniform opacity |

## Tests

```bash
pnpm test              # Node: response cache, config (no data needed)
pnpm test:e2e          # Chromium on the built app: smoke + the whole UI on a generated store
```

The kernel, store and image I/O tests are in the [package](../../packages/voxnormweb/README.md#tests). The browser tests use its generated store, which has **random** parameters but is written like the real one (sharded, blosc), with maps on its grid in RAS, MINC and LAS layouts.

Tests that need real data skip without it:
- `NMZARR_STORE` points at the real store, and `VOXNORMWEB_E2E_DIR` at the output of `packages/voxnormweb/validation/applyukb_reference.sh` (nm_pipeline's own apply-ukb z-maps, one session at a time). With both, `e2e/app.spec.js` runs a whole session through the UI and compares every z-map with nm_pipeline's.
