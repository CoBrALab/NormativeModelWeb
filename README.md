# NormativeModelWeb

This repository develops **Normative DWI** ([`apps/normative-dwi`](apps/normative-dwi/README.md)), a browser-only [Neurodesk webapp](https://github.com/neurodesk/webapps) that scores DTI/NODDI maps against the voxelwise normative models trained in [nm_pipeline](https://github.com/parent41/nm_pipeline) (nmzarr 0.3, scored as its `--mode apply` does), and its package and command line ([`packages/normative-dwi`](packages/normative-dwi/README.md)). Both are laid out exactly as they will sit in `neurodesk/webapps`, and this repository adds what they need to build and test against the real upstream code.

## Layout

| Path | What |
|---|---|
| `apps/normative-dwi/` | The app (UI, browser cache), with its docs (`docs/`: glossary, ADRs) |
| `packages/normative-dwi/` | `@neurodesk/normative-dwi`: store reader, float64 kernel, image I/O and the `normative-dwi` command line, with their tests and the Python oracle (`validation/`) |
| `vendor/webapps/` | `neurodesk/webapps` as a submodule, pinned to a commit; supplies the shared components, build scripts and checks |
| `upstream/registry.patch` | Everything the app changes upstream outside `apps/normative-dwi` and `packages/normative-dwi`: registry entries, citations, test lists, the command-line exception, e2e test data, changeset |
| `tools/link-upstream.sh` | Development wiring: installs the submodule, applies the patch, symlinks the app and package into it, installs this workspace |
| `tools/export-upstream.sh` | Makes an upstream-ready tree (see Upstreaming) |
| `tools/build-pages.sh` | Builds `apps/normative-dwi/dist` for GitHub Pages (`/NormativeModelWeb/`). Not exported upstream |
| `benchmark/` | Speed and storage of the app's path (nmzarr store + kernel) against the training archives scored by PCNtoolkit, on synthetic models ([results](benchmark/RESULTS.md)). Historical: it measured the 0.1 store and no longer runs. Not exported upstream |

`scripts`, `site`, `test-utils` and `eslint.config.js` are symlinks into `vendor/webapps`, so the app's `../../…` paths resolve as they will upstream. The shared components package is a member of this workspace, so the app and package depend on it with `workspace:*`, and the app depends on the package the same way. `@playwright/test` is linked to the submodule's copy, so upstream's test helpers and the app's specs load a single Playwright.

## Setup

You need Node ≥ 22.12 with corepack. pnpm 11.7 is pinned in `package.json`.

```bash
git submodule update --init
bash tools/link-upstream.sh
pnpm dev        # http://localhost:5173/normative-dwi/
pnpm test       # the package's and the app's Node tests
node packages/normative-dwi/bin/normative-dwi.js --help
```

See the [app README](apps/normative-dwi/README.md) for the model store and the UI, and the [package README](packages/normative-dwi/README.md) for the command line, the code, and the tests and their data variables.

## Results (2026-12-08)

The Node tests (`test/`) are in `packages/normative-dwi`, and the browser specs (`e2e/`) are in `apps/normative-dwi`. The oracle is nm_pipeline itself: `n01_blr.predict`, its store reader (`n01_store`) and, for whole brains, its `--mode apply` run.

| Check | What it compares | Tolerance | Result |
|---|---|---|---|
| `test/kernel.test.js` (committed, runs in CI) | Kernel vs nm_pipeline on models it fitted to simulated data (`test/reference/synthetic-pcn.json`): 12 voxels covering all four covariate subsets and permuted batch columns, 24 cases each, incl. clamped ages and tissue probabilities, probabilities with no finite log and \|ys\| up to 12 | \|Δz\| < 1e-6 | ≤ 1.1e-14 |
| `test/kernel.test.js` | Kernel vs nm_pipeline on real-store voxels (local fixtures, `validation/make_fixtures.py`): 55 voxels and about 1,175 cases per marker, incl. shard edges and the worst-conditioned precision matrices | \|Δz\| < 1e-6 | pass |
| `test/kernel.test.js` | Cubic B-spline basis vs scipy, extrapolation included | 1e-12 | pass |
| `test/model-store.test.js` | Rows streamed from the real store reproduce the fixtures; levels (Scanner=cheadle, Sequence=UKB) as nm_pipeline picks them | \|Δz\| < 1e-6 | pass |
| `test/end-to-end.test.js` (tier 1) | Whole brain, all five markers: maps in → z-maps out vs nm_pipeline's own `--mode apply` z-maps for the same session (`validation/applyukb_reference.sh`) | rel. < 1e-5, same scored voxels | 0 |
| `test/cli.test.js` | The command line on a generated store, every voxel vs the kernel; and the tier-1 session through the command line | 0 / rel. < 1e-5 | 0 / 0 |
| `e2e/synthetic.spec.js` | Whole UI on a generated store: z-maps and out-of-range masks vs the kernel | rel. < 1e-6 / exact | pass |
| `e2e/app.spec.js` | Whole UI on the tier-1 session, all five markers, vs nm_pipeline | rel. < 1e-5 | 0 (26 s for five markers) |

Tier 1 is checked so far on one session (sub-002S6652, age 86: age is clamped at every voxel). The 24 `test_adni` sessions are being added.

## Data

The model store, the parity fixtures (`packages/normative-dwi/test/fixtures/`, gitignored) and the tier-1 reference z-maps all derive from UK Biobank or from subjects. None of them is in this repository, and none may be committed. The one exception is the UK Biobank templates the raw-data mode registers to (`apps/normative-dwi/templates/`), which the app ships with: redistributing them was confirmed with UK Biobank. The tests that need them skip without them. The browser tests and CI use a generated store with random parameters instead, and CI checks the kernel against nm_pipeline's own fits to simulated data (`packages/normative-dwi/test/reference/`).

## Publishing the model store

The store's redistribution terms are still open. Once publication is cleared:

1. Run `packages/normative-dwi/scripts/prepare_store_release.py`. It writes `models/normative-dwi.manifest.json`.
2. Upload its output to the `neurodeskorg/webapps` Hugging Face dataset.
3. Rerun it with `--base-url` set to the pinned resolve URL.
4. Set `DEFAULT_STORE_URL` in `apps/normative-dwi/src/config.ts`, and `model_manifest` in the registry patch.

## GitHub Pages

`.github/workflows/deploy-pages.yml` builds and deploys `apps/normative-dwi` to `https://cobralab.github.io/NormativeModelWeb/` on pushes to `main` (and manual runs). Enable **Settings → Pages → Build and deployment → Source: GitHub Actions** once on the repository.

To build the same bundle locally:

```bash
bash tools/build-pages.sh
```

`build-pages.sh` runs `WEBAPPS_BASE_PATH=/NormativeModelWeb/ pnpm --filter normative-dwi build`, adds `.nojekyll`, disables Neurodesk's GA4 script for the self-hosted copy, and rewrites the shell's "More Apps" and source links. The upstream theme script already bundles `coi-serviceworker.js` into `dist/`, so cross-origin isolation works on GitHub Pages without custom server headers. Because the site is served over HTTPS, model stores work from a local folder, `http://127.0.0.1` (`serve-store.mjs`), or any HTTPS host that supports CORS and HTTP Range (including suffix ranges).

## Upstreaming

```bash
git -C vendor/webapps worktree add --detach /tmp/webapps-upstream origin/main
bash tools/export-upstream.sh /tmp/webapps-upstream
cd /tmp/webapps-upstream && pnpm test:contracts && pnpm --filter normative-dwi build && pnpm --filter @neurodesk/normative-dwi test
```

`export-upstream.sh` does three things:
- copies `apps/normative-dwi` and `packages/normative-dwi` as real directories, with their docs, Python tools, READMEs and CHANGELOGs, but no local data;
- applies `upstream/registry.patch`, which carries the registry and app-information entries, the `REQUIRED_METHODS` entry, the `registry/standalone-exceptions.json` entry, the offline-executables row, the e2e test-data entries and the changeset (the desktop workflow is `apps/normative-dwi/test/offline.mjs`, which upstream discovers);
- regenerates `pnpm-lock.yaml`. The patch does not carry the lockfile, because its entries depend on the upstream commit; the regenerated lockfile belongs in the upstream PR.

The upstream pull request is that tree's diff, lockfile included.

On upstream `bfadef04` (the current pin), the root contract tests then pass (680/682, 2026-10-19). The two failures need the app's example (`app-examples` and `agentic-catalog`). Playwright discovery for calmar and easy-mp2rage needs `TMPDIR` set; without it, those two tests fail on unmodified `bfadef04` too. `pnpm lint` passes.

Still open before the upstream PR:
- a pinned example in `examples.json`, locked with `scripts/lock-example-assets.mjs`;
- the public store;
- then `pnpm audit:interfaces`, `pnpm test:mobile` and `pnpm test:interface-workflows`.

## Licence

MIT; see [LICENSE](LICENSE). The licence does not cover the model store or the parity fixtures, which derive from UK Biobank data and are not distributed with this repository, nor the UK Biobank templates in `apps/normative-dwi/templates/`.
