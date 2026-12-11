// Raw DWI + T1 → the UK Biobank-space maps that score.js takes, following nm_pipeline
// (a01, d01–d05, a02, a03, a05) with the neurodesk tools in place of FSL, ANTs and AMICO.
// Every tool is injected, so the same steps run in Node (validation) and in browser workers.
//
// Known departures from nm_pipeline, kept here so the validation report can cite them:
//   - susceptibility field from PyHySCO (reverse-PE b0) or SyN-SDC (T1), not topup or SynB0-DISCO;
//   - in the browser, SynthSeg on a brain-sized crop (cropForSynthseg; CSF r 0.993–0.999 with mri_synthseg);
//     tools may also run SynthSeg at a coarser voxel size (synthsegVoxelSizeMm, for testing on devices
//     with small GPU buffers), which does not reproduce a01's tissue maps;
//   - eddy currents and motion by shoreline; its mask is BET f=0.6 on the uncorrected first b0;
//   - greedy-rs (neurodesk/webapps#1045 or later) in place of C++ Greedy and antsApplyTransforms:
//     the same registration (a02's NMI rigid; a03's two-channel T1 + FA NCC affine and deformable
//     stages with fixed and moving masks) and ITK's BSpline/Gaussian interpolators; GenericLabel is
//     nearest neighbour.
import { B0_THRESHOLD, firstB0, gradientText, padOddSlices, parseBvals, parseBvecs, parseGradients, peVector, planFits, roundToShells } from "./dwi.js";
import { cropForSynthseg, planSynthsegCrop, SYNTHSEG_BYTES_PER_VOXEL, normalizeT1, reorientToStd } from "./t1.js";
import { centerOfMass, determinant3, frame, readVolume, selectFrames, spacing, voxelCount, withData, writeNifti } from "./volume.js";

export { readVolume, writeNifti } from "./volume.js";

/**
 * The steps in order, with weights for one overall progress fraction: about a tenth of each
 * step's seconds in the browser (one ADNI session; SynthSeg and the field vary with the device
 * and the correction).
 */
export const STEPS = Object.freeze([
  { id: "t1-mask", label: "T1 brain mask (SynthStrip, no CSF)", weight: 5 },
  { id: "t1-n4", label: "T1 bias correction (N4)", weight: 2 },
  { id: "t1-denoise", label: "T1 denoising (Rician)", weight: 33 },
  { id: "t1-segment", label: "Tissue probabilities (SynthSeg)", weight: 10 },
  { id: "dwi-field", label: "Susceptibility field", weight: 5 },
  { id: "dwi-correct", label: "Eddy currents and motion (shoreline)", weight: 5 },
  { id: "dwi-fit", label: "DTI and NODDI fits", weight: 24 },
  { id: "register-fa", label: "FA → T1 (rigid) and the FA channel", weight: 2 },
  { id: "register-ukb", label: "T1 → UK Biobank template", weight: 20 },
  { id: "resample", label: "Maps to UK Biobank space", weight: 4 },
]);

const MARKER_MAPS = Object.freeze(["FA", "MD", "ICVF", "OD"]);
/** The susceptibility corrections: from a reverse-PE b0 (PyHySCO), from the T1 (SyN-SDC), or none. */
export const CORRECTIONS = Object.freeze(["reverse", "syn", "none"]);
/** How far (mm) the reverse-PE image's affine may stray from the series' before it counts as another grid. */
const GRID_TOLERANCE = 1e-3;
const MATRIX_IDENTITY = "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** greedy's initial-matrix text: identity rotation, translation com(moving) − com(fixed) (nm_greedy.py com_init). */
export function comInit(fixedMask, movingMask) {
  const f = centerOfMass(fixedMask);
  const m = centerOfMass(movingMask);
  const t = [0, 1, 2].map((a) => m[a] - f[a]);
  return `1 0 0 ${t[0]}\n0 1 0 ${t[1]}\n0 0 1 ${t[2]}\n0 0 0 1\n`;
}

const binary = (volume, test) => withData(volume, Float32Array.from(volume.data.subarray(0, voxelCount(volume)), (v) => (test(v) ? 1 : 0)));
const product = (a, b) => withData(a, Float32Array.from(a.data, (v, i) => v * b.data[i]));
const f32 = (volume) => writeNifti(volume);

/** numpy.percentile(|x[mask]|, q) with linear interpolation. */
export function maskedPercentile(values, mask, q) {
  const inside = [];
  for (let i = 0; i < values.length; i++) if (mask[i] > 0.5) inside.push(Math.abs(values[i]));
  if (!inside.length) return 0;
  const sorted = Float64Array.from(inside).sort();
  const position = (q / 100) * (sorted.length - 1);
  const lower = Math.floor(position);
  const upper = Math.min(lower + 1, sorted.length - 1);
  return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
}

/**
 * nm_denoise (lib_common.sh): scale to 1000 / p99(|x|) inside `mask`, DenoiseImage Gaussian,
 * scale back.
 */
export async function nmDenoise(volume, mask, denoise) {
  const p99 = maskedPercentile(volume.data, mask.data, 99);
  if (!(p99 > 0)) throw new Error(`nm_denoise: the 99th percentile of |x| in the mask is ${p99}.`);
  const factor = 1000 / p99;
  const scaled = withData(volume, Float32Array.from(volume.data, (v) => v * factor));
  const out = await readVolume(await denoise(f32(scaled), { noiseModel: "Gaussian" }));
  return withData(volume, Float32Array.from(out.data, (v) => v / factor));
}

/**
 * Runs the whole pipeline. Every input is checked before the first tool runs.
 * @param inputs.t1 NIfTI bytes
 * @param inputs.dwi NIfTI bytes; inputs.bval, inputs.bvec FSL text
 * @param inputs.phaseEncodingDirection BIDS code (i, i-, j, j-, k, k-); inputs.totalReadoutTime s
 * @param inputs.reverseB0 NIfTI bytes of the reverse-PE image on the series' grid, for "reverse" (its first b0 is used)
 * @param inputs.reverseBval optional bval text for the reverse image (without it, its frame 0 is taken as the b0)
 * @param inputs.correction required: "reverse" | "syn" | "none" (CORRECTIONS)
 * @param templates { t1 (1 mm), fa (1 mm), t1_2mm, mask } NIfTI bytes of the UKB templates
 * @param tools the injected tools (see validation/raw-pipeline/node-tools.mjs for one set)
 * @returns { maps: {FA, MD, ICVF, ISOVF, OD, probCSF, probWM, mask} volumes in UKB 2 mm space,
 *   intermediate: named volumes and texts for QC and validation, plan, timings }
 */
export async function runRawPipeline({ inputs, templates, tools, onStep = () => {}, onLog = () => {}, signal }) {
  const timings = {};
  const intermediate = {};
  const step = async (id, work) => {
    signal?.throwIfAborted();
    onStep(id, "start");
    const started = performance.now();
    const result = await work();
    timings[id] = (performance.now() - started) / 1000;
    onStep(id, "done", timings[id]);
    onLog(`${id}: ${timings[id].toFixed(1)} s`);
    return result;
  };
  const greedy = tools.greedy;

  // --- Inputs: every check before the first tool runs ---
  if (!CORRECTIONS.includes(inputs.correction)) throw new Error(`Susceptibility correction "${inputs.correction}" is not one of ${CORRECTIONS.join(", ")}.`);
  const pe = inputs.phaseEncodingDirection;
  const readout = inputs.totalReadoutTime;
  peVector(pe);
  if (inputs.correction !== "none" && !(readout > 0)) throw new Error("Give the series' total readout time in seconds.");
  const raw = await readVolume(inputs.dwi);
  const { bvals, bvecs } = parseGradients(inputs.bval, inputs.bvec, raw.frames);
  const plan = planFits(bvals);
  onLog(`shells: ${plan.shells.map((s) => `b=${s.b}×${s.count}`).join(", ")}; DTI on b=${plan.b0}+${plan.dtiShell}; ${plan.noddiError ?? `NODDI on b=${plan.b0}+${plan.noddiShells.join("+")}`}`);
  const dwi = padOddSlices(raw);
  const b0 = selectFrames(dwi, [firstB0(bvals)]);
  let reverseB0 = null;
  if (inputs.correction === "reverse") {
    if (!inputs.reverseB0) throw new Error("Reverse-PE correction needs the reverse-PE image.");
    reverseB0 = reverseFirstB0(await readVolume(inputs.reverseB0), inputs.reverseBval, dwi);
  }

  // --- T1 (a01) ---
  const t1 = reorientToStd(await readVolume(inputs.t1));
  intermediate.t1_reorient = t1;
  const t1Mask = await step("t1-mask", async () => withData(t1, Float32Array.from(await tools.synthstrip(t1))));
  intermediate.t1_mask_nocsf = t1Mask;
  // Tools with a GPU buffer limit (the browser) get SynthSeg's crop: check it fits now, not after
  // the minutes of N4 and denoising. The T1 keeps its grid through them, so the plan holds.
  const synthsegLimit = tools.synthsegMaxVoxels && { maxVoxels: tools.synthsegMaxVoxels, voxelSizeMm: tools.synthsegVoxelSizeMm ?? 1 };
  if (synthsegLimit && !planSynthsegCrop(t1, t1Mask, synthsegLimit)) {
    throw new Error(`The brain is too large for SynthSeg on this device's GPU (${Math.floor((tools.synthsegMaxVoxels * SYNTHSEG_BYTES_PER_VOXEL) / 2 ** 20)} MiB buffers), even cropped. Use a device whose GPU allows larger buffers.`);
  }
  const t1N4 = await step("t1-n4", async () => readVolume(await tools.n4(f32(t1), writeNifti(t1Mask, { type: "uint8" }))));
  intermediate.t1_n4 = t1N4;
  const t1Denoised = await step("t1-denoise", async () => readVolume(await tools.denoise(f32(t1N4), { noiseModel: "Rician" })));
  intermediate.t1_n4_denoise = t1Denoised;
  const t1Norm = normalizeT1(t1Denoised, t1Mask);
  intermediate.t1_norm = t1Norm;
  const tissues = await step("t1-segment", async () => {
    // In the browser SynthSeg's GPU buffer holds a brain-sized crop, not a whole head: tools that
    // set synthsegMaxVoxels get cropForSynthseg's crop, which keeps SynthSeg's grid and rescale.
    let input = t1Denoised;
    if (synthsegLimit) {
      input = cropForSynthseg(t1Denoised, t1Mask, synthsegLimit);
      if (input !== t1Denoised) onLog(`SynthSeg on a ${input.dims.join("×")} crop around the brain (GPU memory)`);
    }
    const posteriors = await tools.synthseg(f32(input));
    // a01: each tissue map resampled linearly onto t1_reorient's grid.
    const out = {};
    for (const [name, key] of [["probGM", "gm"], ["probWM", "wm"], ["probCSF", "csf"]]) {
      const native = await readVolume(posteriors[key]);
      out[name] = await readVolume(greedy.reslice_affine_options(f32(t1), f32(native), MATRIX_IDENTITY, false, 0));
    }
    return out;
  });
  Object.assign(intermediate, { synthseg_probGM: tissues.probGM, synthseg_probWM: tissues.probWM, synthseg_probCSF: tissues.probCSF });

  // --- DWI (d01–d05) ---
  const field = await step("dwi-field", async () => {
    if (inputs.correction === "reverse") {
      return withData(dwi, await tools.fieldFromReverse({ image1: b0.data, image2: reverseB0.data, dims: dwi.dims, voxel: spacing(dwi.affine), phaseEncodingDirection: pe, totalReadoutTime: readout }));
    }
    if (inputs.correction === "syn") {
      return withData(dwi, await tools.fieldFromT1({ dwi: f32(dwi), bval: inputs.bval, bvec: inputs.bvec, t1: f32(t1N4), t1Mask: writeNifti(t1Mask, { type: "uint8" }), phaseEncodingDirection: pe, totalReadoutTime: readout }));
    }
    return null;
  });
  if (field) intermediate.field_hz = field;

  const corrected = await step("dwi-correct", async () => {
    const eddyMask = withData(b0, await tools.bet(b0, 0.6));
    intermediate.eddy_mask = eddyMask;
    const text = gradientText(bvals, bvecs);
    const vector = peVector(pe);
    // acqp in FSL's voxel axes: x reversed when the affine has a positive determinant (dwicorrect's acqpRow).
    if (vector[0] && determinant3(dwi.affine) > 0) vector[0] = -vector[0];
    const files = {
      "dwi.nii": f32(dwi),
      "mask.nii": writeNifti(eddyMask, { type: "uint8" }),
      bvals: encoder.encode(text.bval),
      bvecs: encoder.encode(text.bvec),
      acqp: encoder.encode(`${vector.join(" ")} ${readout > 0 ? readout : 0.05}\n`),
      index: encoder.encode(`${bvals.map(() => 1).join(" ")}\n`),
    };
    const args = ["--imain=dwi.nii", "--mask=mask.nii", "--acqp=acqp", "--index=index", "--bvecs=bvecs", "--bvals=bvals", "--out=out",
      "--niter=5", "--fwhm=2", "--flm=quadratic", "--slm=linear", "--ff=5", "--resamp=jac", `--model=${bvals.length - plan.shells[0].count >= 72 ? "shore" : "gp"}`, "--repol", "--ol_type=sw"];
    if (field) {
      files["field.nii"] = f32(field);
      args.push("--field=field.nii");
    }
    const outputs = await tools.shoreline({ files, args });
    const series = await readVolume(outputs["out.nii.gz"] ?? outputs["out.nii"]);
    const rotated = outputs["out.rotated_bvecs"] ? parseBvecs(decoder.decode(outputs["out.rotated_bvecs"]), bvals.length, "shoreline's rotated bvecs") : bvecs;
    return { series, bvecs: rotated, log: outputs["out.log"] ? decoder.decode(outputs["out.log"]) : "" };
  });

  const fits = await step("dwi-fit", async () => {
    // d03: BET f=0.2 on the corrected series' first b0 masks the fits.
    const fitMask = withData(b0, await tools.bet(frame(corrected.series, firstB0(bvals)), 0.2));
    intermediate.fit_mask = fitMask;
    const tensor = await tools.fitDti({ volume: selectFrames(corrected.series, plan.dtiVolumes), bvals: plan.dtiVolumes.map((k) => bvals[k]), bvecs: plan.dtiVolumes.map((k) => corrected.bvecs[k]), mask: fitMask.data });
    const maps = { FA: withData(b0, tensor.FA), MD: withData(b0, tensor.MD) };
    if (plan.noddiVolumes) {
      const rounded = roundToShells(plan.noddiVolumes.map((k) => bvals[k]), [0, ...plan.noddiShells]);
      const noddi = await tools.fitNoddi({ volume: selectFrames(corrected.series, plan.noddiVolumes), bvals: rounded, bvecs: plan.noddiVolumes.map((k) => corrected.bvecs[k]), mask: fitMask.data });
      Object.assign(maps, { ICVF: withData(b0, noddi.ICVF), ISOVF: withData(b0, noddi.ISOVF), OD: withData(b0, noddi.OD) });
    }
    return maps;
  });
  for (const [name, map] of Object.entries(fits)) intermediate[`native_${name}`] = map;

  // --- Registration (a02, a03) ---
  const t1NormBytes = f32(t1Norm);
  const t1MaskBytes = f32(t1Mask);
  const faMask = binary(fits.FA, (v) => v > 1e-12);
  const { rigid, faChannel } = await step("register-fa", async () => {
    const rigid = greedy.register_rigid_masked_wasm(t1NormBytes, f32(fits.FA), t1MaskBytes, "NMI", "100x50x10", false, comInit(t1Mask, faMask));
    return { rigid, faChannel: await faInT1(fits.FA, rigid, t1, t1Mask, tools) };
  });
  intermediate.fa_to_t1 = rigid;
  intermediate.FA_linregT1_nlm_extracted_1mm = faChannel;
  const { affine, warp } = await step("register-ukb", async () => {
    // a03 (nm_greedy_register): T1 and FA channels, weight 1 each; NCC 4x4x4; -gm the UKB mask,
    // -mm the T1 mask; the affine starts from the masks' centres of mass.
    const channels = new greedy.RegistrationChannels();
    try {
      channels.add_channel(1, f32(await readVolume(templates.t1)), t1NormBytes);
      channels.add_channel(1, f32(await readVolume(templates.fa)), f32(faChannel));
      const ukbMask = await readVolume(templates.mask);
      channels.set_fixed_mask(f32(ukbMask));
      channels.set_moving_mask(t1MaskBytes);
      const affine = channels.register_affine(12, "NCC 4x4x4", "100x50x10", false, comInit(ukbMask, t1Mask));
      const result = channels.register_svf("NCC 4x4x4", "100x70x40", affine, 0);
      try {
        return { affine, warp: result.forward };
      } finally {
        result.free?.();
      }
    } finally {
      channels.free?.();
    }
  });
  intermediate.t1_to_ukb_affine = affine;
  intermediate.t1_to_ukb_warp = warp;

  // --- UK Biobank space (a05) ---
  const maps = await step("resample", () => resampleToUkb({ t1, t1Mask, t1Norm, tissues, fits, rigid, affine, warp, templates, tools }));

  return { maps, intermediate, plan, timings, shorelineLog: corrected.log };
}

/**
 * a05: the maps onto the UK Biobank 2 mm grid. The markers go through warp ∘ affine ∘ rigid with
 * BSpline[4], are denoised (nm_denoise, scaled within their own extent there) and masked by their
 * own extent ∩ the T1 brain mask; ISOVF uses the T1 brain mask for both. The tissue maps go
 * through warp ∘ affine with Gaussian[1,2]. Transforms are greedy's: `rigid` T1 →
 * DWI and `affine` UKB → T1 as RAS matrix text, `warp` the UKB-grid displacement field bytes.
 * Exported so the stage can be rerun from saved intermediates.
 */
export async function resampleToUkb({ t1, t1Mask, t1Norm, tissues, fits, rigid, affine, warp, templates, tools }) {
  const greedy = tools.greedy;
  const ukb2 = f32(await readVolume(templates.t1_2mm));
  const t1Grid = f32(t1);
  const viaT1 = async (bytes, interpolation) => readVolume(greedy.reslice_warp_affine_interpolated(ukb2, bytes, warp, affine, null, interpolation, 0));
  const viaDwi = async (bytes, interpolation) => readVolume(greedy.reslice_warp_affine_interpolated(ukb2, bytes, warp, affine, rigid, interpolation, 0));
  const brainUkb = await viaT1(f32(t1Mask), "NN");
  const out = { mask: brainUkb };
  for (const name of ["probCSF", "probWM"]) out[name] = await viaT1(f32(tissues[name]), "GAUSSIAN 1 2");
  // a05's resample_anatomical: BSpline[4] times the T1's own extent.
  out.t1 = product(await viaT1(f32(t1Norm), "BSPLINE 4"), await viaT1(f32(binary(t1Norm, (v) => v > 1e-12)), "NN"));
  for (const name of MARKER_MAPS) {
    if (!fits[name]) continue;
    const own = f32(binary(fits[name], (v) => v > 1e-12));
    const ownUkb = await viaDwi(own, "NN");
    const ownT1 = product(await readVolume(greedy.reslice_affine_interpolated(t1Grid, own, rigid, "NN", 0)), t1Mask);
    const keep = await viaT1(f32(ownT1), "NN");
    const resampled = await viaDwi(f32(fits[name]), "BSPLINE 4");
    out[name] = product(await nmDenoise(resampled, ownUkb, tools.denoise), keep);
  }
  if (fits.ISOVF) {
    const resampled = await viaDwi(f32(fits.ISOVF), "BSPLINE 4");
    out.ISOVF = product(await nmDenoise(resampled, brainUkb, tools.denoise), brainUkb);
  }
  return out;
}

/**
 * a02's FA channel for a03 (FA_linregT1_nlm_extracted_1mm): FA → T1 by the rigid with BSpline[5]
 * onto the T1 at 2 mm (ResampleImage 2x2x2: same origin, size rounded), Gaussian DenoiseImage,
 * times the T1 mask there, then linearly onto the T1's own grid, negatives set to 0, times the mask.
 */
export async function faInT1(fa, rigid, t1, t1Mask, tools) {
  const greedy = tools.greedy;
  const grid2 = { dims: t1.dims.map((n, a) => Math.floor((n * spacing(t1.affine)[a]) / 2 + 0.5)), affine: t1.affine.map((row, r) => (r < 3 ? row.map((v, c) => (c < 3 ? (v / spacing(t1.affine)[c]) * 2 : v)) : [...row])), frames: 1 };
  const t1At2 = f32({ ...grid2, data: new Float32Array(grid2.dims[0] * grid2.dims[1] * grid2.dims[2]) });
  const linreg = await readVolume(greedy.reslice_affine_interpolated(t1At2, f32(fa), rigid, "BSPLINE 5", 0));
  const nlm = await readVolume(await tools.denoise(f32(linreg), { noiseModel: "Gaussian" }));
  const maskAt2 = await readVolume(greedy.reslice_affine_interpolated(t1At2, f32(t1Mask), MATRIX_IDENTITY, "NN", 0));
  const extracted = product(nlm, maskAt2);
  const at1 = await readVolume(greedy.reslice_affine_interpolated(f32(t1), f32(extracted), MATRIX_IDENTITY, "LINEAR", 0));
  return withData(t1, Float32Array.from(at1.data, (v, i) => (v > 0 ? v : 0) * t1Mask.data[i]));
}

/**
 * The reverse-PE image's first b0 (frame 0 without a bval text), padded as the series is. Throws
 * unless it is on the series' grid (dims and affine) and its bval text, when given, fits it.
 */
export function reverseFirstB0(reverseRaw, bvalText, dwi) {
  const reverse = padOddSlices(reverseRaw);
  const sameGrid = reverse.dims.every((d, a) => d === dwi.dims[a]) && reverse.affine.every((row, r) => row.every((v, c) => Math.abs(v - dwi.affine[r][c]) <= GRID_TOLERANCE));
  if (!sameGrid) throw new Error("The reverse-PE image is not on the series' grid (its dimensions or orientation differ).");
  const bvals = bvalText == null ? null : parseBvals(bvalText, "The reverse-PE image's bval file");
  if (bvals && bvals.length !== reverse.frames) throw new Error(`The reverse-PE image has ${reverse.frames} volumes but its bval file lists ${bvals.length}.`);
  const k = bvals ? firstB0(bvals) : 0;
  if (k < 0) throw new Error(`The reverse-PE image has no volume with b < ${B0_THRESHOLD}.`);
  return withData(dwi, frame(reverse, k).data.slice());
}
