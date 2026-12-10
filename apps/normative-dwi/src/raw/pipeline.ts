// The page's side of a raw run: resolves the asset and worker URLs the browser tools need, reads
// the UK Biobank templates, and runs the pipeline worker (worker.js). Cancelling terminates the
// worker, and with it every worker it started.
import registrationWorker from "@neurodesk/hmc-registration/worker?worker&url";
import denoiseWorker from "@neurodesk/ants-denoise/worker?worker&url";
import n4Worker from "@neurodesk/sdc/syn/n4-worker?worker&url";
import fieldFit from "@neurodesk/sdc/field-fit.wasm?url";
import fitWorker from "./fit-worker.js?worker&url";
import dtifitWorker from "./dtifit-worker.js?worker&url";
import templateT1 from "../../templates/UKB_template_T1.nii.gz?url";
import templateFa from "../../templates/UKB_template_FA.nii.gz?url";
import templateT1_2mm from "../../templates/UKB_template_T1_2mm.nii.gz?url";
import templateMask from "../../templates/UKB_template_mask.nii.gz?url";
import type { Correction } from "./inputs.ts";

/** The UK Biobank templates the pipeline registers to, by role: build assets (templates/). */
export const TEMPLATE_URLS = Object.freeze({ t1: templateT1, fa: templateFa, t1_2mm: templateT1_2mm, mask: templateMask });
export type TemplateRole = keyof typeof TEMPLATE_URLS;
export type Templates = Record<TemplateRole, Uint8Array>;

/** The pipeline's steps, as runRawPipeline reports them. */
export const RAW_STEPS = Object.freeze([
  ["t1-mask", "T1 brain mask (SynthStrip)"],
  ["t1-n4", "T1 bias correction (N4)"],
  ["t1-denoise", "T1 denoising"],
  ["t1-segment", "Tissue probabilities (SynthSeg)"],
  ["dwi-field", "Susceptibility field"],
  ["dwi-correct", "Eddy currents and motion (shoreline)"],
  ["dwi-fit", "DTI and NODDI fits"],
  ["register-fa", "FA → T1"],
  ["register-ukb", "T1 → UK Biobank template"],
  ["resample", "Maps to UK Biobank space"],
] as const);
const STEP_WEIGHTS: Record<string, number> = { "t1-mask": 2, "t1-n4": 2, "t1-denoise": 15, "t1-segment": 8, "dwi-field": 10, "dwi-correct": 18, "dwi-fit": 9, "register-fa": 1, "register-ukb": 16, "resample": 3 };

export interface RawInputs {
  t1: Uint8Array;
  dwi: Uint8Array;
  bval: string;
  bvec: string;
  phaseEncodingDirection: string;
  totalReadoutTime: number | null;
  correction: Correction;
  reverseB0?: Uint8Array;
  reverseBval?: string;
}

export interface RawResult {
  /** UK Biobank-space maps (FA, MD, ICVF, ISOVF, OD, probCSF, probWM, mask, t1) as NIfTI bytes. */
  maps: Record<string, Uint8Array>;
  timings: Record<string, number>;
  /** With ?keepIntermediate: every intermediate (NIfTI bytes, or transform text), for validation. */
  intermediate?: Record<string, Uint8Array | string>;
}

/** The templates the app ships with. */
export async function loadTemplates(signal?: AbortSignal): Promise<Templates> {
  const entries = await Promise.all(Object.entries(TEMPLATE_URLS).map(async ([role, url]) => {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(`A UK Biobank template did not load (HTTP ${response.status}).`);
    return [role, new Uint8Array(await response.arrayBuffer())] as const;
  }));
  return Object.fromEntries(entries) as Templates;
}

/** Where the app serves its staged runtime files (public/). */
function urls() {
  const base = new URL(import.meta.env.BASE_URL, location.href).href;
  const absolute = (url: string) => new URL(url, location.href).href;
  return {
    n4Module: `${base}n4/n4-bias.mjs`,
    shorelineThreads: `${base}shoreline-wasm/threads/shoreline_wasm.js`,
    shorelineSingle: `${base}shoreline-wasm/single/shoreline_wasm.js`,
    bet: `${base}bet/bet.wasm`,
    mindgrab: `${base}mindgrab/`,
    fitWorker: absolute(fitWorker),
    dtifitWorker: absolute(dtifitWorker),
    registrationWorker: absolute(registrationWorker),
    denoiseWorker: absolute(denoiseWorker),
    n4Worker: absolute(n4Worker),
    fieldFit: absolute(fieldFit),
  };
}

/**
 * Settings for testing only, from the page URL: ?synthsegVoxelSize=1.5 runs SynthSeg at a coarser
 * voxel size, for devices whose GPU buffers are too small at 1 mm (software WebGPU on a cluster).
 * The tissue maps then differ from nm_pipeline's, so the app never sets it itself.
 * ?keepIntermediate returns every intermediate, which the page saves for comparison with Node.
 */
function testSettings() {
  const params = new URLSearchParams(location.search);
  const size = Number(params.get("synthsegVoxelSize"));
  return { ...(size >= 1 && size <= 3 ? { synthsegVoxelSizeMm: size } : {}), keepIntermediate: params.has("keepIntermediate") };
}

/** Runs the raw pipeline in its worker. onStep gets each step's label as it starts and the overall fraction done. */
export function runRawWorker({ inputs, templates, signal, onStep, onLog }: {
  inputs: RawInputs;
  templates: Templates;
  signal: AbortSignal;
  onStep: (label: string, fraction: number, seconds?: number) => void;
  onLog: (line: string) => void;
}): Promise<RawResult> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    const total = Object.values(STEP_WEIGHTS).reduce((a, b) => a + b, 0);
    let done = 0;
    const finish = () => {
      worker.terminate();
      signal.removeEventListener("abort", abort);
    };
    const abort = () => {
      finish();
      reject(signal.reason ?? new DOMException("Cancelled", "AbortError"));
    };
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = ({ data }) => {
      if (data.log !== undefined) return onLog(data.log);
      if (data.step) {
        const { id, state, seconds } = data.step as { id: string; state: string; seconds?: number };
        const label = RAW_STEPS.find(([step]) => step === id)?.[1] ?? id;
        if (state === "done") done += STEP_WEIGHTS[id] ?? 0;
        return onStep(label, done / total, state === "done" ? seconds : undefined);
      }
      finish();
      if (data.error !== undefined) reject(new Error(data.error));
      else resolve(data.result as RawResult);
    };
    worker.onerror = (event) => {
      finish();
      reject(new Error(event.message || "The pipeline worker failed."));
    };
    worker.postMessage({ urls: urls(), inputs, templates, settings: testSettings() });
  });
}
