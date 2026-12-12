// How the raw pipeline spends the user's thread budget (Advanced settings → Threads). The steps
// run one after another, so each tool may use the whole budget, within its own limits:
//   SynthStrip   ONNX Runtime's WebAssembly threads
//   shoreline    rayon threads, at most shoreline's MAX_THREADS (its gain flattens beyond 8)
//   greedy       rayon threads, at most 8 as upstream's greedy app (1 runs the single-threaded build)
//   denoise      DenoiseImage slabs at once (denoise-slabs.js), one single-threaded module each
//   syn          SyN-SDC kernel workers: the pipeline runs at most 2 registrations at once
//   noddi        NODDI chunk workers: plain workers, so they need no cross-origin isolation
// Every tool but the NODDI workers is WebAssembly linked with threads (shared memory), which needs
// SharedArrayBuffer, so without cross-origin isolation they get 1. The DTI fit (niimath dtifit),
// N4, BET and PyHySCO always run on 1 thread (N4: the pinned ITK-Wasm toolchain builds ITK without
// threads), and MindGrab's CPU backend (SyN-SDC's EPI mask) sizes its own pool from the device.
import { MAX_THREADS as SHORELINE_MAX_THREADS } from "@neurodesk/shoreline";

/** Registrations SyN-SDC runs at once (@neurodesk/sdc/syn: epi2anat and the MNI affine). */
const SYN_PARALLEL = 2;
/** Upstream's greedy app's pool cap (packages/greedy loadGreedy); the threaded build's memory is capped at 2 GiB. */
const GREEDY_MAX_THREADS = 8;

/**
 * @param {{ threads: number, isolated: boolean }} options the budget (a positive integer) and
 *   whether threaded WebAssembly can run (crossOriginIsolated and SharedArrayBuffer)
 * @returns {{ budget: number, isolated: boolean, synthstrip: number, shoreline: number, greedy: number,
 *   denoise: number, syn: number, noddi: number }}
 */
export function threadPlan({ threads, isolated }) {
  const budget = Number.isInteger(threads) && threads >= 1 ? threads : 1;
  const shared = isolated ? budget : 1;
  return {
    budget,
    isolated,
    synthstrip: shared,
    shoreline: Math.min(shared, SHORELINE_MAX_THREADS),
    greedy: Math.min(shared, GREEDY_MAX_THREADS),
    denoise: shared,
    syn: Math.min(shared, SYN_PARALLEL),
    noddi: budget,
  };
}

/** The plan as one log line. */
export function describePlan(plan) {
  const parts = [
    `SynthStrip ${plan.synthstrip}`,
    `DenoiseImage slabs ${plan.denoise}`,
    `SyN-SDC ${plan.syn} kernel${plan.syn === 1 ? "" : "s"} at once`,
    `shoreline ${plan.shoreline}`,
    `NODDI fit workers ${plan.noddi}`,
    `greedy ${plan.greedy}`,
  ];
  const note = plan.isolated ? "" : " (the page is not cross-origin isolated, so threaded WebAssembly runs on 1 thread)";
  return `Threads: ${plan.budget}${note}: ${parts.join(", ")}; N4, BET, PyHySCO and the DTI fit use 1`;
}
