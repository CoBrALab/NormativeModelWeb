// How the raw pipeline spends the user's thread budget (Advanced settings → Threads). The steps
// run one after another, so each tool may use the whole budget, within its own limits:
//   SynthStrip   ONNX Runtime's WebAssembly threads
//   shoreline    rayon threads, at most shoreline's MAX_THREADS (its gain flattens beyond 8)
//   greedy       rayon threads (the threaded build; 1 runs the single-threaded build)
//   fits         DTI and NODDI chunk workers: plain workers, so they need no cross-origin isolation
//   denoise      DenoiseImage slabs at once (denoise-slabs.js), one single-threaded module each;
//                the module's memory is shared, so raw mode needs cross-origin isolation anyway
//   syn          SyN-SDC kernel workers: the pipeline runs at most 2 registrations at once
// Threaded WebAssembly needs SharedArrayBuffer, so without cross-origin isolation every tool but
// the fits and the denoise slabs runs on 1 thread. N4, BET and PyHySCO always run on 1 thread
// (the pinned ITK-Wasm toolchain builds ITK without threads), and MindGrab's CPU backend
// (SyN-SDC's EPI mask) sizes its own pool from the device.
import { MAX_THREADS as SHORELINE_MAX_THREADS } from "@neurodesk/shoreline";

/** Registrations SyN-SDC runs at once (@neurodesk/sdc/syn: epi2anat and the MNI affine). */
const SYN_PARALLEL = 2;

/**
 * @param {{ threads: number, isolated: boolean }} options the budget (a positive integer) and
 *   whether threaded WebAssembly can run (crossOriginIsolated and SharedArrayBuffer)
 * @returns {{ synthstrip: number, shoreline: number, greedy: number, fits: number, denoise: number, syn: number }}
 */
export function threadPlan({ threads, isolated }) {
  const budget = Number.isInteger(threads) && threads >= 1 ? threads : 1;
  const shared = isolated ? budget : 1;
  return {
    synthstrip: shared,
    shoreline: Math.min(shared, SHORELINE_MAX_THREADS),
    greedy: shared,
    fits: budget,
    denoise: budget,
    syn: Math.min(budget, SYN_PARALLEL),
  };
}

/** The plan as one log line. */
export function describePlan(threads, plan, isolated) {
  const parts = [
    `SynthStrip ${plan.synthstrip}`,
    `shoreline ${plan.shoreline}`,
    `DTI/NODDI fits ${plan.fits}`,
    `DenoiseImage slabs ${plan.denoise}`,
    `greedy ${plan.greedy}`,
    `SyN-SDC ${plan.syn} kernel${plan.syn === 1 ? "" : "s"} at once`,
  ];
  const note = isolated ? "" : " (the page is not cross-origin isolated, so threaded WebAssembly runs on 1 thread)";
  return `Threads: ${threads}${note}: ${parts.join(", ")}; N4, BET and PyHySCO use 1`;
}
