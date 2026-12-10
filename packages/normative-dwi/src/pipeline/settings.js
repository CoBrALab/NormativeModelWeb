// Tool settings that follow nm_pipeline, shared by the Node validation tools
// (validation/raw-pipeline/node-tools.mjs) and the app's browser worker.

/** N4 exactly as a01 calls it: -x mask -s 4 -b [200] -c [50x50x50x50,1e-7]. */
export function a01N4Arguments({ input, weight, corrected, bias }) {
  return ["-d", "3", "-i", input, "-x", weight, "-s", "4", "-b", "[200]", "-c", "[50x50x50x50,1e-7]", "-o", `[${corrected},${bias}]`];
}

/** SynthSeg as a01 runs mri_synthseg: no --fast (flip averaging and topology postprocessing), an MRI input whatever its sign. */
export const SYNTHSEG_OPTIONS = Object.freeze({ fast: false, ct: false });
