/** a01's N4BiasFieldCorrection arguments, for the ANTs N4 WebAssembly module and the Node tools alike. */
export function a01N4Arguments(files: { input: string; weight: string; corrected: string; bias: string }): string[];
/** a01 runs mri_synthseg without --fast: flip averaging and topology postprocessing, MRI contrast. */
export const SYNTHSEG_OPTIONS: Readonly<{ fast: false; ct: false }>;
