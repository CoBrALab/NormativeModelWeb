// The raw pipeline's tools in Node, from the vendored neurodesk/webapps packages
// (vendor/webapps, installed there). For validation runs only: the web app builds the same
// tools on Web Workers. Models come from each package's own cache (downloadModels()).
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { availableParallelism, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { a01N4Arguments } from "../../src/pipeline/settings.js";

const VENDOR = new URL("../../../../vendor/webapps/packages/", import.meta.url);
const pkg = (path) => new URL(path, VENDOR);
const load = (path) => import(pkg(path).href);
/** A directory given in the environment, as a file: URL ending in "/" (relative paths and any characters). */
const dirUrl = (dir) => pathToFileURL(`${resolve(dir)}/`).href;

export { a01N4Arguments };

export async function nodeTools({ threads = availableParallelism(), onLog = () => {} } = {}) {
  const ort = await import(pkg("synthstrip/node_modules/onnxruntime-node/dist/index.js").href).catch(() => load("brain-extraction/node_modules/onnxruntime-node/dist/index.js"));
  const { runSynthstrip } = await load("synthstrip/src/index.js");
  const { SYNTHSTRIP_NOCSF_MODEL } = await load("synthstrip/src/model.js");
  const brainExtraction = await load("brain-extraction/src/node.js");
  const { runBet } = await load("brain-extraction/src/bet.js");
  const { betRuntime } = await load("brain-extraction/src/bet-runtime.js");
  const { createN4 } = await load("n4/src/index.js");
  const { default: createN4Module } = await load("n4/wasm/n4-bias.mjs");
  const { loadDenoise } = await load("ants-denoise/src/node.js");
  // SYNTHSEG_DIR: another synthseg package (e.g. a locally patched copy).
  const synthsegDir = process.env.SYNTHSEG_DIR ? dirUrl(process.env.SYNTHSEG_DIR) : pkg("synthseg/").href;
  const synthseg = await import(new URL("src/node.js", synthsegDir).href);
  const { outputNames } = await import(new URL("src/results.js", synthsegDir).href);
  const { loadSdc } = await load("sdc/src/wasm.js");
  const shorelineGlue = await load("shoreline/wasm/single/shoreline_wasm.js");
  const { runShoreline } = await load("shoreline/src/index.js");
  const { fitVolume } = await load("noddi/src/fit-pool.js");
  const { fitDtifit } = await load("noddi/src/dtifit.js");
  const { loadNoddi } = await load("noddi/src/wasm.js");
  const { runNiimath } = await load("dwi2trx/src/node-runner.js");
  // GREEDY_DIR: another greedy package (e.g. a neurodesk/webapps checkout newer than the vendored tag).
  const { loadGreedySingleThread } = await import(new URL("src/single.js", process.env.GREEDY_DIR ? dirUrl(process.env.GREEDY_DIR) : pkg("greedy/")).href);
  const { readVolume, writeNifti } = await import("../../src/pipeline/volume.js");

  const nocsfModel = await readFile(join(brainExtraction.defaultCacheDir(), SYNTHSTRIP_NOCSF_MODEL.filename));
  const bet = betRuntime(await WebAssembly.compile(await readFile(pkg("brain-extraction/wasm/bet.wasm"))));
  const n4 = await createN4({ createModule: createN4Module, wasmBinary: await readFile(pkg("n4/wasm/n4-bias.wasm")), buildArguments: a01N4Arguments, onLog });
  let denoiser = await loadDenoise({ onLog });
  const sdc = await loadSdc(readFile(pkg("sdc/src/sdc.wasm")));
  shorelineGlue.initSync({ module: await readFile(pkg("shoreline/wasm/single/shoreline_wasm_bg.wasm")) });
  const noddiApi = await loadNoddi(await readFile(pkg("noddi/src/noddi.wasm")));
  const greedy = await loadGreedySingleThread();

  const spawn = () => {
    const thread = new Worker(pkg("noddi/src/node-worker.js"));
    const worker = { postMessage: (m, t) => thread.postMessage(m, t), terminate: () => thread.terminate(), onmessage: null, onerror: null };
    thread.on("message", (data) => worker.onmessage?.({ data }));
    thread.on("error", (error) => worker.onerror?.({ message: error.message }));
    return worker;
  };
  // noddi takes bvecs as three rows (x, y, z), one value per volume.
  const fitInput = ({ volume, bvals, bvecs }) => {
    const rows = [0, 1, 2].map((axis) => bvecs.map((v) => v[axis]));
    return {
      buffer: writeNifti(volume).buffer,
      data: volume.data,
      dims: volume.dims,
      voxels: volume.dims[0] * volume.dims[1] * volume.dims[2],
      bvals: [...bvals],
      bvecs: rows,
      table: noddiApi.describe(bvals, rows),
    };
  };

  return {
    greedy,
    // SYNTHSEG_MAX_VOXELS: crop for SynthSeg as the browser must (e.g. 7456540, its 2 GiB buffer).
    ...(process.env.SYNTHSEG_MAX_VOXELS ? { synthsegMaxVoxels: Number(process.env.SYNTHSEG_MAX_VOXELS) } : {}),
    async synthstrip(volume) {
      const sessionOptions = { executionProviders: ["cpu"], graphOptimizationLevel: "all", intraOpNumThreads: threads, interOpNumThreads: 1, enableCpuMemArena: false };
      const result = await runSynthstrip({
        volume: { dims: volume.dims, affine: volume.affine, data: volume.data },
        loadModel: async () => ({ bytes: nocsfModel, hash: SYNTHSTRIP_NOCSF_MODEL.sha256 }),
        createSession: (bytes) => ort.InferenceSession.create(bytes, sessionOptions),
        Tensor: ort.Tensor,
      });
      return result.mask.data;
    },
    async n4(image, mask) {
      return (await n4.correct({ image, weight: mask })).corrected;
    },
    async denoise(image, { noiseModel }) {
      try {
        return await denoiser.denoise({ image, noiseModel });
      } catch (error) {
        denoiser = await loadDenoise({ onLog });
        throw error;
      }
    },
    async synthseg(image) {
      const dir = await mkdtemp(join(tmpdir(), "nm-synthseg-"));
      try {
        const input = join(dir, "t1.nii");
        await writeFile(input, image);
        // a01 runs mri_synthseg without --fast: flip averaging and topology postprocessing ("default"; the
        // package defaults to "fast"). An MRI input, whatever its sign. SYNTHSEG_MODE overrides, for experiments.
        await synthseg.segment({ input, output: join(dir, "out"), mode: process.env.SYNTHSEG_MODE ?? "default", ct: false, threads, onProgress: () => {} });
        const names = outputNames("t1.nii");
        const out = {};
        for (const tissue of ["gm", "wm", "csf"]) out[tissue] = await readFile(join(dir, "out", names[tissue]));
        return out;
      } finally {
        await rm(dir, { recursive: true, force: true });
      }
    },
    async bet(volume, fractionalIntensity) {
      const result = runBet({ volume: { dims: volume.dims, affine: volume.affine, data: volume.data }, runtime: bet, fractionalIntensity });
      return Float32Array.from(result.mask.data);
    },
    async fieldFromReverse({ image1, image2, dims, voxel, phaseEncodingDirection, totalReadoutTime }) {
      const out = sdc.pyhysco(Float64Array.from(image1), Float64Array.from(image2), dims, voxel, { phaseEncodingDirection, totalReadoutTime });
      onLog(`PyHySCO: ${out.iterations} iterations`);
      return Float32Array.from(out.field);
    },
    // SyN-SDC (sdcflows' fieldmap-less correction) with the T1; the field in Hz on the series' grid.
    // SDC_DIR: another sdc package (e.g. a webapps branch); SDC_REGISTRATION: 'ants' (default) or 'greedy'.
    async fieldFromT1({ dwi, bval, bvec, t1, t1Mask, phaseEncodingDirection, totalReadoutTime }) {
      const sdcDir = process.env.SDC_DIR ? dirUrl(process.env.SDC_DIR) : pkg("sdc/").href;
      const sdcLoad = (path) => import(new URL(path, sdcDir).href);
      const syn = await sdcLoad("src/syn/node.js");
      const { correctSusceptibility } = await sdcLoad("src/syn/pipeline.js");
      const { outputNames: sdcNames } = await sdcLoad("src/syn/outputs.js");
      await syn.downloadPrior();
      const result = await correctSusceptibility({
        dwi, bval, bvec, sidecar: null, fileName: "dwi.nii", t1w: t1, t1wMask: t1Mask,
        prior: await syn.readPrior(syn.defaultPriorDirectory()),
        ...(process.env.SDC_REGISTRATION ? { registration: process.env.SDC_REGISTRATION } : {}),
        phaseEncodingDirection, totalReadoutTime,
        runtime: await syn.nodeRuntime({ workers: Math.min(threads, 8) }),
        // The sdc package reports { stage, done?, total? }: log each stage once, and its count when done.
        onProgress: ({ stage, done, total }) => (!total || done === total) && onLog(`SyN-SDC: ${stage}${total ? ` ${done}/${total}` : ""}`),
      });
      const field = await readVolume(result.files[sdcNames("dwi.nii").field]);
      return field.data;
    },
    async shoreline({ files, args }) {
      return runShoreline({ api: shorelineGlue, files, args, onLog });
    },
    async fitDti({ volume, bvals, bvecs, mask }) {
      const maps = await fitVolume({ input: fitInput({ volume, bvals, bvecs }), mask: Uint8Array.from(mask, (v) => (v > 0 ? 1 : 0)), tensorFit: "niimath-dtifit", noddi: false, dtifit: (selected) => fitDtifit(runNiimath, selected), spawn, workers: threads });
      return { FA: maps.tensor.FA, MD: maps.tensor.MD };
    },
    async fitNoddi({ volume, bvals, bvecs, mask }) {
      const maps = await fitVolume({ input: fitInput({ volume, bvals, bvecs }), mask: Uint8Array.from(mask, (v) => (v > 0 ? 1 : 0)), tensorFit: "ols", noddi: true, method: "amico", spawn, workers: threads });
      return { ICVF: maps.noddi.ICVF, ISOVF: maps.noddi.ISOVF, OD: maps.noddi.OD };
    },
  };
}
