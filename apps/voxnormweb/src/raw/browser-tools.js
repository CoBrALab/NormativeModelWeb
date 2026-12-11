// The raw pipeline's tools in the browser: the same set as the Node validation tools
// (packages/voxnormweb/validation/raw-pipeline/node-tools.mjs), built from each neurodesk
// package's browser entry. They run inside the pipeline worker (worker.js); the tools that need
// more threads start their own workers, as many as threads.js gives them from the user's budget.
// `urls` holds the asset and worker URLs the page resolves (see pipeline.ts), because some are
// staged in public/ and others are bundled.
import * as ort from "onnxruntime-web/webgpu";
import ortWasm from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
import ortModule from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";
import { fetchModel } from "@neurodesk/webapp-components/worker";
import { runSynthstrip } from "@neurodesk/synthstrip";
import { createBrowserSession as createStripSession } from "@neurodesk/synthstrip/browser";
import { SYNTHSTRIP_NOCSF_MODEL } from "@neurodesk/synthstrip/model";
import { runBet } from "@neurodesk/brain-extraction/bet";
import { betRuntime } from "@neurodesk/brain-extraction/bet-runtime";
import { createN4 } from "@neurodesk/n4";
import { loadSynthseg, runSynthseg } from "@neurodesk/synthseg";
import { createBrowserSession as createSegSession } from "@neurodesk/synthseg/browser";
import synthsegManifest from "@neurodesk/synthseg/manifest";
import synthsegWasm from "@neurodesk/synthseg/wasm?url";
import { loadSdc } from "@neurodesk/sdc";
import sdcWasm from "@neurodesk/sdc/wasm?url";
import { PRIOR_FILES, correctSusceptibility } from "@neurodesk/sdc/syn";
import { browserRuntime as synRuntime } from "@neurodesk/sdc/syn/browser";
import { brainMask } from "@neurodesk/runtime-support/mindgrab";
import { loadShoreline, runShoreline } from "@neurodesk/shoreline";
import { loadNoddi } from "@neurodesk/noddi";
import noddiWasm from "@neurodesk/noddi/wasm?url";
import { fitVolume } from "@neurodesk/noddi/fit-pool";
import * as greedySingle from "@neurodesk/greedy/wasm-single";
import { loadGreedy } from "@neurodesk/greedy";
import { a01N4Arguments, SYNTHSEG_OPTIONS } from "@neurodesk/voxnormweb/pipeline/settings";
import { SYNTHSEG_BYTES_PER_VOXEL, SYNTHSEG_MAX_VOXELS } from "@neurodesk/voxnormweb/pipeline/t1";
import { readVolume, writeNifti } from "@neurodesk/voxnormweb/pipeline";
import sdcPrior from "./sdc-prior.json";
import { describePlan, threadPlan } from "./threads.js";
import { denoiseInSlabs } from "./denoise-slabs.js";

const fetchBytes = async (url, what) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${what} did not load (HTTP ${response.status}).`);
  return new Uint8Array(await response.arrayBuffer());
};

/** Runs dtifit-worker.js on one selection of volumes and resolves with its tensor maps. */
function runDtifitWorker(url, message) {
  const worker = new Worker(url, { type: "module" });
  return new Promise((resolve, reject) => {
    worker.onerror = (event) => { worker.terminate(); reject(new Error(event.message || "A worker failed.")); };
    worker.onmessage = ({ data }) => {
      worker.terminate();
      if (data.type === "error") reject(new Error(data.message));
      else resolve(data.tensor);
    };
    worker.postMessage(message);
  });
}

/**
 * The most voxels SynthSeg can take on this device: its largest GPU buffer must fit both SynthSeg's
 * 2 GiB limit and the adapter's (software adapters such as SwiftShader allow 1 GiB). Throws when
 * the browser has no WebGPU, so a run stops before its first step rather than at SynthSeg.
 */
async function synthsegMaxVoxels() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("Raw data needs WebGPU for SynthSeg, which this browser or device does not offer.");
  const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
  return Math.min(SYNTHSEG_MAX_VOXELS, Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / SYNTHSEG_BYTES_PER_VOXEL));
}

/**
 * @param urls { n4Module, shorelineThreads, shorelineSingle, greedyThreads, bet, mindgrab, fitWorker,
 *   dtifitWorker, registrationWorker, denoiseWorker, n4Worker, fieldFit } absolute URLs
 * @param threads the thread budget (Advanced settings), spent as threads.js plans
 */
export async function browserTools({ urls, threads = 1, synthsegVoxelSizeMm = 1, onLog = () => {} }) {
  const maxVoxels = await synthsegMaxVoxels();
  if (synthsegVoxelSizeMm !== 1) onLog(`SynthSeg at ${synthsegVoxelSizeMm} mm (testing setting): the tissue maps will not match nm_pipeline's`);
  const isolated = self.crossOriginIsolated === true && typeof SharedArrayBuffer !== "undefined";
  const plan = threadPlan({ threads, isolated });
  onLog(describePlan(plan));
  // The threaded build's thread pool lives as long as this worker; one thread runs the
  // single-threaded build, which gives the same bytes (greedy's reductions do not depend on threads).
  const greedy = plan.greedy > 1
    ? await loadGreedy(urls.greedyThreads, plan.greedy)
    : await greedySingle.default().then(() => greedySingle);
  const { default: createN4Module } = await import(/* @vite-ignore */ urls.n4Module);
  const n4 = await createN4({ createModule: createN4Module, buildArguments: a01N4Arguments, onLog });
  const denoiseOnce = (image, noiseModel) => new Promise((resolve, reject) => {
    const worker = new Worker(urls.denoiseWorker, { type: "module" });
    worker.onerror = (event) => { worker.terminate(); reject(new Error(event.message || "The denoise worker failed.")); };
    worker.onmessage = ({ data }) => {
      worker.terminate();
      if (data.error !== undefined) reject(new Error(`DenoiseImage: ${data.error}`));
      else resolve(data.output);
    };
    worker.postMessage({ id: 1, image, noiseModel, shrinkFactor: 1, patchRadius: 1, searchRadius: 2 });
  });
  const sdc = await loadSdc(fetch(sdcWasm));
  const noddiApi = await loadNoddi(fetch(noddiWasm));
  let bet = null;
  let shoreline = null;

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
  const spawnFit = () => new Worker(urls.fitWorker, { type: "module" });
  const binaryMask = (mask) => Uint8Array.from(mask, (v) => (v > 0 ? 1 : 0));

  return {
    greedy,
    synthsegMaxVoxels: maxVoxels,
    synthsegVoxelSizeMm,
    async synthstrip(volume) {
      ort.env.wasm.wasmPaths = { wasm: ortWasm, mjs: ortModule };
      ort.env.wasm.numThreads = plan.synthstrip;
      const asset = SYNTHSTRIP_NOCSF_MODEL;
      const result = await runSynthstrip({
        volume: { dims: volume.dims, affine: volume.affine, data: volume.data },
        loadModel: async () => ({ bytes: await fetchModel({ url: asset.url, integrity: { bytes: asset.bytes, sha256: asset.sha256 } }), hash: asset.sha256 }),
        // Layer by layer in slabs: one whole-graph session outgrows the 4 GB WebAssembly heap.
        createSession: (bytes, dims) => createStripSession(bytes, dims, ort, { asset }),
        Tensor: ort.Tensor,
      });
      return result.mask.data;
    },
    async n4(image, mask) {
      return (await n4.correct({ image, weight: mask })).corrected;
    },
    // In z-slabs, up to plan.denoise at once: the one-thread result, faster (denoise-slabs.js).
    async denoise(image, { noiseModel }) {
      return denoiseInSlabs(image, { noiseModel }, { parts: plan.denoise, denoise: (bytes) => denoiseOnce(bytes, noiseModel) });
    },
    async synthseg(image) {
      const model = synthsegManifest.assets.find((entry) => /\.onnx$/.test(entry.filename));
      const wasm = await loadSynthseg(fetch(synthsegWasm));
      const { tissues } = await runSynthseg({
        buffer: image.buffer.slice(image.byteOffset, image.byteOffset + image.byteLength),
        options: { ...SYNTHSEG_OPTIONS, voxelSizeMm: synthsegVoxelSizeMm },
        wasm,
        loadModel: async () => ({
          bytes: await fetchModel({ url: `${synthsegManifest.base_url}${model.filename}`, integrity: { bytes: model.bytes, sha256: model.sha256 } }),
          hash: model.sha256,
        }),
        createSession: createSegSession,
      });
      return { gm: new Uint8Array(tissues.gm), wm: new Uint8Array(tissues.wm), csf: new Uint8Array(tissues.csf) };
    },
    async bet(volume, fractionalIntensity) {
      bet ??= betRuntime(await WebAssembly.compile(await fetchBytes(urls.bet, "The BET runtime")));
      const result = runBet({ volume: { dims: volume.dims, affine: volume.affine, data: volume.data }, runtime: bet, fractionalIntensity });
      return Float32Array.from(result.mask.data);
    },
    async fieldFromReverse({ image1, image2, dims, voxel, phaseEncodingDirection, totalReadoutTime }) {
      const out = sdc.pyhysco(Float64Array.from(image1), Float64Array.from(image2), dims, voxel, { phaseEncodingDirection, totalReadoutTime });
      onLog(`PyHySCO: ${out.iterations} iterations`);
      return Float32Array.from(out.field);
    },
    // SyN-SDC with the T1; the field in Hz on the series' grid. The EPI mask is MindGrab's, as in Node.
    async fieldFromT1({ dwi, bval, bvec, t1, t1Mask, phaseEncodingDirection, totalReadoutTime }) {
      const prior = {};
      for (const name of Object.values(PRIOR_FILES)) {
        const asset = sdcPrior.assets.find((entry) => entry.filename === name);
        prior[name] = new Uint8Array(await fetchModel({ url: sdcPrior.base_url + name, integrity: { bytes: asset.bytes, sha256: asset.sha256 } }));
      }
      const mindgrab = async (bytes, { signal }) => (await brainMask(bytes, { assetPath: urls.mindgrab, backend: "cpu", signal })).mask;
      const runtime = await synRuntime({
        registrationWorker: urls.registrationWorker,
        denoiseWorker: urls.denoiseWorker,
        n4Worker: urls.n4Worker,
        n4Kernel: { module: urls.n4Module },
        fieldFit: urls.fieldFit,
        mindgrab,
        workers: plan.syn,
      });
      const result = await correctSusceptibility({
        dwi, bval, bvec, sidecar: null, fileName: "dwi.nii", t1w: t1, t1wMask: t1Mask, prior,
        phaseEncodingDirection, totalReadoutTime, runtime,
        onProgress: (event) => event?.stage && onLog(`SyN-SDC: ${event.stage}`),
      });
      return (await readVolume(result.files[result.names.field])).data;
    },
    async shoreline({ files, args }) {
      shoreline ??= await loadShoreline({ threadsUrl: urls.shorelineThreads, singleUrl: urls.shorelineSingle, threads: plan.shoreline });
      return runShoreline({ api: shoreline.api, files, args, onLog });
    },
    // One niimath dtifit worker: without NODDI, fitVolume returns before its chunk workers.
    async fitDti({ volume, bvals, bvecs, mask }) {
      const maps = await fitVolume({
        input: fitInput({ volume, bvals, bvecs }), mask: binaryMask(mask), tensorFit: "niimath-dtifit", noddi: false,
        dtifit: (selected) => runDtifitWorker(urls.dtifitWorker, selected),
      });
      return { FA: maps.tensor.FA, MD: maps.tensor.MD };
    },
    async fitNoddi({ volume, bvals, bvecs, mask }) {
      const maps = await fitVolume({
        input: fitInput({ volume, bvals, bvecs }), mask: binaryMask(mask), tensorFit: "ols", noddi: true, method: "amico", spawn: spawnFit, workers: plan.noddi,
      });
      return { ICVF: maps.noddi.ICVF, ISOVF: maps.noddi.ISOVF, OD: maps.noddi.OD };
    },
  };
}
