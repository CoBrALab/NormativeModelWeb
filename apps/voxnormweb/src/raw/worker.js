// The pipeline worker: builds the browser tools (browser-tools.js) and runs the raw pipeline
// (@neurodesk/voxnormweb/pipeline) off the page. The page cancels by terminating it.
//   in:  { urls, inputs, templates, settings }  asset URLs; runRawPipeline's inputs and template
//        bytes; settings.threads, the thread budget; settings.synthsegVoxelSizeMm and
//        settings.keepIntermediate (testing only)
//   out: { step: { id, state, seconds } } and { log } while it runs,
//        then { result: { maps, timings, intermediate? } } (volumes as NIfTI bytes, transforms as
//        text) or { error }
import { runRawPipeline, writeNifti } from "@neurodesk/voxnormweb/pipeline";
import { browserTools } from "./browser-tools.js";

self.onmessage = async ({ data: { urls, inputs, templates, settings = {} } }) => {
  const onLog = (line) => self.postMessage({ log: String(line) });
  try {
    const tools = await browserTools({ urls, threads: settings.threads, synthsegVoxelSizeMm: settings.synthsegVoxelSizeMm, onLog });
    const result = await runRawPipeline({
      inputs,
      templates,
      tools,
      onLog,
      onStep: (id, state, seconds) => self.postMessage({ step: { id, state, seconds } }),
    });
    const nifti = (volumes) => Object.fromEntries(Object.entries(volumes).map(([name, value]) => [name, typeof value === "string" || value instanceof Uint8Array ? value : writeNifti(value)]));
    const maps = nifti(result.maps);
    const intermediate = settings.keepIntermediate ? nifti(result.intermediate) : undefined;
    const buffers = [...Object.values(maps), ...Object.values(intermediate ?? {})].filter((v) => v instanceof Uint8Array).map((bytes) => bytes.buffer);
    self.postMessage({ result: { maps, timings: result.timings, plan: result.plan, intermediate } }, [...new Set(buffers)]);
  } catch (error) {
    self.postMessage({ error: error?.message ?? String(error) });
  }
};
