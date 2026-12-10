// The pipeline worker: builds the browser tools (tools.js) and runs the raw pipeline
// (@neurodesk/normative-dwi/pipeline) off the page. The page cancels by terminating it.
//   in:  { urls, inputs, templates, settings }  asset URLs; runRawPipeline's inputs and template
//        bytes; settings.synthsegVoxelSizeMm (testing only)
//   out: { step: { id, state, seconds } } and { log } while it runs,
//        then { result: { maps, timings } } (maps as NIfTI bytes) or { error }
import { runRawPipeline, writeNifti } from "@neurodesk/normative-dwi/pipeline";
import { browserTools } from "./tools.js";

self.onmessage = async ({ data: { urls, inputs, templates, settings = {} } }) => {
  const onLog = (line) => self.postMessage({ log: String(line) });
  try {
    const tools = await browserTools({ urls, synthsegVoxelSizeMm: settings.synthsegVoxelSizeMm, onLog });
    const result = await runRawPipeline({
      inputs,
      templates,
      tools,
      onLog,
      onStep: (id, state, seconds) => self.postMessage({ step: { id, state, seconds } }),
    });
    const maps = Object.fromEntries(Object.entries(result.maps).map(([name, volume]) => [name, writeNifti(volume)]));
    self.postMessage({ result: { maps, timings: result.timings, plan: result.plan } }, Object.values(maps).map((bytes) => bytes.buffer));
  } catch (error) {
    self.postMessage({ error: error?.message ?? String(error) });
  }
};
