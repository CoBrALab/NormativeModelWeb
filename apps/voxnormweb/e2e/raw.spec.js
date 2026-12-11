// Raw DWI + T1 in the browser on one real BIDS session: drop the files, run the whole pipeline
// and the scoring, and save the z-maps and the console for comparison with the Node run
// (packages/voxnormweb/validation/raw-pipeline). Local data only; skipped unless
// VOXNORMWEB_RAW_SESSION (a BIDS session folder), VOXNORMWEB_RAW_AGE, VOXNORMWEB_RAW_SEX and
// NMZARR_STORE are set. SynthSeg needs WebGPU: without a GPU, Chromium runs it on SwiftShader,
// which is slow and allows 1 GiB buffers, too small for SynthSeg at 1 mm; there
// VOXNORMWEB_RAW_SYNTHSEG_VOXEL=1.5 runs SynthSeg at 1.5 mm, which tests every step but does not
// give nm_pipeline's tissue maps. On a machine
// without internet (a cluster node), VOXNORMWEB_MODEL_CACHE names a folder holding the pinned
// Hugging Face files at their URL paths; the test serves them from there. VOXNORMWEB_RAW_THREADS
// fills Advanced settings → Threads (empty: all the threads the browser reports).
import { test, expect } from "@playwright/test";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { serveStore } from "./serve-store.mjs";

for (const [oldName, newName] of [
  ["NORMATIVE_RAW_SESSION", "VOXNORMWEB_RAW_SESSION"],
  ["NORMATIVE_RAW_AGE", "VOXNORMWEB_RAW_AGE"],
  ["NORMATIVE_RAW_SEX", "VOXNORMWEB_RAW_SEX"],
  ["NORMATIVE_RAW_HOURS", "VOXNORMWEB_RAW_HOURS"],
  ["NORMATIVE_MODEL_CACHE", "VOXNORMWEB_MODEL_CACHE"],
  ["NORMATIVE_RAW_SYNTHSEG_VOXEL", "VOXNORMWEB_RAW_SYNTHSEG_VOXEL"],
  ["NORMATIVE_RAW_KEEP", "VOXNORMWEB_RAW_KEEP"],
]) {
  if (process.env[oldName] && !process.env[newName]) {
    throw new Error(`${oldName} was renamed to ${newName}; update your environment.`);
  }
}

const SESSION = process.env.VOXNORMWEB_RAW_SESSION;
const STORE = process.env.NMZARR_STORE;
const AGE = process.env.VOXNORMWEB_RAW_AGE;
const SEX = process.env.VOXNORMWEB_RAW_SEX;
const HOURS = Number(process.env.VOXNORMWEB_RAW_HOURS || 3);
const MODEL_CACHE = process.env.VOXNORMWEB_MODEL_CACHE;
const SYNTHSEG_VOXEL = process.env.VOXNORMWEB_RAW_SYNTHSEG_VOXEL;
const THREADS = process.env.VOXNORMWEB_RAW_THREADS;
// VOXNORMWEB_RAW_KEEP=1: also save raw_intermediate.zip, the UKB-space maps and every intermediate.
const KEEP = process.env.VOXNORMWEB_RAW_KEEP === "1";

// The app's isolation service worker would fetch around Playwright's routes; vite preview sends the headers itself.
test.use({ serviceWorkers: "block", launchOptions: { args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--use-vulkan=swiftshader", "--enable-features=Vulkan", "--disable-vulkan-surface"] } });

test.describe("raw DWI + T1", () => {
  test.skip(!SESSION || !STORE || !AGE || !SEX, "set VOXNORMWEB_RAW_SESSION, VOXNORMWEB_RAW_AGE, VOXNORMWEB_RAW_SEX and NMZARR_STORE");
  let server;
  test.beforeAll(async () => { server = await serveStore(STORE); });
  test.afterAll(() => server?.close());

  test("a raw session runs to z-maps", async ({ page, context }, testInfo) => {
    test.setTimeout(HOURS * 3600_000);
    if (MODEL_CACHE) {
      await context.route("https://huggingface.co/**", (route) => {
        const path = join(MODEL_CACHE, new URL(route.request().url()).pathname);
        if (!existsSync(path)) return route.fulfill({ status: 404, body: `not in VOXNORMWEB_MODEL_CACHE: ${path}` });
        return route.fulfill({ status: 200, body: readFileSync(path), headers: { "Content-Type": "application/octet-stream", "Access-Control-Allow-Origin": "*", "Cross-Origin-Resource-Policy": "cross-origin" } });
      });
    }
    const lines = [];
    const started = Date.now();
    const stamp = () => `${((Date.now() - started) / 1000).toFixed(0).padStart(5)} s`;
    page.on("console", (message) => {
      lines.push(`${stamp()} [${message.type()}] ${message.text()}`);
      writeFileSync(testInfo.outputPath("console.log"), `${lines.join("\n")}\n`);
    });
    page.on("pageerror", (error) => lines.push(`${stamp()} [pageerror] ${error.message}`));
    const files = ["anat", "dwi"].flatMap((dir) => readdirSync(join(SESSION, dir)).filter((name) => /\.(nii\.gz|nii|bval|bvec|json)$/.test(name)).map((name) => join(SESSION, dir, name)));
    const query = new URLSearchParams({ ...(SYNTHSEG_VOXEL ? { synthsegVoxelSize: SYNTHSEG_VOXEL } : {}), ...(KEEP ? { keepIntermediate: "" } : {}) });
    const saving = [];
    page.on("download", (download) => {
      if (download.suggestedFilename() === "raw_intermediate.zip") saving.push(download.saveAs(testInfo.outputPath("raw_intermediate.zip")));
    });
    await page.goto(query.size ? `/?${query}` : "/");
    await page.locator("#modeRaw").check();
    await page.locator("#rawInput").setInputFiles(files);
    await expect(page.locator("#rawFileList")).toContainText("T1:");
    await page.locator("#age").fill(AGE);
    await page.locator("#sex").selectOption(SEX);
    await page.locator("#advancedSettings > summary").click();
    await page.locator("#storeUrl").fill(`http://127.0.0.1:${server.address().port}/`);
    await page.locator("#storeUrl").dispatchEvent("change");
    if (THREADS) await page.locator("#threads").fill(THREADS);
    await expect(page.locator("#runButton")).toBeEnabled();
    await page.locator("#runButton").click();
    // Log each status change with its time, so a slow or failed step shows where it stopped.
    let last = "";
    for (;;) {
      const text = (await page.locator("#statusText").textContent()) ?? "";
      if (text !== last) {
        lines.push(`${stamp()} [status] ${text}`);
        writeFileSync(testInfo.outputPath("console.log"), `${lines.join("\n")}\n`);
        last = text;
      }
      if (/z-map\(s\) ready/.test(text)) break;
      if (await page.locator("#statusText.error").count()) throw new Error(`The run failed: ${text}`);
      await page.waitForTimeout(5000);
    }
    await page.screenshot({ path: testInfo.outputPath("app.png") });
    await Promise.all(saving);
    if (KEEP) expect(saving.length, "the intermediate zip was downloaded").toBe(1);
    const technical = await page.locator("#technicalLog").textContent();
    writeFileSync(testInfo.outputPath("technical.log"), technical ?? "");
    const rows = page.locator("#resultList").getByRole("button", { name: "Download", exact: true });
    const count = await rows.count();
    expect(count).toBeGreaterThan(0);
    for (let k = 0; k < count; k++) {
      const download = page.waitForEvent("download");
      await rows.nth(k).click();
      const file = await download;
      await file.saveAs(testInfo.outputPath(file.suggestedFilename()));
    }
  });
});
