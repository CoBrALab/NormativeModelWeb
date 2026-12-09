// The whole app against a generated store with random parameters (no data
// needed, so it runs on every CI job): upload, score, download, and compare
// with the float64 kernel run in Node on the same parameters.
import { test, expect } from "@playwright/test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gunzipSync } from "fflate";
import { serveStore } from "./serve-store.mjs";
import { applyLevels, sexLevel, zmapCpu } from "@neurodesk/normative-dwi";
import { makeNifti, storeVoxelAt, syntheticMap, syntheticModel, syntheticParams, syntheticTissue, writeSyntheticStore } from "@neurodesk/normative-dwi/synthetic-store";
import { decodePng } from "./png.js";
import cetD1 from "../src/colormaps/cet-d1.json" with { type: "json" };

const model = syntheticModel();
const subject = { age: 66.5, sex: "female" };
const markers = ["FA", "MD", "OD"];
let dir;
let server;
let storeUrl;
const maps = {};
const tissue = syntheticTissue(model);
/** The probCSF and probWM files, which every run needs. */
let tissuePaths;

test.beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), "normative-dwi-e2e-"));
  await writeSyntheticStore(join(dir, "store"), model);
  for (const [k, marker] of markers.entries()) {
    const { bytes, y } = syntheticMap(model, marker, 100 + k);
    const path = join(dir, `sub-01_${marker}.nii`);
    await writeFile(path, bytes);
    maps[marker] = { path, y };
  }
  tissuePaths = [];
  for (const name of ["probCSF", "probWM"]) {
    const path = join(dir, `sub-01_${name}.nii`);
    await writeFile(path, tissue[name].bytes);
    tissuePaths.push(path);
  }
  server = await serveStore(join(dir, "store"));
  storeUrl = `http://127.0.0.1:${server.address().port}/`;
});
test.afterAll(async () => {
  server?.close();
  if (dir) await rm(dir, { recursive: true, force: true });
});

/** Float32 voxels of a downloaded .nii.gz, and its header view. */
async function readZmap(download) {
  const bytes = gunzipSync(new Uint8Array(await readFile(await download.path())));
  const header = new DataView(bytes.buffer, bytes.byteOffset);
  return { header, data: new Float32Array(bytes.slice(header.getFloat32(108, true)).buffer) };
}

/** The float64 kernel's z-scores of `y`, at the levels and tissue the app scores at. */
function expectedZ(marker, y) {
  const params = syntheticParams(model, marker);
  const levels = applyLevels(params.beLevelColumns, params.levelTotals, sexLevel(subject.sex));
  return zmapCpu(params, { age: subject.age, levels, tissue: { probCSF: tissue.probCSF.p, probWM: tissue.probWM.p } }, y);
}

/** Expected z on the map's own (x-fastest) grid, 0 where not scored. */
async function expectedVolume(marker) {
  const { z, valid } = await expectedZ(marker, maps[marker].y);
  const [n0, n1, n2] = model.shape;
  const volume = new Float32Array(n0 * n1 * n2);
  for (let v = 0; v < model.nVox; v++) {
    const [i, j, k] = model.ijk.subarray(3 * v, 3 * v + 3);
    if (valid[v]) volume[k + n2 * (j + n1 * i)] = z[v];
  }
  return volume;
}

async function prepare(page) {
  await page.goto("./");
  await page.locator("#imageInput").setInputFiles([...markers.map((m) => maps[m].path), ...tissuePaths]);
  await expect(page.locator("#mapList select")).toHaveCount(markers.length + 2);
  await page.locator("#age").fill(String(subject.age));
  await page.locator("#sex").selectOption(subject.sex);
  await page.locator("#advancedSettings > summary").click();
  await page.locator("#storeUrl").fill(storeUrl);
  await page.locator("#storeUrl").dispatchEvent("change");
  await expect(page.locator("#runButton")).toBeEnabled();
}

async function runToEnd(page) {
  await page.locator("#runButton").click();
  await page.waitForFunction(() => {
    const status = document.getElementById("statusText");
    return status.classList.contains("error") || /ready|Showing/.test(status.textContent);
  }, null, { timeout: 120000 });
}

/** The result list's Download buttons: each z-map's, then its out-of-range mask's. */
const downloadButtons = (page) => page.locator("#resultList").getByRole("button", { name: "Download", exact: true });

test("z-maps and out-of-range masks match the float64 kernel on a generated store", async ({ page }) => {
  await prepare(page);
  await runToEnd(page);
  await expect(page.locator("#statusText")).not.toHaveClass(/error/);
  await expect(page.locator("#siteWarning")).toContainText("Site effects are not removed");
  const log = await page.locator("#technicalLog").textContent();
  expect(log).toMatch(/FA: \d+ voxels scored at Sex=0, Scanner=cheadle, Sequence=UKB/);
  expect(log).toMatch(/probability outside the training range/);

  const rows = downloadButtons(page);
  await expect(rows).toHaveCount(2 * markers.length);
  for (let k = 0; k < 2 * markers.length; k++) {
    const pending = page.waitForEvent("download");
    await rows.nth(k).click();
    const download = await pending;
    const name = download.suggestedFilename();
    if (name.endsWith("_outside_range.nii.gz")) {
      const marker = name.replace("_outside_range.nii.gz", "");
      const bytes = gunzipSync(new Uint8Array(await readFile(await download.path())));
      const header = new DataView(bytes.buffer, bytes.byteOffset);
      expect(header.getInt16(70, true), "uint8").toBe(2);
      const codes = bytes.slice(header.getFloat32(108, true));
      const { outside, valid } = await expectedZ(marker, maps[marker].y);
      const [n0, n1, n2] = model.shape;
      let mismatched = 0;
      for (let v = 0; v < model.nVox; v++) {
        const [i, j, kk] = model.ijk.subarray(3 * v, 3 * v + 3);
        if (codes[kk + n2 * (j + n1 * i)] !== (valid[v] ? outside[v] : 0)) mismatched++;
      }
      expect(mismatched, `${marker} mask`).toBe(0);
      continue;
    }
    const marker = name.replace("_zscore.nii.gz", "");
    const { header, data } = await readZmap(download);
    expect(header.getInt16(68, true)).toBe(5);
    const expected = await expectedVolume(marker);
    let worst = 0, zeroMismatch = 0;
    for (let i = 0; i < expected.length; i++) {
      if ((expected[i] === 0) !== (data[i] === 0)) zeroMismatch++;
      worst = Math.max(worst, Math.abs(data[i] - expected[i]) / Math.max(1, Math.abs(expected[i])));
    }
    console.log(`${marker}: max rel |Δz| ${worst.toExponential(2)}`);
    expect(zeroMismatch).toBe(0);
    expect(worst).toBeLessThan(1e-6);
  }
});

test("without the tissue maps nothing runs, and the status says what is missing", async ({ page }) => {
  await page.goto("./");
  await page.locator("#imageInput").setInputFiles([maps.FA.path, tissuePaths[0]]);
  await expect(page.locator("#statusText")).toContainText("add the WM probability map");
  await page.locator("#age").fill(String(subject.age));
  await page.locator("#sex").selectOption(subject.sex);
  await page.locator("#advancedSettings > summary").click();
  await page.locator("#storeUrl").fill(storeUrl);
  await page.locator("#storeUrl").dispatchEvent("change");
  await expect(page.locator("#runButton")).toBeDisabled();
  await page.locator("#imageInput").setInputFiles(tissuePaths[1]);
  await expect(page.locator("#runButton")).toBeEnabled();
});

test("a local store folder works like a store URL", async ({ page }) => {
  await page.goto("./");
  await page.locator("#imageInput").setInputFiles([maps.FA.path, ...tissuePaths]);
  await page.locator("#age").fill(String(subject.age));
  await page.locator("#sex").selectOption(subject.sex);
  await page.locator("#advancedSettings > summary").click();
  await page.locator("#storeFolder").setInputFiles(join(dir, "store"));
  await expect(page.locator("#storeInfo")).toContainText("store ·");
  await runToEnd(page);
  await expect(page.locator("#statusText")).not.toHaveClass(/error/);
  const pending = page.waitForEvent("download");
  await downloadButtons(page).first().click();
  const { data } = await readZmap(await pending);
  const expected = await expectedVolume("FA");
  expect(data.every((value, i) => value === expected[i])).toBe(true);
});

test("a map on the wrong grid is skipped and named; the others are still scored", async ({ page }, testInfo) => {
  const shifted = syntheticMap(model, "ICVF", 7).bytes;
  new DataView(shifted.buffer).setFloat32(280 + 12, -11, true); // half a voxel along x
  const path = testInfo.outputPath("sub-01_ICVF.nii");
  await writeFile(path, shifted);
  await prepare(page);
  await page.locator("#imageInput").setInputFiles(path);
  await expect(page.locator("#mapList select")).toHaveCount(markers.length + 3);
  await runToEnd(page);
  await expect(page.locator("#statusText")).toContainText("skipped ICVF");
  await expect(page.locator("#mapList")).toContainText("its origin is off the template's voxel centres");
  await expect(downloadButtons(page)).toHaveCount(2 * markers.length);
});

test("ISOVF without the FA map is skipped and named; with it, it is scored", async ({ page }, testInfo) => {
  const path = testInfo.outputPath("sub-01_ISOVF.nii");
  await writeFile(path, syntheticMap(model, "ISOVF", 8).bytes);
  await prepare(page);
  // MD and ISOVF with no FA.
  await page.locator("#mapList select").first().selectOption("");
  await page.locator("#imageInput").setInputFiles(path);
  await runToEnd(page);
  await expect(page.locator("#statusText")).toContainText("skipped ISOVF");
  await expect(page.locator("#technicalLog")).toContainText("ISOVF needs the FA map of the same session");
  await expect(downloadButtons(page)).toHaveCount(2 * 2);
  await page.locator("#mapList select").first().selectOption("FA");
  await page.locator("#runButton").click();
  await expect(page.locator("#statusText")).toContainText("4 z-map(s) ready");
  await expect(downloadButtons(page)).toHaveCount(2 * 4);
});

test("a map with nothing to score is skipped and named; the others are still scored", async ({ page }, testInfo) => {
  const empty = syntheticMap(model, "ICVF", 9).bytes;
  const view = new DataView(empty.buffer, empty.byteOffset);
  const [n0, n1, n2] = model.shape;
  for (let at = empty.length - 4 * n0 * n1 * n2; at < empty.length; at += 4) view.setFloat32(at, 0, true);
  const path = testInfo.outputPath("sub-01_ICVF.nii");
  await writeFile(path, empty);
  await prepare(page);
  await page.locator("#imageInput").setInputFiles(path);
  await runToEnd(page);
  await expect(page.locator("#statusText")).toContainText(`${markers.length} z-map(s) ready`);
  await expect(page.locator("#statusText")).toContainText("skipped ICVF");
  await expect(page.locator("#technicalLog")).toContainText("ICVF: no voxel could be scored");
  await expect(downloadButtons(page)).toHaveCount(2 * markers.length);
});

test("a file name that names both a marker and a tissue map is left for the user to choose", async ({ page }, testInfo) => {
  await page.goto("./");
  const path = testInfo.outputPath("sub-01_space-FA_label-WM_probseg.nii");
  await writeFile(path, tissue.probWM.bytes);
  await page.locator("#imageInput").setInputFiles(path);
  await expect(page.locator("#mapList select")).toHaveCount(1);
  await expect(page.locator("#mapList select")).toHaveValue("");
  await expect(page.locator("#statusText")).toContainText("choose what 1 map(s) are");
});

test("a newer map of a marker replaces the older one", async ({ page }, testInfo) => {
  await prepare(page);
  const again = testInfo.outputPath("sub-02_FA.nii");
  await writeFile(again, syntheticMap(model, "FA", 999).bytes);
  await page.locator("#imageInput").setInputFiles(again);
  await expect(page.locator("#mapList select")).toHaveCount(markers.length + 2);
  await expect(page.locator("#mapList")).toContainText("sub-02_FA.nii");
  await expect(page.locator("#mapList")).not.toContainText("sub-01_FA.nii");
});

for (const layout of ["ras", "minc", "las"]) {
  test(`the readout gives the true z of the voxel under the crosshair (${layout} map)`, async ({ page }, testInfo) => {
    const map = syntheticMap(model, "FA", 31, layout);
    const path = testInfo.outputPath(`sub-03_${layout}_FA.nii`);
    await writeFile(path, map.bytes);
    await page.goto("./");
    await page.locator("#imageInput").setInputFiles([path, ...tissuePaths]);
    await page.locator("#age").fill(String(subject.age));
    await page.locator("#sex").selectOption(subject.sex);
    await page.locator("#advancedSettings > summary").click();
    await page.locator("#storeUrl").fill(storeUrl);
    await page.locator("#storeUrl").dispatchEvent("change");
    await runToEnd(page);
    await expect(page.locator("#statusText")).not.toHaveClass(/error/);
    const { z, valid } = await expectedZ("FA", map.y);

    await page.locator("nd-viewer-toolbar").getByRole("button", { name: "Axial", exact: true }).click();
    const box = await page.locator("#gl1").boundingBox();
    let scored = 0;
    // NiiVue reports only moves of the crosshair, so each probe is a new position.
    for (const [dx, dy] of [[90, -70], [-110, 40], [30, 95], [-60, -100], [140, 10]]) {
      await page.mouse.click(box.x + box.width / 2 + dx, box.y + box.height / 2 + dy);
      await expect(page.locator("#location")).toContainText("FA");
      const text = await page.locator("#location").textContent();
      const centre = text.match(/^(-?[\d.]+), (-?[\d.]+), (-?[\d.]+) mm/).slice(1).map(Number);
      const v = storeVoxelAt(model, centre);
      if (v < 0 || !valid[v]) {
        expect(text, `${layout} at ${centre}`).toContain("FA not scored");
      } else {
        expect(Number(text.match(/z = (-?[\d.]+)/)[1]), `${layout} at ${centre}`).toBeCloseTo(z[v], 3);
        scored++;
      }
    }
    expect(scored, "some probes land on scored voxels").toBeGreaterThan(0);
  });
}

/** A 1 mm structural over the model's box (its 2 mm grid spans the same voxel centres), shifted by `offset` mm. */
function syntheticStructural(offset = 0) {
  const [n0, n1, n2] = model.shape;
  const dims = [2 * n2 - 1, 2 * n1 - 1, 2 * n0 - 1];
  const data = new Float32Array(dims[0] * dims[1] * dims[2]);
  for (let z = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++) {
    data[x + dims[0] * (y + dims[1] * z)] = 100 + 50 * Math.sin(x / 3) * Math.cos(y / 4) + z;
  }
  return makeNifti(dims, [[1, 0, 0, -12 + offset], [0, 1, 0, -14], [0, 0, 1, -12], [0, 0, 0, 1]], data);
}

test("a structural background sits under the z-map, and the readout still gives the true z", async ({ page }, testInfo) => {
  const path = testInfo.outputPath("sub-01_T1w.nii");
  await writeFile(path, syntheticStructural());
  await prepare(page);
  await runToEnd(page);
  await expect(page.locator("#statusText")).toContainText("z-map(s) ready");
  const canvas = page.locator("#gl1");
  const alone = await canvas.screenshot();
  await expect(page.locator("#opacityFromZ")).toBeDisabled();
  await expect(page.locator("#overlayOpacity")).toBeDisabled();

  await page.locator("#backgroundInput").setInputFiles(path);
  await expect(page.locator("#backgroundInfo")).toContainText("sub-01_T1w.nii · 23×27×23 at 1×1×1 mm");
  await expect(page.locator("#statusText")).toContainText("Showing FA z-map over sub-01_T1w.nii");
  await expect(page.locator("#statusText")).not.toHaveClass(/error/);
  expect(Buffer.compare(await canvas.screenshot(), alone), "the background changes the view").not.toBe(0);

  const { z, valid } = await expectedZ("FA", maps.FA.y);
  await page.locator("nd-viewer-toolbar").getByRole("button", { name: "Axial", exact: true }).click();
  const box = await canvas.boundingBox();
  let scored = 0;
  for (const [dx, dy] of [[90, -70], [-110, 40], [30, 95], [-60, -100], [140, 10]]) {
    await page.mouse.click(box.x + box.width / 2 + dx, box.y + box.height / 2 + dy);
    await expect(page.locator("#location")).toContainText("FA");
    const text = await page.locator("#location").textContent();
    const v = storeVoxelAt(model, text.match(/^(-?[\d.]+), (-?[\d.]+), (-?[\d.]+) mm/).slice(1).map(Number));
    if (v < 0 || !valid[v]) continue;
    expect(Number(text.match(/z = (-?[\d.]+)/)[1])).toBeCloseTo(z[v], 3);
    scored++;
  }
  expect(scored, "some probes land on scored voxels").toBeGreaterThan(0);

  // Uniform opacity instead of |z|: the slider takes over, and the view changes with it.
  const fromZ = page.locator("#opacityFromZ");
  const slider = page.locator("#overlayOpacity");
  await expect(fromZ).toBeChecked();
  await expect(fromZ).toBeEnabled();
  await expect(slider).toBeDisabled();
  const byZ = await canvas.screenshot();
  await fromZ.uncheck();
  await expect(slider).toBeEnabled();
  await expect(page.locator("#statusText")).toContainText("over sub-01_T1w.nii · opacity 100%");
  const full = await canvas.screenshot();
  expect(Buffer.compare(full, byZ), "uniform opacity differs from |z| opacity").not.toBe(0);
  await slider.fill("0.3");
  await expect(page.locator("#overlayOpacityValue")).toHaveText("30%");
  await expect(page.locator("#statusText")).toContainText("opacity 30%");
  expect(Buffer.compare(await canvas.screenshot(), full), "the slider changes the view").not.toBe(0);

  // Other markers keep the background and the opacity setting.
  await page.locator("#resultList").getByRole("button", { name: "View", exact: true }).nth(2).click();
  await expect(page.locator("#statusText")).toContainText("z-map over sub-01_T1w.nii · opacity 30%");
  await fromZ.check();
  await expect(slider).toBeDisabled();
  await expect(page.locator("#statusText")).toContainText("opacity grows with |z|");

  await page.locator("#clearBackgroundButton").click();
  await expect(page.locator("#backgroundInfo")).toBeHidden();
  await expect(fromZ).toBeDisabled();
  await expect(slider).toBeDisabled();
  await expect(page.locator("#statusText")).toContainText("z-map · colour saturates");
});

/** Pixels of the canvas above the colorbar (its bottom eighth), as { width, height, rgba }. */
async function canvasPixels(canvas) {
  const image = decodePng(await canvas.screenshot());
  return { ...image, height: Math.floor(image.height * 7 / 8) };
}
const near = (rgba, i, [r, g, b], tolerance = 3) => Math.abs(rgba[i] - r) <= tolerance && Math.abs(rgba[i + 1] - g) <= tolerance && Math.abs(rgba[i + 2] - b) <= tolerance;

test("over a background, unscored voxels show it and saturated voxels take CET-D1's end colours, in either opacity mode", async ({ page }, testInfo) => {
  const path = testInfo.outputPath("sub-01_T1w.nii");
  await writeFile(path, syntheticStructural());
  await prepare(page);
  await runToEnd(page);
  await page.locator("#backgroundInput").setInputFiles(path);
  await expect(page.locator("#statusText")).toContainText("over sub-01_T1w.nii");
  await page.locator("nd-viewer-toolbar").getByRole("button", { name: "Axial", exact: true }).click();
  const canvas = page.locator("#gl1");
  const settle = () => page.waitForTimeout(300);

  // Unscored voxels show the bare background in both modes. The reference is
  // the background through a fully transparent z-map (uniform at 0%), on the
  // same layout (colorbar included).
  const opacity = page.locator("#overlayOpacity");
  await page.locator("#opacityFromZ").uncheck();
  await opacity.fill("0");
  await expect(page.locator("#statusText")).toContainText("opacity 0%");
  await settle();
  const bare = await canvasPixels(canvas);
  await opacity.fill("1");
  await expect(page.locator("#statusText")).toContainText("opacity 100%");
  await settle();
  const uniform = await canvasPixels(canvas);
  await page.locator("#opacityFromZ").check();
  await expect(page.locator("#statusText")).toContainText("opacity grows with |z|");
  await settle();
  const byZ = await canvasPixels(canvas);
  let shown = 0, untouched = 0, untouchedByZ = 0;
  for (let i = 0; i < bare.width * bare.height * 4; i += 4) {
    if (near(bare.rgba, i, [0, 0, 0], 0)) continue; // outside the image
    shown++;
    // At 100% every scored voxel is opaque, so the pixels it leaves as they were are the unscored ones.
    if (!near(uniform.rgba, i, bare.rgba.slice(i, i + 3), 2)) continue;
    untouched++;
    if (near(byZ.rgba, i, bare.rgba.slice(i, i + 3), 2)) untouchedByZ++;
  }
  // About 35% of the slice is unscored here; drawing it (near-white, the old bug) leaves about 1%.
  expect(untouched / shown, "unscored voxels leave the background as it is at 100% uniform opacity").toBeGreaterThan(0.2);
  expect(untouchedByZ / untouched, "and with opacity from |z|").toBeGreaterThan(0.99);

  // Saturated voxels: CET-D1's end colours, in either mode.
  await page.locator("#zLimit").fill("0.5");
  await page.locator("#zLimit").dispatchEvent("change");
  await expect(page.locator("#statusText")).toContainText("|z| = 0.5");
  const ends = [[cetD1.R[0], cetD1.G[0], cetD1.B[0]], [cetD1.R.at(-1), cetD1.G.at(-1), cetD1.B.at(-1)]];
  for (const fromZ of [false, true]) {
    await page.locator("#opacityFromZ").setChecked(fromZ);
    await settle();
    const image = await canvasPixels(canvas);
    let atEnds = 0;
    for (let i = 0; i < image.width * image.height * 4; i += 4) if (ends.some((colour) => near(image.rgba, i, colour))) atEnds++;
    expect(atEnds, `pixels at CET-D1's end colours (from |z| ${fromZ})`).toBeGreaterThan(1000);
  }
});

test("the ±|z| box sets where the colour saturates, for display only", async ({ page }) => {
  await prepare(page);
  await runToEnd(page);
  const box = page.locator("#zLimit");
  const canvas = page.locator("#gl1");
  await expect(box).toHaveValue("3");
  const atThree = await canvas.screenshot();

  await box.fill("1");
  await box.dispatchEvent("change");
  await expect(page.locator("#statusText")).toContainText("Showing FA z-map · colour saturates at |z| = 1");
  expect(Buffer.compare(await canvas.screenshot(), atThree), "a lower limit changes the view").not.toBe(0);

  await box.fill("0");
  await box.dispatchEvent("change");
  await expect(page.locator("#statusText")).toHaveClass(/error/);
  await expect(page.locator("#statusText")).toContainText("must be a |z| from 0.5 to 20; kept 1");
  await expect(box).toHaveValue("1");

  // Other markers use the same limit; the download keeps the true values.
  await page.locator("#resultList").getByRole("button", { name: "View", exact: true }).nth(2).click();
  await expect(page.locator("#statusText")).toContainText("colour saturates at |z| = 1");
  const pending = page.waitForEvent("download");
  await downloadButtons(page).first().click();
  const download = await pending;
  const { data } = await readZmap(download);
  const expected = await expectedVolume(download.suggestedFilename().replace("_zscore.nii.gz", ""));
  expect(data.every((value, i) => value === expected[i])).toBe(true);
  expect(expected.some((value) => Math.abs(value) > 1), "the map has |z| beyond the display limit").toBe(true);
});

test("a background outside the maps' field of view is refused", async ({ page }, testInfo) => {
  const path = testInfo.outputPath("elsewhere_T1w.nii");
  await writeFile(path, syntheticStructural(200));
  await page.goto("./");
  await page.locator("#imageInput").setInputFiles(maps.FA.path);
  await page.locator("#backgroundInput").setInputFiles(path);
  await expect(page.locator("#statusText")).toHaveClass(/error/);
  await expect(page.locator("#statusText")).toContainText("elsewhere_T1w.nii: its field of view covers only 0% of the z-map grid");
  await expect(page.locator("#backgroundInfo")).toBeHidden();
});

test("a background is shown on its own before any run", async ({ page }, testInfo) => {
  const path = testInfo.outputPath("sub-01_FLAIR.nii");
  await writeFile(path, syntheticStructural());
  await page.goto("./");
  await page.locator("#backgroundInput").setInputFiles(path);
  await expect(page.locator("#statusText")).toContainText("Background sub-01_FLAIR.nii loaded");
  await expect(page.locator("#emptyState")).toBeHidden();
  await page.locator("#clearBackgroundButton").click();
  await expect(page.locator("#emptyState")).toBeVisible();
});

test.describe("persistent cache", () => {
  // Playwright cannot route requests a service worker makes; the preview server
  // sends the isolation headers itself, so the isolation worker is not needed.
  test.use({ serviceWorkers: "block" });

  test("a store at a pinned Hugging Face URL is read from the browser cache on the next visit", async ({ page }) => {
    const base = `https://huggingface.co/datasets/test/webapps/resolve/${"c".repeat(40)}/store/`;
    let requests = 0;
    await page.route(`${base}**`, async (route) => {
      requests++;
      const request = route.request();
      const cors = { "Access-Control-Allow-Origin": "*", "Access-Control-Expose-Headers": "Content-Range, Content-Length", "Cross-Origin-Resource-Policy": "cross-origin" };
      let bytes;
      try {
        bytes = await readFile(join(dir, "store", decodeURIComponent(new URL(request.url()).pathname.slice(new URL(base).pathname.length))));
      } catch {
        return route.fulfill({ status: 404, headers: cors });
      }
      const range = /^bytes=(\d*)-(\d*)$/.exec(request.headers().range ?? "");
      if (!range) return route.fulfill({ status: 200, headers: cors, body: bytes });
      const start = range[1] === "" ? Math.max(0, bytes.length - Number(range[2])) : Number(range[1]);
      const end = range[1] === "" || range[2] === "" ? bytes.length - 1 : Math.min(Number(range[2]), bytes.length - 1);
      return route.fulfill({ status: 206, headers: { ...cors, "Content-Range": `bytes ${start}-${end}/${bytes.length}` }, body: bytes.subarray(start, end + 1) });
    });
    const run = async () => {
      await page.goto("./");
      await page.locator("#imageInput").setInputFiles([maps.FA.path, ...tissuePaths]);
      await page.locator("#age").fill(String(subject.age));
      await page.locator("#sex").selectOption(subject.sex);
      await page.locator("#advancedSettings > summary").click();
      await page.locator("#storeUrl").fill(base);
      await page.locator("#storeUrl").dispatchEvent("change");
      await runToEnd(page);
      await expect(page.locator("#statusText")).not.toHaveClass(/error/);
    };
    await run();
    const first = requests;
    expect(first).toBeGreaterThan(10);
    requests = 0;
    await run();
    expect(requests, "the second visit reads every chunk from Cache Storage").toBe(0);
    // Clearing the cache sends the next visit back to the network.
    await page.locator("#clearCacheButton").click();
    await expect(page.locator("#statusText")).toHaveText("Cached models cleared");
    await run();
    expect(requests).toBe(first);
  });
});

test("the automation operation scores maps from a given store", async ({ page }) => {
  await page.goto("./");
  await page.locator("#neurodesk-input-transfer").setInputFiles([...markers.map((m) => maps[m].path), ...tissuePaths]);
  const report = await page.evaluate(async (storeUrl) => {
    const automation = globalThis.neurodeskAutomation;
    await automation.dispatch("adopt", { role: "maps" });
    await automation.dispatch("start", { parameters: { age: 66.5, sex: "female", storeUrl } });
    for (let i = 0; i < 600; i++) {
      const snapshot = await automation.dispatch("snapshot");
      if (snapshot.state !== "running") return snapshot;
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    return automation.dispatch("snapshot");
  }, storeUrl);
  expect(report.state).toBe("succeeded");
  expect(JSON.stringify(report.report.artifacts)).toContain("zmap");
  expect(JSON.stringify(report.report.artifacts)).toContain("outside");
});
