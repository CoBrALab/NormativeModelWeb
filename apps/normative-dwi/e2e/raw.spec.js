// Raw DWI + T1 in the browser on one real BIDS session: drop the files, run the whole pipeline
// and the scoring, and save the z-maps and the console for comparison with the Node run
// (packages/normative-dwi/validation/raw-pipeline). Local data only; skipped unless
// NORMATIVE_RAW_SESSION (a BIDS session folder), NORMATIVE_RAW_AGE, NORMATIVE_RAW_SEX and
// NMZARR_STORE are set. The build must have staged the templates (NM_UKB_TEMPLATES). SynthSeg
// needs WebGPU: without a GPU, Chromium runs it on SwiftShader, which is slow.
import { test, expect } from "@playwright/test";
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { serveStore } from "./serve-store.mjs";

const SESSION = process.env.NORMATIVE_RAW_SESSION;
const STORE = process.env.NMZARR_STORE;
const AGE = process.env.NORMATIVE_RAW_AGE;
const SEX = process.env.NORMATIVE_RAW_SEX;
const HOURS = Number(process.env.NORMATIVE_RAW_HOURS || 3);

test.use({ launchOptions: { args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--use-vulkan=swiftshader", "--enable-features=Vulkan", "--disable-vulkan-surface"] } });

test.describe("raw DWI + T1", () => {
  test.skip(!SESSION || !STORE || !AGE || !SEX, "set NORMATIVE_RAW_SESSION, NORMATIVE_RAW_AGE, NORMATIVE_RAW_SEX and NMZARR_STORE");
  let server;
  test.beforeAll(async () => { server = await serveStore(STORE); });
  test.afterAll(() => server?.close());

  test("a raw session runs to z-maps", async ({ page }, testInfo) => {
    test.setTimeout(HOURS * 3600_000);
    const lines = [];
    const started = Date.now();
    const stamp = () => `${((Date.now() - started) / 1000).toFixed(0).padStart(5)} s`;
    page.on("console", (message) => {
      lines.push(`${stamp()} [${message.type()}] ${message.text()}`);
      writeFileSync(testInfo.outputPath("console.log"), `${lines.join("\n")}\n`);
    });
    page.on("pageerror", (error) => lines.push(`${stamp()} [pageerror] ${error.message}`));
    const files = ["anat", "dwi"].flatMap((dir) => readdirSync(join(SESSION, dir)).filter((name) => /\.(nii\.gz|nii|bval|bvec|json)$/.test(name)).map((name) => join(SESSION, dir, name)));
    await page.goto("/");
    await page.locator("#modeRaw").check();
    await page.locator("#rawInput").setInputFiles(files);
    await expect(page.locator("#rawFileList")).toContainText("T1:");
    await page.locator("#age").fill(AGE);
    await page.locator("#sex").selectOption(SEX);
    await page.locator("#advancedSettings > summary").click();
    await page.locator("#storeUrl").fill(`http://127.0.0.1:${server.address().port}/`);
    await page.locator("#storeUrl").dispatchEvent("change");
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
