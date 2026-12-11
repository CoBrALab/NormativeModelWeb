// The whole app on a real subject: upload the maps and tissue maps, enter the
// covariates, download the z-maps and compare them with nm_pipeline's own
// apply-ukb z-maps for that session (packages/voxnormweb/validation/
// applyukb_reference.sh). Local data only; skipped unless NMZARR_STORE and
// VOXNORMWEB_E2E_DIR are set.
import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { loadSubjectMap } from "@neurodesk/voxnormweb";
import { serveStore } from "./serve-store.mjs";
import { referenceSessions } from "../../../packages/voxnormweb/test/reference-sessions.js";

if (process.env.NORMATIVE_E2E_DIR && !process.env.VOXNORMWEB_E2E_DIR) {
  throw new Error("NORMATIVE_E2E_DIR was renamed to VOXNORMWEB_E2E_DIR; update your environment.");
}

const STORE = process.env.NMZARR_STORE;
const DIR = process.env.VOXNORMWEB_E2E_DIR;

test.describe("whole subject", () => {
  test.skip(!STORE || !DIR, "set NMZARR_STORE and VOXNORMWEB_E2E_DIR");
  let server;
  test.beforeAll(async () => { server = await serveStore(STORE); });
  test.afterAll(() => server?.close());

  test("every z-map matches nm_pipeline's apply-ukb z-map", async ({ page }, testInfo) => {
    test.setTimeout(600000);
    const [session] = referenceSessions(DIR);
    expect(session, `a finished session in ${DIR}`).toBeTruthy();
    const inputs = await session.writeInputs(testInfo.outputPath("inputs"));
    const files = [...session.scored.map((marker) => inputs[marker]), inputs.probCSF, inputs.probWM];
    await page.goto("/");
    await page.locator("#imageInput").setInputFiles(files);
    await expect(page.locator("#mapList select")).toHaveCount(files.length);
    await page.locator("#age").fill(String(session.age));
    await page.locator("#sex").selectOption(session.sex);
    await page.locator("#advancedSettings > summary").click();
    await page.locator("#storeUrl").fill(`http://127.0.0.1:${server.address().port}/`);
    await page.locator("#storeUrl").dispatchEvent("change");
    await expect(page.locator("#runButton")).toBeEnabled();
    const started = Date.now();
    await page.locator("#runButton").click();
    await expect(page.locator("#statusText")).toContainText("z-map(s) ready", { timeout: 600000 });
    const seconds = (Date.now() - started) / 1000;
    await page.screenshot({ path: testInfo.outputPath("app.png") });
    console.log(`${session.id} ${session.tp}: ${await page.locator("#statusText").textContent()} (wall ${seconds.toFixed(1)} s)`);

    const rows = page.locator("#resultList").getByRole("button", { name: "Download", exact: true });
    await expect(rows).toHaveCount(2 * session.scored.length);
    for (let k = 0; k < 2 * session.scored.length; k += 2) {
      const download = page.waitForEvent("download");
      await rows.nth(k).click();
      const file = await download;
      const marker = file.suggestedFilename().replace("_zscore.nii.gz", "");
      // FA scored only to bound ISOVF has no reference to compare with.
      if (!session.markers.includes(marker)) continue;
      const ours = await loadSubjectMap("ours", readFileSync(await file.path()));
      const { worst, mismatched, scored } = await session.compare(marker, ours);
      console.log(`${marker}: max rel |Δz| ${worst.toExponential(2)}, ${scored} scored, ${mismatched} scored by one side only`);
      expect(mismatched).toBe(0);
      expect(worst).toBeLessThan(1e-5);
    }
  });
});
