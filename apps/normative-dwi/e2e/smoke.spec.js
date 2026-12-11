// Real browser smoke test against the built app (vite preview): boot, shared
// shell, cross-origin isolation, and the controls' initial state.
import { test, expect } from "@playwright/test";

test("app boots with the workspace and a disabled run button", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#viewer")).toBeVisible();
  await expect(page.locator("#runButton")).toBeDisabled();
  await expect(page.locator("#statusText")).toHaveText("Drag and drop files");
});

test("shared app bar owns information actions and theme", async ({ page }) => {
  await page.goto("/");
  const bar = page.locator(".nd-app-bar:visible");
  await expect(bar).toHaveCount(1);
  await expect(page.locator("#controls > #aboutBtn")).toBeHidden();
  await bar.getByRole("button", { name: "About", exact: true }).click();
  await expect(page.locator("#infoDialog")).toBeVisible();
  await expect(page.locator("#infoDialog")).toContainText("Site effects are not removed");
  await page.locator("#infoDialog").getByRole("button", { name: "Close" }).click();
});

test("page is cross-origin isolated (COOP/COEP active)", async ({ page }) => {
  await page.goto("/");
  expect(await page.evaluate(() => self.crossOriginIsolated === true)).toBe(true);
});

test("a map on the wrong grid is named in the status line", async ({ page }) => {
  await page.goto("/");
  await page.locator("#imageInput").setInputFiles({ name: "not-a-nifti_FA.nii", mimeType: "application/octet-stream", buffer: Buffer.from("nope") });
  await expect(page.locator("#statusText")).toContainText("not-a-nifti_FA.nii");
  await expect(page.locator("#runButton")).toBeDisabled();
});

test("each mode shows its own file box, and the example menu loads into the maps input", async ({ page }) => {
  await page.goto("/");
  // Maps mode: the example menu takes over the maps drop box, never the raw one.
  await page.locator("#exampleControl select").focus();
  await expect(page.locator("#dropZone")).toHaveClass(/nd-file-merged/);
  await expect(page.locator("#rawDropZone")).not.toHaveClass(/nd-file-merged/);
  await expect(page.locator("#rawMode")).toHaveJSProperty("inert", true);
  // Raw mode: its drop box is visible, and the maps panel cannot take files.
  await page.locator("#modeRaw").check();
  await expect(page.locator("#rawDropZone")).toBeVisible();
  await expect(page.locator("#mapsMode")).toHaveJSProperty("inert", true);
  await expect(page.locator("#rawMode")).toHaveJSProperty("inert", false);
  const hint = await page.locator("#rawMode > p.nd-hint").evaluate((p) => p.firstChild.textContent.trim());
  expect(hint.length).toBeLessThanOrEqual(90);
});
