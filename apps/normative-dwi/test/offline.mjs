import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { expect } from '@playwright/test';
import { syntheticMap, syntheticModel, writeSyntheticStore } from '@neurodesk/normative-dwi/synthetic-store';

// The installed desktop app scores a generated map against a generated store (random
// parameters) given through the app's local-folder store input, and returns a NIfTI z-map.
export async function verifyOffline(page, { download }) {
  const folder = await mkdtemp(join(tmpdir(), 'offline-nmzarr-'));
  try {
    const model = syntheticModel();
    await writeSyntheticStore(join(folder, 'store'), model);
    const map = join(folder, 'sub-01_FA.nii');
    await writeFile(map, syntheticMap(model, 'FA').bytes);
    await page.locator('#imageInput').setInputFiles(map);
    await page.locator('#age').fill('66');
    await page.locator('#sex').selectOption('female');
    await page.locator('#advancedSettings').evaluate(details => { details.open = true; });
    await page.locator('#compute').selectOption('cpu');
    await page.locator('#storeFolder').setInputFiles(join(folder, 'store'));
    await expect(page.locator('#runButton')).toBeEnabled({ timeout: 60000 });
    await page.locator('#runButton').click();
    const button = '#resultList button:has-text("Download") >> nth=0';
    await expect(page.locator(button)).toBeEnabled({ timeout: 120000 });
    const result = await download(button);
    const bytes = result.bytes[0] === 31 && result.bytes[1] === 139 ? gunzipSync(result.bytes) : result.bytes;
    assert.ok([348, 540].includes(bytes.readInt32LE(0)), 'Output must have a NIfTI header');
    assert.ok(bytes.length > 352, 'Output must contain image data');
    return { filename: result.filename, bytes: result.bytes.length };
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
}
