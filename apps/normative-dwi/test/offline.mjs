import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { expect } from '@playwright/test';
import { scoreFiles } from '@neurodesk/normative-dwi/node';
import { syntheticMap, syntheticModel, syntheticTissue, writeSyntheticStore } from '@neurodesk/normative-dwi/synthetic-store';

// The installed desktop app scores a generated map (with generated tissue maps) against a generated store (random
// parameters) given through the app's local-folder store input, and downloads the z-map the
// Node build of the same scoring writes (compared ungzipped: the gzip header holds a timestamp).
export async function verifyOffline(page, { download }) {
  const folder = await mkdtemp(join(tmpdir(), 'offline-nmzarr-'));
  try {
    const model = syntheticModel();
    await writeSyntheticStore(join(folder, 'store'), model);
    const map = join(folder, 'sub-01_FA.nii');
    await writeFile(map, syntheticMap(model, 'FA').bytes);
    const tissue = syntheticTissue(model);
    const prob = {};
    for (const name of ['probCSF', 'probWM']) {
      prob[name] = join(folder, `sub-01_${name}.nii`);
      await writeFile(prob[name], tissue[name].bytes);
    }
    await page.locator('#imageInput').setInputFiles([map, prob.probCSF, prob.probWM]);
    await page.locator('#age').fill('66');
    await page.locator('#sex').selectOption('female');
    await page.locator('#advancedSettings').evaluate(details => { details.open = true; });
    await page.locator('#storeFolder').setInputFiles(join(folder, 'store'));
    await expect(page.locator('#runButton')).toBeEnabled({ timeout: 60000 });
    await page.locator('#runButton').click();
    const button = '#resultList button:has-text("Download") >> nth=0';
    await expect(page.locator(button)).toBeEnabled({ timeout: 120000 });
    const result = await download(button);
    assert.match(result.filename, /(^|[\\/])FA_zscore\.nii\.gz$/);
    const bytes = gunzipSync(result.bytes);
    assert.equal(bytes.readInt32LE(0), 348, 'Output must have a NIfTI-1 header');
    assert.ok(bytes.length > bytes.readFloatLE(108), 'Output must contain image data');
    const { files } = await scoreFiles({ store: join(folder, 'store'), maps: [map], tissue: prob, covariates: { age: 66, sex: 'female' }, output: join(folder, 'node') });
    assert.ok(gunzipSync(await readFile(files[0].output)).equals(bytes), 'Output must match the Node build\'s z-map');
    return { filename: result.filename, bytes: result.bytes.length };
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
}
