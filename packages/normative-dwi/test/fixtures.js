// Loads the local PCNtoolkit parity fixtures (validation/make_fixtures.py).
import { existsSync, readFileSync } from "node:fs";
import { LOG_OFFSET } from "../src/model.js";

export { caseSubject, fixtureModel } from "./fixture-params.js";

/**
 * Whether nm_pipeline would hand this case to predict at all: it drops a row
 * whose probCSF or probWM has no finite log (n01 prepare_voxel_frames). The
 * references hold predict's z, which exists where the voxel does not use the
 * bad probability.
 */
export const caseHasTissue = (c) => [c.probCSF, c.probWM].every((p) => p !== null && Number.isFinite(Math.log(p + LOG_OFFSET)));

export const FIXTURE_MARKERS = ["FA", "MD", "ICVF", "ISOVF", "OD"];

/** Fixtures are made locally by validation/make_fixtures.py and never committed. */
export function fixturesAvailable() {
  return FIXTURE_MARKERS.every((marker) => existsSync(new URL(`./fixtures/predict-${marker}.json`, import.meta.url)));
}

export function loadFixture(marker) {
  return JSON.parse(readFileSync(new URL(`./fixtures/predict-${marker}.json`, import.meta.url), "utf8"));
}

/** The committed, data-free reference (validation/make_synthetic_reference.py). */
export function loadReference() {
  return JSON.parse(readFileSync(new URL("./reference/synthetic-pcn.json", import.meta.url), "utf8"));
}
