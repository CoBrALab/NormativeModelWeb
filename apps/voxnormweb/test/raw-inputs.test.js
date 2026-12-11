// The raw-data mode's file sorting and readiness rules. Needs no data.
import assert from "node:assert/strict";
import test from "node:test";
import { acquisitionFromSidecar, addRawFiles, defaultCorrection, missingForRun, sortRawFiles } from "../src/raw/inputs.ts";

const file = (name) => new File([""], name);

test("a BIDS session sorts into T1, series, gradients, sidecar and reverse image", () => {
  const names = ["sub-01_T1w.nii.gz", "sub-01_dir-AP_dwi.nii.gz", "sub-01_dir-AP_dwi.bval", "sub-01_dir-AP_dwi.bvec", "sub-01_dir-AP_dwi.json",
    "sub-01_dir-PA_dwi.nii.gz", "sub-01_dir-PA_dwi.bval", "sub-01_dir-PA_dwi.bvec", "notes.txt"];
  const files = names.map(file);
  const counts = new Map([[files[2], 127], [files[6], 7]]);
  const sorted = sortRawFiles(files, counts);
  assert.equal(sorted.t1?.name, "sub-01_T1w.nii.gz");
  assert.equal(sorted.dwi?.name, "sub-01_dir-AP_dwi.nii.gz");
  assert.equal(sorted.bvec?.name, "sub-01_dir-AP_dwi.bvec");
  assert.equal(sorted.sidecar?.name, "sub-01_dir-AP_dwi.json");
  assert.equal(sorted.reverse?.name, "sub-01_dir-PA_dwi.nii.gz");
  assert.equal(sorted.reverseBval?.name, "sub-01_dir-PA_dwi.bval");
  assert.deepEqual(sorted.unused.map((f) => f.name), ["notes.txt"]);
  assert.equal(defaultCorrection(sorted), "reverse");
});

test("the series is the one with more volumes, whatever the order", () => {
  const files = ["b_dwi.nii", "b_dwi.bval", "b_dwi.bvec", "a_dwi.nii", "a_dwi.bval", "a_dwi.bvec", "anat.nii.gz"].map(file);
  const sorted = sortRawFiles(files, new Map([[files[1], 6], [files[4], 65]]));
  assert.equal(sorted.dwi?.name, "a_dwi.nii");
  assert.equal(sorted.reverse?.name, "b_dwi.nii");
  assert.equal(sorted.t1?.name, "anat.nii.gz", "the one other image is the T1");
});

test("without a reverse image the correction is SyN-SDC, and two unnamed images give no T1", () => {
  const files = ["dwi.nii.gz", "dwi.bval", "dwi.bvec", "x.nii", "y.nii"].map(file);
  const sorted = sortRawFiles(files, new Map([[files[1], 30]]));
  assert.equal(sorted.t1, null);
  assert.equal(defaultCorrection(sorted), "syn");
});

test("the sidecar gives the direction and readout only when valid", () => {
  assert.deepEqual(acquisitionFromSidecar({ PhaseEncodingDirection: "j-", TotalReadoutTime: 0.05 }), { direction: "j-", readout: 0.05 });
  assert.deepEqual(acquisitionFromSidecar({ PhaseEncodingDirection: "y", TotalReadoutTime: -1 }), { direction: null, readout: null });
  assert.deepEqual(acquisitionFromSidecar(null), { direction: null, readout: null });
});

test("a run lists what it still needs", () => {
  const files = ["sub-01_T1w.nii.gz", "dwi.nii.gz", "dwi.bval", "dwi.bvec"].map(file);
  const sorted = sortRawFiles(files, new Map([[files[2], 30]]));
  assert.deepEqual(missingForRun(sorted, { direction: "j", readout: 0.05, correction: "syn" }), []);
  assert.deepEqual(missingForRun(sorted, { direction: "", readout: null, correction: "syn" }), ["the phase-encoding direction", "the total readout time"]);
  assert.deepEqual(missingForRun(sorted, { direction: "j", readout: null, correction: "none" }), [], "no correction needs no readout time");
  assert.equal(missingForRun(sorted, { direction: "j", readout: 0.05, correction: "reverse" }).length, 1);
});

test("a BIDS field map *_epi without a .bval is the reverse image when there is no second series", () => {
  const files = ["sub-01_T1w.nii.gz", "sub-01_dwi.nii.gz", "sub-01_dwi.bval", "sub-01_dwi.bvec", "sub-01_dir-PA_epi.nii.gz", "sub-01_dir-PA_epi.json"].map(file);
  const sorted = sortRawFiles(files, new Map([[files[2], 65]]));
  assert.equal(sorted.t1?.name, "sub-01_T1w.nii.gz", "the field map is not taken for the T1");
  assert.equal(sorted.reverse?.name, "sub-01_dir-PA_epi.nii.gz");
  assert.equal(sorted.reverseBval, null);
  assert.deepEqual(sorted.unused, []);
  assert.equal(defaultCorrection(sorted), "reverse");
});

test("picks add up: the T1 from anat/, then the series from dwi/", () => {
  const anat = [file("sub-01_T1w.nii.gz")];
  const dwi = ["sub-01_dwi.nii.gz", "sub-01_dwi.bval", "sub-01_dwi.bvec"].map(file);
  const all = addRawFiles(addRawFiles([], anat), dwi);
  const sorted = sortRawFiles(all, new Map([[dwi[1], 65]]));
  assert.equal(sorted.t1?.name, "sub-01_T1w.nii.gz");
  assert.equal(sorted.dwi?.name, "sub-01_dwi.nii.gz");
  const again = addRawFiles(all, [file("sub-01_T1w.nii.gz")]);
  assert.equal(again.length, 4, "a file of the same name replaces the earlier one");
  const other = sortRawFiles(addRawFiles(all, [file("sub-02_T1w.nii.gz")]), new Map([[dwi[1], 65]]));
  assert.equal(other.t1?.name, "sub-02_T1w.nii.gz", "the T1 added last is used");
});
