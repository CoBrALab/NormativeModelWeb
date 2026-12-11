import assert from "node:assert/strict";
import test from "node:test";
import { clampingNotices, guessMarker, guessRole, guessTissue, levelsText, outsideFileName, parseCovariates, parseMarker, skippedNotices, zmapFileName } from "../src/config.js";

test("markers are recognised from common file names", () => {
  for (const [name, marker] of [
    ["maps_UKB_dti_FA.nii.gz", "FA"],
    ["maps_UKB_dti_MD.nii", "MD"],
    ["maps_UKB_noddi_ICVF.nii.gz", "ICVF"],
    ["sub-01_desc-NDI_map.nii.gz", "ICVF"],
    ["maps_UKB_noddi_ISOVF.nii.gz", "ISOVF"],
    ["sub-01_FWF.nii.gz", "ISOVF"],
    ["maps_UKB_noddi_OD.nii.gz", "OD"],
    ["sub-01_odi.nii.gz", "OD"],
  ]) assert.equal(guessMarker(name), marker, name);
});

test("ambiguous or unknown names are left for the user", () => {
  assert.equal(guessMarker("subject.nii.gz"), null);
  assert.equal(guessMarker("FA_and_MD.nii.gz"), null);
  assert.equal(guessMarker("FAST.nii.gz"), null);
});

test("output file names", () => {
  assert.equal(zmapFileName("ISOVF"), "ISOVF_zscore.nii.gz");
  assert.equal(outsideFileName("OD"), "OD_outside_range.nii.gz");
});

test("tissue probability maps are recognised from common file names", () => {
  for (const [name, tissue] of [
    ["maps_UKB_probCSF.nii.gz", "probCSF"],
    ["maps_UKB_probWM.nii", "probWM"],
    ["sub-01_label-CSF_probseg.nii.gz", "probCSF"],
    ["sub-01_label-WM_probseg.nii.gz", "probWM"],
  ]) assert.equal(guessTissue(name), tissue, name);
  for (const name of ["maps_UKB_dti_FA.nii.gz", "csf_and_wm.nii.gz", "probGM.nii.gz", "sub_WM_mask.nii.gz", "CSF.nii.gz", "sub-01_label-WM_mask.nii.gz", "sub-01_desc-probseg_label-WM_mask.nii.gz"]) {
    assert.equal(guessTissue(name), null, name);
  }
  // A marker map is never taken for a tissue map, nor the reverse.
  assert.equal(guessMarker("maps_UKB_probCSF.nii.gz"), null);
});

test("a file name that names both a marker and a tissue map is left for the user to choose", () => {
  for (const name of ["sub-01_space-FA_label-WM_probseg.nii.gz", "sub-01_from-T1w_to-FA_probCSF.nii.gz"]) assert.equal(guessRole(name), null, name);
  assert.equal(guessRole("maps_UKB_dti_FA.nii.gz"), "FA");
  assert.equal(guessRole("sub-01_label-CSF_probseg.nii.gz"), "probCSF");
  assert.equal(guessRole("notes.nii"), null);
});

test("a notice per clamped covariate, none when nothing was clamped", () => {
  const none = { Age: 0, probCSF: 0, probWM: 0 };
  assert.deepEqual(clampingNotices({ age: 60 }, { clamped: none }), []);
  assert.deepEqual(clampingNotices({ age: 38 }, { clamped: { ...none, Age: 1000, probWM: 12 } }), [
    "Age 38 is outside the training range at 1,000 voxels; scored at the range's nearest end",
    "WM probability outside the training range at 12 voxels; scored at the range's nearest end",
  ]);
  assert.deepEqual(clampingNotices({ age: 60 }, { clamped: { ...none, probCSF: 3 } }), ["CSF probability outside the training range at 3 voxels; scored at the range's nearest end"]);
});

test("a notice per reason voxels were left unscored", () => {
  assert.deepEqual(skippedNotices({ missingCovariate: 0, unknownLevel: 0 }), []);
  assert.deepEqual(skippedNotices({ missingCovariate: 1200, unknownLevel: 3 }), [
    "1,200 voxels not scored: the CSF or WM probability there is −1e-6 or less, or not a number, so its log is undefined",
    "3 voxels not scored: their models were never trained at this sex, scanner and sequence",
  ]);
});

test("levels as text", () => {
  assert.equal(levelsText({ Sex: "0", Scanner: "cheadle", Sequence: "UKB" }), "Sex=0, Scanner=cheadle, Sequence=UKB");
});

test("covariates need a plausible age and a sex", () => {
  assert.deepEqual(parseCovariates("63.5", "female"), { age: 63.5, sex: "female" });
  assert.deepEqual(parseCovariates(" 72 ", "male"), { age: 72, sex: "male" });
  // Plain decimal digits only: a comma, a unit, hex, binary, octal or an exponent is a typo, not a number.
  for (const [age, sex] of [["", "male"], [" ", "male"], ["undefined", "male"], ["0", "male"], ["-4", "female"], ["130", "male"], ["66,5", "female"], ["72y", "female"], ["0x42", "female"], ["0b1000010", "male"], ["0o102", "male"], ["1e2", "female"], ["6.6e1", "female"], ["66.", "female"], [".5", "male"], ["Infinity", "male"], ["60", ""], ["60", "undefined"], ["60", "F"]]) {
    assert.equal(parseCovariates(age, sex), null, `${age}/${sex}`);
  }
});

test("a marker is parsed from its name or a file-name alias, in any case", () => {
  for (const [name, marker] of [["FA", "FA"], ["md", "MD"], ["NDI", "ICVF"], ["fwf", "ISOVF"], ["FISO", "ISOVF"], ["odi", "OD"], [" OD ", "OD"]]) assert.equal(parseMarker(name), marker, name);
  for (const name of ["", "XY", "FA_MD", "T1"]) assert.equal(parseMarker(name), null, name);
});
