// Input interpretation and output naming shared by the web app and the command line.
import { MARKERS } from "./model.js";

const MARKER_TOKENS = {
  FA: "FA",
  MD: "MD",
  ICVF: "ICVF",
  NDI: "ICVF",
  ISOVF: "ISOVF",
  FWF: "ISOVF",
  FISO: "ISOVF",
  OD: "OD",
  ODI: "OD",
};

/** The marker a file name names, or null when it names none or several. */
export function guessMarker(fileName) {
  const tokens = fileName.replace(/\.nii(\.gz)?$/i, "").toUpperCase().split(/[^A-Z0-9]+/);
  const found = new Set(tokens.map((t) => MARKER_TOKENS[t]).filter(Boolean));
  return found.size === 1 ? [...found][0] : null;
}

export function isMarker(value) {
  return MARKERS.includes(value);
}

/** The marker a name gives (FA, MD, ICVF, ISOVF or OD, or an alias such as NDI or ODI), in any case, or null. */
export function parseMarker(name) {
  return MARKER_TOKENS[name.trim().toUpperCase()] ?? null;
}

/**
 * Covariates from form, automation or command-line values, or null unless age
 * is a number above 0 and up to 120 and sex is female or male. The age must be
 * written as plain decimal digits: "66,5", "72y", "0x42" or "1e2" is refused,
 * not read as 66, 72, 66 or 100.
 */
export function parseCovariates(age, sex) {
  const text = String(age).trim();
  if (!/^\d+(\.\d+)?$/.test(text)) return null;
  const years = Number(text);
  if (years <= 0 || years > 120) return null;
  return sex === "female" || sex === "male" ? { age: years, sex } : null;
}

/** Output file name for a marker's z-map. */
export const zmapFileName = (marker) => `${marker}_zscore.nii.gz`;

/** Output file name for a marker's out-of-range mask. */
export const outsideFileName = (marker) => `${marker}_outside_range.nii.gz`;

const TISSUE_TOKENS = { PROBCSF: "probCSF", PROBWM: "probWM" };
/** Tissue words that name a probability map only in a BIDS *_probseg name (the suffix): alone they may be a mask. */
const PROBSEG_TOKENS = { CSF: "probCSF", WM: "probWM" };

/** The tissue probability a file name names (probCSF or probWM, as in maps_UKB_probCSF.nii.gz or label-CSF_probseg.nii.gz), or null. */
export function guessTissue(fileName) {
  const tokens = fileName.replace(/\.nii(\.gz)?$/i, "").toUpperCase().split(/[^A-Z0-9]+/);
  const names = tokens.filter(Boolean).at(-1) === "PROBSEG" ? { ...TISSUE_TOKENS, ...PROBSEG_TOKENS } : TISSUE_TOKENS;
  const found = new Set(tokens.map((t) => names[t]).filter(Boolean));
  return found.size === 1 ? [...found][0] : null;
}

/**
 * What a file name says a map is: a marker, a tissue probability, or null
 * when it names neither, or both (space-FA_label-WM_probseg), for the user
 * to choose.
 */
export function guessRole(fileName) {
  const marker = guessMarker(fileName);
  const tissue = guessTissue(fileName);
  return marker && tissue ? null : (marker ?? tissue);
}

/** One status line per reason that left voxels with a model and a value unscored, or none. */
export function skippedNotices(counts) {
  const notices = [];
  if (counts.missingCovariate) notices.push(`${counts.missingCovariate.toLocaleString("en")} voxels not scored: the CSF or WM probability there is −1e-6 or less, or not a number, so its log is undefined`);
  if (counts.unknownLevel) notices.push(`${counts.unknownLevel.toLocaleString("en")} voxels not scored: their models were never trained at this sex, scanner and sequence`);
  return notices;
}

/** One status line per covariate that was clamped into the training range somewhere, or none. */
export function clampingNotices(covariates, counts) {
  const notices = [];
  if (counts.clamped.Age) notices.push(`Age ${covariates.age} is outside the training range at ${counts.clamped.Age.toLocaleString("en")} voxels; scored at the range's nearest end`);
  for (const [name, label] of [["probCSF", "CSF"], ["probWM", "WM"]]) {
    if (counts.clamped[name]) notices.push(`${label} probability outside the training range at ${counts.clamped[name].toLocaleString("en")} voxels; scored at the range's nearest end`);
  }
  return notices;
}

/** The levels a subject is scored at, as "Sex=0, Scanner=cheadle, Sequence=UKB". */
export const levelsText = (levels) => Object.entries(levels).map(([effect, level]) => `${effect}=${level}`).join(", ");
