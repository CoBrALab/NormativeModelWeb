import type { Covariates, Marker, ScoreCounts, TissueCovariate } from "./model.js";

/** The marker a file name names, or null when it names none or several. */
export function guessMarker(fileName: string): Marker | null;
export function isMarker(value: string): value is Marker;
/** The marker a name gives (FA, MD, ICVF, ISOVF or OD, or an alias such as NDI or ODI), in any case, or null. */
export function parseMarker(name: string): Marker | null;
/** Covariates from form, automation or command-line values, or null unless age is plain decimal digits in (0, 120] and sex is female or male. */
export function parseCovariates(age: string, sex: string): Covariates | null;
/** Output file name for a marker's z-map. */
export function zmapFileName(marker: Marker): string;
/** Output file name for a marker's out-of-range mask. */
export function outsideFileName(marker: Marker): string;
/** The tissue probability a file name names (probCSF or probWM), or null. */
export function guessTissue(fileName: string): TissueCovariate | null;
/** What a file name says a map is (a marker or a tissue probability), or null when it names neither, or both. */
export function guessRole(fileName: string): Marker | TissueCovariate | null;
/** One status line per reason that left voxels with a model and a value unscored, or none. */
export function skippedNotices(counts: Pick<ScoreCounts, "missingCovariate" | "unknownLevel">): string[];
/** One status line per covariate that was clamped into the training range somewhere, or none. */
export function clampingNotices(covariates: Pick<Covariates, "age">, counts: Pick<ScoreCounts, "clamped">): string[];
/** The levels a subject is scored at, as "Sex=0, Scanner=cheadle, Sequence=UKB". */
export function levelsText(levels: Record<string, string>): string;
