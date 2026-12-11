// DOM-free rules of the raw-data mode (unit-tested under Node): which dropped file is the T1, the
// DWI series and its gradients, the sidecar and the reverse phase-encoding image, and what the
// pipeline still needs before it can run.
import type { Correction } from "@neurodesk/normative-dwi/pipeline";

/** The files a raw run uses, sorted from what the user dropped. */
export interface RawFiles {
  t1: File | null;
  dwi: File | null;
  bval: File | null;
  bvec: File | null;
  sidecar: File | null;
  reverse: File | null;
  reverseBval: File | null;
  /** Files that fit no role. */
  unused: File[];
}

/** The SDC routes of runRawPipeline (its CORRECTIONS). */
export type { Correction };
export const PE_DIRECTIONS = ["i", "i-", "j", "j-", "k", "k-"] as const;

const IMAGE = /\.nii(\.gz)?$/i;
const stem = (name: string) => name.replace(/\.(nii\.gz|nii|bval|bvec|json)$/i, "");

/**
 * Sorts files into the raw run's roles. Each image with a .bval and .bvec of the same stem is a
 * DWI series; the one with the most volumes (bval entries) is the series, a second one is the
 * reverse phase-encoding image. Without a second series, a BIDS field map *_epi image (no .bval;
 * its first volume is the b0) is the reverse image. The T1 is the last image named *_T1w (files
 * added later win), else the one other image. `bvalCounts` gives each .bval file's number of entries.
 */
export function sortRawFiles(files: File[], bvalCounts: Map<File, number>): RawFiles {
  const byStem = new Map<string, File[]>();
  for (const file of files) byStem.set(stem(file.name), [...(byStem.get(stem(file.name)) ?? []), file]);
  const find = (group: File[], pattern: RegExp) => group.find((f) => pattern.test(f.name)) ?? null;
  const series: { image: File; bval: File; bvec: File | null; sidecar: File | null; count: number }[] = [];
  const others: { image: File; sidecar: File | null }[] = [];
  for (const group of byStem.values()) {
    const image = find(group, IMAGE);
    const bval = find(group, /\.bval$/i);
    const sidecar = find(group, /\.json$/i);
    if (image && bval) series.push({ image, bval, bvec: find(group, /\.bvec$/i), sidecar, count: bvalCounts.get(bval) ?? 0 });
    else if (image) others.push({ image, sidecar });
  }
  series.sort((a, b) => b.count - a.count);
  const [main, second] = series;
  const fieldMaps = others.filter(({ image }) => /_epi\.nii(\.gz)?$/i.test(image.name));
  const fieldMap = second ? null : fieldMaps.at(-1) ?? null;
  const candidates = others.filter((other) => !fieldMaps.includes(other));
  const named = candidates.filter(({ image }) => /_T1w\.nii(\.gz)?$/i.test(image.name));
  const t1 = named.at(-1)?.image ?? (candidates.length === 1 ? candidates[0].image : null);
  const reverse = second ?? (fieldMap && { image: fieldMap.image, bval: null, bvec: null, sidecar: fieldMap.sidecar });
  const used = new Set<File>([t1, main?.image, main?.bval, main?.bvec, main?.sidecar, reverse?.image, reverse?.bval, reverse?.bvec, reverse?.sidecar].filter((f): f is File => Boolean(f)));
  return {
    t1,
    dwi: main?.image ?? null,
    bval: main?.bval ?? null,
    bvec: main?.bvec ?? null,
    sidecar: main?.sidecar ?? null,
    reverse: reverse?.image ?? null,
    reverseBval: reverse?.bval ?? null,
    unused: files.filter((f) => !used.has(f)),
  };
}

/** The files after adding `added` to `previous`: a file of the same name is replaced. */
export function addRawFiles(previous: File[], added: File[]): File[] {
  const names = new Set(added.map((f) => f.name));
  return [...previous.filter((f) => !names.has(f.name)), ...added];
}

/** The phase-encoding direction and total readout time a BIDS sidecar gives, if any. */
export function acquisitionFromSidecar(sidecar: Record<string, unknown> | null): { direction: string | null; readout: number | null } {
  const direction = typeof sidecar?.PhaseEncodingDirection === "string" && (PE_DIRECTIONS as readonly string[]).includes(sidecar.PhaseEncodingDirection) ? sidecar.PhaseEncodingDirection : null;
  const readout = typeof sidecar?.TotalReadoutTime === "number" && sidecar.TotalReadoutTime > 0 ? sidecar.TotalReadoutTime : null;
  return { direction, readout };
}

/** The correction to use: a reverse-PE image gives PyHySCO, otherwise SyN-SDC with the T1. */
export function defaultCorrection(files: RawFiles): Correction {
  return files.reverse ? "reverse" : "syn";
}

/** What is still missing before a raw run can start, as short phrases; empty when ready. */
export function missingForRun(files: RawFiles, { direction, readout, correction }: { direction: string; readout: number | null; correction: Correction }): string[] {
  const missing: string[] = [];
  if (!files.t1) missing.push("a T1-weighted image (*_T1w.nii.gz)");
  if (!files.dwi) missing.push("the DWI series with its .bval and .bvec");
  else if (!files.bvec) missing.push(`${files.dwi.name}'s .bvec`);
  if (!(PE_DIRECTIONS as readonly string[]).includes(direction)) missing.push("the phase-encoding direction");
  if (correction !== "none" && !(readout !== null && readout > 0)) missing.push("the total readout time");
  if (correction === "reverse" && !files.reverse) missing.push("the reverse phase-encoding image (or choose another correction)");
  return missing;
}
