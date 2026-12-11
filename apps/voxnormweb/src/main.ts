// VoxNormWeb: maps in, z-maps out. The interface comes from the shared
// workspace vocabulary; the science is in @neurodesk/voxnormweb
// (packages/voxnormweb, shared with the command line; see docs/GLOSSARY.md
// and docs/adr/).
import "@neurodesk/webapp-components/styles/imaging-workspace.css";
import { mountImagingWorkspace } from "@neurodesk/webapp-components/core/mount-imaging-workspace";
import {
  bindFileDrop,
  bindInfoTooltips,
  createConsole,
  createExampleSelector,
  createInfoDialog,
  createResultList,
  createViewerToolbar,
  ProgressManager,
} from "@neurodesk/webapp-components/ui";
import { downloadBlob, downloadFile } from "@neurodesk/webapp-components/file-io/download";
import { zipSync } from "fflate";
import { registerAppAutomation } from "@neurodesk/webapp-components/automation";
import {
  FIELD_OF_VIEW,
  MARKERS,
  TISSUE_COVARIATES,
  displayNifti,
  fieldOfViewOverlap,
  filesDirectory,
  gridMapping,
  guessRole,
  isMarker,
  levelsText,
  NothingScoredError,
  outsideFileName,
  loadSubjectMap,
  openModelStore,
  parseCovariates,
  readBackground,
  scoreMap,
  tissueOnGrid,
  voxelAtMm,
  zmapFileName,
  type BackgroundImage,
  type Covariates,
  type Marker,
  type ModelStore,
  type StoreSource,
  type SubjectMap,
  type TissueCovariate,
} from "@neurodesk/voxnormweb";
import { APP, DEFAULT_STORE_URL, Z_DISPLAY_LIMIT, Z_LIMIT_RANGE, parseThreads, parseZLimit } from "./config.ts";
import { cachingFetch, clearModelCache, pruneOldCaches } from "./model-store/persistent-cache.ts";
import { createZViewer } from "./viewer.ts";
import { acquisitionFromSidecar, addRawFiles, defaultCorrection, missingForRun, sortRawFiles, type Correction, type RawFiles } from "./raw/inputs.ts";
import { loadTemplates, runRawWorker } from "./raw/pipeline.ts";
import examples from "../examples.json";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

mountImagingWorkspace({
  controls: "#controls",
  viewer: "#viewer",
  status: "#status",
  title: APP.title,
  subtitle: "Voxelwise normative z-scores for diffusion microstructure",
  mark: "N",
  controlsContract: { about: "#aboutBtn", privacy: "#privacyBtn" },
});

const viewer = createZViewer("gl1", (text) => ($("location").textContent = text));
// The z-map's opacity over a background, top right as in the other apps: the
// shared Overlay slider (uniform opacity) and, beside it, opacity from |z|.
const fromZControl = document.createElement("label");
fromZControl.className = "nd-check nd-opacity-control";
fromZControl.title = "Opacity from |z|: each voxel's opacity is |z| divided by the ±|z| limit, full from the limit on. Off: the Overlay slider sets one opacity for the whole z-map.";
fromZControl.innerHTML = `<input id="opacityFromZ" type="checkbox" checked disabled aria-label="Opacity from |z|" /> From |z|`;
// Where the colour saturates (one value for ±z, so CET-D1 stays centred on 0).
const limitControl = document.createElement("label");
limitControl.className = "nd-opacity-control";
limitControl.title = `Colour limit: z-scores of ±|z| and beyond take the colormap's end colours (${Z_LIMIT_RANGE.min}–${Z_LIMIT_RANGE.max}; default ${Z_DISPLAY_LIMIT}). Display only: the downloaded z-maps keep their values.`;
limitControl.innerHTML = `±|z| <input id="zLimit" class="nd-window-input" type="number" min="${Z_LIMIT_RANGE.min}" max="${Z_LIMIT_RANGE.max}" step="0.5" value="${Z_DISPLAY_LIMIT}" aria-label="Colour limit, |z|" />`;
const toolbar = createViewerToolbar({
  window: false, overlay: true, colormap: false, download: false, screenshot: false,
  actions: [fromZControl],
  views: (["multiplanar", "axial", "coronal", "sagittal"] as const).map((id) => ({
    id,
    label: id === "multiplanar" ? "3-Plane" : id[0].toUpperCase() + id.slice(1),
    active: id === "multiplanar",
    onClick: () => { viewer.setView(id); toolbar.setActive(id); },
  })),
});
$("viewer").prepend(toolbar);
// The toolbar scopes its controls' ids; name them for the rest of the app (as SynthSeg does).
// Order: ±|z|, then the Overlay slider, then From |z| (actions follow the slider).
toolbar.control("overlayOpacityControl")!.before(limitControl);
toolbar.control("overlayOpacity")!.id = "overlayOpacity";
toolbar.control("overlayOpacityValue")!.id = "overlayOpacityValue";
($("overlayOpacity") as HTMLInputElement).value = "1";
const log = createConsole({ id: "technicalLog", resizable: true });
$("viewer").append(log);
const progress = new ProgressManager();
bindInfoTooltips(document);
const info = createInfoDialog();
$("aboutBtn").onclick = () => info.open(`About ${APP.title}`, $("aboutContent"));
$("privacyBtn").onclick = () => info.open("Privacy", $("privacyContent"));

/** What a loaded map is used as: a marker to score, a tissue covariate, or nothing. */
type Role = Marker | TissueCovariate;
const isTissue = (role: Role | null): role is TissueCovariate => (TISSUE_COVARIATES as readonly string[]).includes(role ?? "");
const TISSUE_LABELS: Record<TissueCovariate, string> = { probCSF: "CSF probability", probWM: "WM probability" };

interface InputMap {
  file: File;
  map: SubjectMap;
  role: Role | null;
  /** Why the map cannot be used with the open store, if it cannot. */
  problem?: string;
}
/** An out-of-range mask: download only. */
interface MaskOutput {
  [key: string]: unknown;
  description: string;
  file: File;
  viewable: false;
}
interface ZmapOutput {
  [key: string]: unknown;
  description: string;
  file: File;
  /** Display copies saturated at a colour limit, made on first view at that limit. */
  views: (limit: number) => DisplayCopies;
  /** The map's header: the grid the z-map is on. */
  header: SubjectMap["header"];
  /** True z on the map's grid (NaN where not scored), for the viewer's readout. */
  values: Float32Array;
  /** World position (mm) → the map voxel there (index into `values`, centre in mm), or null. */
  locate: ReturnType<typeof voxelAtMm>;
}

let inputs: InputMap[] = [];
let outputs: Record<string, ZmapOutput> = {};
let masks: Record<string, MaskOutput> = {};
let store: ModelStore | null = null;
/** A store served over HTTP, read through the persistent cache. */
const urlSource = (url: string): StoreSource => ({ kind: "url", url, fetch: cachingFetch() });
let storeSource: StoreSource | null = DEFAULT_STORE_URL ? urlSource(DEFAULT_STORE_URL) : null;
let running: AbortController | null = null;
let background: (BackgroundImage & { file: File }) | null = null;
let shownMarker: string | null = null;
/** |z| where the viewer's colour saturates, from the toolbar's ±|z| box. */
let zLimit = Z_DISPLAY_LIMIT;

interface DisplayCopies {
  /** The z-map alone: unscored voxels below the range (displayNifti's default). */
  zmap: File;
  /** The z-map over a background (unscored voxels 0), its |z| and its scored mask (the opacity, from |z| or uniform). */
  overlay: File;
  magnitude: File;
  scored: File;
}

/** Display copies of one z-map, saturated at the limit asked for; the last one is kept. */
function displayCopies(z: Float64Array, valid: Uint8Array, mapping: Int32Array, map: SubjectMap, name: string): (limit: number) => DisplayCopies {
  const magnitude = z.map(Math.abs);
  let last: { limit: number; copies: DisplayCopies } | null = null;
  const file = (bytes: Uint8Array, suffix: string) => new File([bytes as Uint8Array<ArrayBuffer>], name.replace(/\.nii\.gz$/, `${suffix}.nii`));
  // 1 where scored (saturating 1 at a limit of 1 keeps it 1), 0 elsewhere; the same at every limit.
  const scored = file(displayNifti(new Float64Array(z.length).fill(1), valid, mapping, map, 1, 0), "_scored");
  return (limit) => {
    if (last?.limit !== limit) {
      last = { limit, copies: {
        zmap: file(displayNifti(z, valid, mapping, map, limit), ""),
        overlay: file(displayNifti(z, valid, mapping, map, limit, 0), "_overlay"),
        magnitude: file(displayNifti(magnitude, valid, mapping, map, limit, 0), "_abs"),
        scored,
      } };
    }
    return last.copies;
  };
}

function status(message: string, error = false) {
  $("statusText").textContent = message;
  $("statusText").classList.toggle("error", error);
  log.log(message, error ? "error" : "info");
}

const uiCovariates = () => parseCovariates(($("age") as HTMLInputElement).value, ($("sex") as HTMLSelectElement).value);
const markerInputs = () => inputs.filter((i): i is InputMap & { role: Marker } => isMarker(i.role ?? ""));
const tissueInput = (name: TissueCovariate) => inputs.find((i) => i.role === name);

function refreshActions() {
  const inputsReady = rawMode() ? rawMissing().length === 0 && rawThreads() !== null : markerInputs().length > 0 && TISSUE_COVARIATES.every(tissueInput);
  const ready = !running && storeSource && uiCovariates() && inputsReady;
  ($("runButton") as HTMLButtonElement).disabled = !ready;
}

/** While scoring, nothing that feeds the run may change. */
function setBusy(busy: boolean) {
  for (const id of ["imageInput", "backgroundInput", "clearBackgroundButton", "storeFolder", "storeUrl", "age", "sex", "clearCacheButton",
    "modeRaw", "modeMaps", "rawInput", "clearRawButton", "peDirection", "readoutTime", "correction", "threads"]) ($(id) as HTMLInputElement).disabled = busy;
  for (const select of $("mapList").querySelectorAll("select")) select.disabled = busy;
  exampleControl.setDisabled(busy);
  refreshActions();
}

const results = createResultList<ZmapOutput | MaskOutput>({
  element: $("resultList"),
  onView: (stage) => void showOutput(stage),
  onDownload: (_stage, result) => result && downloadFile(result.file),
});

/** The z-maps, each followed by its out-of-range mask. */
function renderResults(order: string[] = Object.keys(outputs)) {
  const rows: Record<string, ZmapOutput | MaskOutput> = {};
  const stages: string[] = [];
  for (const marker of order) {
    rows[marker] = outputs[marker];
    stages.push(marker);
    if (masks[marker]) {
      rows[`${marker}-outside`] = masks[marker];
      stages.push(`${marker}-outside`);
    }
  }
  results.render(rows, stages);
}

async function showOutput(marker: string) {
  const output = outputs[marker];
  if (!output) return;
  const mismatch = background && backgroundProblem(background, output.header);
  if (mismatch) {
    setBackground(null);
    status(mismatch, true);
  }
  shownMarker = marker;
  await viewer.show({ ...output.views(zLimit), background: background?.file, limit: zLimit }, (mm) => {
    const voxel = output.locate(mm);
    if (!voxel) return "";
    const value = output.values[voxel.index];
    const where = `${voxel.centre.map((v) => Number(v.toFixed(1))).join(", ")} mm`;
    return `${where} · ${Number.isFinite(value) ? `${marker} z = ${value.toFixed(3)}` : `${marker} not scored`}`;
  });
  $("emptyState").hidden = true;
  if (!mismatch) status(showingText(marker));
}

function showingText(marker: string): string {
  if (!background) return `Showing ${marker} z-map · colour saturates at |z| = ${zLimit}`;
  const { fromZ, opacity } = overlayStyle();
  return `Showing ${marker} z-map over ${background.name} · ${fromZ
    ? `opacity grows with |z|, opaque and colour saturated at |z| = ${zLimit}`
    : `opacity ${Math.round(100 * opacity)}%, colour saturates at |z| = ${zLimit}`}`;
}

/** The z-map's opacity over a background, from the controls. */
const overlayStyle = () => ({
  fromZ: ($("opacityFromZ") as HTMLInputElement).checked,
  opacity: Number(($("overlayOpacity") as HTMLInputElement).value),
});

/** Apply the opacity controls: they act over a background only, and the slider is for uniform opacity. */
function applyOverlayStyle() {
  const style = overlayStyle();
  ($("opacityFromZ") as HTMLInputElement).disabled = !background;
  ($("overlayOpacity") as HTMLInputElement).disabled = !background || style.fromZ;
  $("overlayOpacityValue").textContent = `${Math.round(100 * style.opacity)}%`;
  void viewer.setOverlayOpacity(style)
    .then(() => { if (shownMarker && outputs[shownMarker] && background) status(showingText(shownMarker)); })
    .catch((error) => status(`Viewer: ${(error as Error).message}`, true));
}

/** Least share of the z-map's field of view a background must cover. */
const MIN_BACKGROUND_OVERLAP = 0.5;

/** Why a background cannot sit under a z-map on `header`'s grid, if it cannot. */
function backgroundProblem(image: BackgroundImage, header: SubjectMap["header"]): string | undefined {
  const overlap = fieldOfViewOverlap(image.header, header);
  if (overlap >= MIN_BACKGROUND_OVERLAP) return undefined;
  return `${image.name}: its field of view covers only ${Math.round(100 * overlap)}% of the z-map grid; is it in UK Biobank space?`;
}

function setBackground(image: (BackgroundImage & { file: File }) | null) {
  background = image;
  $("backgroundInfo").hidden = !image;
  $("backgroundInfo").textContent = image ? `${image.name} · ${image.header.nx}×${image.header.ny}×${image.header.nz} at ${image.header.voxelSize.map((v) => Number(v.toFixed(2))).join("×")} mm` : "";
  $("clearBackgroundButton").hidden = !image;
  applyOverlayStyle();
}

/** Show the background change: under the shown z-map, or alone before any run. */
async function redisplay() {
  if (shownMarker && outputs[shownMarker]) return showOutput(shownMarker);
  if (!background) {
    await viewer.show({}, null);
    $("emptyState").hidden = false;
    return;
  }
  await viewer.show({ background: background.file }, null);
  $("emptyState").hidden = true;
  status(`Background ${background.name} loaded · compute z-maps to draw them over it`);
}

/** Read a background image; the first file is used. */
async function loadBackground(files: File[]) {
  if (running) throw new Error("Wait for the current run to finish, or cancel it.");
  const [file] = files;
  const image = { ...(await readBackground(file.name, file)), file };
  const reference = (shownMarker && outputs[shownMarker]?.header) || inputs[0]?.map.header;
  const problem = reference && backgroundProblem(image, reference);
  if (problem) throw new Error(problem);
  setBackground(image);
  await redisplay();
  if (files.length > 1) status(`Background: using ${file.name}; ignored ${files.slice(1).map((f) => f.name).join(", ")}`, true);
}

function renderMapList() {
  const list = $("mapList");
  list.replaceChildren(
    ...inputs.map((input, index) => {
      const field = document.createElement("div");
      field.className = "nd-field";
      const label = document.createElement("label");
      label.htmlFor = `marker-${index}`;
      label.textContent = input.file.name;
      const select = document.createElement("select");
      select.id = `marker-${index}`;
      select.append(new Option("Not used", ""), ...MARKERS.map((m) => new Option(m, m)), ...TISSUE_COVARIATES.map((t) => new Option(`${TISSUE_LABELS[t]} (covariate)`, t)));
      select.value = input.role ?? "";
      select.disabled = Boolean(running);
      select.onchange = () => {
        const role = isMarker(select.value) || isTissue(select.value as Role) ? (select.value as Role) : null;
        // One map per role: choosing a role takes it from any other map.
        for (const other of inputs) if (other !== input && role && other.role === role) other.role = null;
        input.role = role;
        renderMapList();
        refreshActions();
      };
      field.append(label, select);
      if (input.problem) {
        const message = document.createElement("p");
        message.className = "nd-message warning";
        message.id = `marker-${index}-problem`;
        message.textContent = input.problem;
        select.setAttribute("aria-describedby", message.id);
        field.append(message);
      }
      return field;
    }),
  );
  $("dropZone").classList.toggle("has-files", inputs.length > 0);
}

/** Tell the page drop which files the list holds now, so Undo restores it as it was. */
function reportFiles() {
  $("imageInput").dispatchEvent(new CustomEvent("nd-files", { bubbles: true, detail: { files: inputs.map((i) => i.file) } }));
}

function resetOutputs() {
  outputs = {};
  masks = {};
  shownMarker = null;
  results.render({});
}

/** Bumped by clearMaps: a load that started before a clear must not add to the new list. */
let loadGeneration = 0;

/** Read maps and add them to the list; a newer map of a marker or tissue replaces the older one. Returns the maps read. */
async function loadMaps(files: File[], signal?: AbortSignal): Promise<InputMap[]> {
  if (running) throw new Error("Wait for the current run to finish, or cancel it.");
  const generation = loadGeneration;
  const loaded: InputMap[] = [];
  for (const file of files) {
    signal?.throwIfAborted();
    if (generation !== loadGeneration) return [];
    try {
      const map = await loadSubjectMap(file.name, await file.arrayBuffer());
      loaded.push({ file, map, role: guessRole(file.name), problem: store ? gridProblem(map, store) : undefined });
    } catch (error) {
      status((error as Error).message, true);
    }
  }
  signal?.throwIfAborted();
  if (generation !== loadGeneration || running) return [];
  // One map per role: within this batch the last file wins, and it replaces an earlier map.
  const seen = new Set<Role>();
  const duplicates: string[] = [];
  for (const input of [...loaded].reverse()) {
    if (!input.role) continue;
    if (seen.has(input.role)) {
      duplicates.push(input.file.name);
      input.role = null;
    } else seen.add(input.role);
  }
  const replaced = inputs.filter((i) => i.role && seen.has(i.role));
  inputs = [...inputs.filter((i) => !replaced.includes(i)), ...loaded];
  resetOutputs();
  renderMapList();
  // The page drop records what an input holds; tell it after every change
  // (drop-zone adds never fire `change`, and failed files are not in the list).
  reportFiles();
  const unnamed = loaded.filter((i) => !i.role).length;
  const missing = TISSUE_COVARIATES.filter((t) => !tissueInput(t)).map((t) => TISSUE_LABELS[t]);
  if (duplicates.length) status(`Same marker or tissue twice; set to "Not used": ${duplicates.join(", ")}`, true);
  else if (loaded.length) {
    const todo = [unnamed ? `choose what ${unnamed} map(s) are` : "", missing.length ? `add the ${missing.join(" and ")} map${missing.length > 1 ? "s" : ""}` : ""].filter(Boolean);
    status(`${loaded.length} map(s) loaded${todo.length ? ` · ${todo.join("; ")}` : ""}`);
  }
  refreshActions();
  return loaded;
}

function clearMaps() {
  if (running) return; // e.g. the status-bar Undo after a page drop, during a run
  loadGeneration++;
  inputs = [];
  setBackground(null); // it belongs to the subject being replaced
  resetOutputs();
  renderMapList();
  refreshActions();
}

/** Why a map cannot be scored against the store (without its file name, shown beside it), if it cannot. */
function gridProblem(map: SubjectMap, modelStore: ModelStore): string | undefined {
  try {
    gridMapping(map, modelStore.grid);
    return undefined;
  } catch (error) {
    const message = (error as Error).message;
    return message.startsWith(`${map.name}: `) ? message.slice(map.name.length + 2) : message;
  }
}

/** Open the chosen store once; a store chosen meanwhile wins over a slow open. */
async function ensureStore(): Promise<ModelStore> {
  const source = storeSource;
  if (!source) throw new Error("Choose a model store under Advanced settings");
  if (store) return store;
  status("Opening model store…");
  const opened = await openModelStore(source);
  if (storeSource !== source) throw new Error("The model store changed while it was opening; run again.");
  store = opened;
  log.log(`Model store ${opened.label}: ${opened.family}, ${opened.markers.join(", ")}, ${opened.grid.nVox} voxels`, "info");
  for (const input of inputs) input.problem = gridProblem(input.map, opened);
  renderMapList();
  return opened;
}

function setStoreSource(source: StoreSource | null) {
  storeSource = source;
  store = null;
  for (const input of inputs) input.problem = undefined;
  renderMapList();
  refreshActions();
}

interface RunResult {
  artifacts: { role: string; file: File }[];
  provenance: Record<string, unknown>;
}

async function run(cov: Covariates, signal: AbortSignal): Promise<RunResult> {
  const modelStore = await ensureStore();
  signal.throwIfAborted();
  const chosen = markerInputs();
  if (!chosen.length) throw new Error("Load at least one map and choose its marker");
  // The tissue maps are every voxel model's covariates: without them nothing is scored.
  const tissueMaps: Partial<Record<TissueCovariate, SubjectMap>> = {};
  for (const name of TISSUE_COVARIATES) {
    const input = tissueInput(name);
    if (!input) throw new Error(`Load the ${TISSUE_LABELS[name]} map (${name}): the models use it as a covariate`);
    if (input.problem) throw new Error(`${input.file.name}: ${input.problem}`);
    tissueMaps[name] = input.map;
  }
  const tissue = tissueOnGrid(modelStore.grid, tissueMaps);
  // ISOVF is scored only inside the field of view its session's FA map marks.
  const fieldOfView = (marker: Marker) => chosen.find((i) => i.role === FIELD_OF_VIEW[marker] && !i.problem)?.map;
  const whyNot = (input: InputMap & { role: Marker }): string | undefined => {
    if (input.problem) return input.problem;
    if (!modelStore.markers.includes(input.role)) return `the store has no ${input.role} models`;
    const needed = FIELD_OF_VIEW[input.role];
    if (needed && !fieldOfView(input.role)) return `${input.role} needs the ${needed} map of the same session: load it too`;
    return undefined;
  };
  const usable = chosen.filter((i) => !whyNot(i));
  // Skipped maps with their reasons: not scoreable up front, or nothing could be scored in them.
  const skipped: { input: InputMap & { role: Marker }; reason: string }[] = chosen.flatMap((input) => {
    const reason = whyNot(input);
    return reason ? [{ input, reason }] : [];
  });
  for (const { input, reason } of skipped) log.log(`${input.file.name}: ${reason}`, "warning");
  if (!usable.length) throw new Error(`${skipped[0].input.file.name}: ${skipped[0].reason}`);

  resetOutputs();
  const produced: Record<string, ZmapOutput> = {};
  const producedMasks: Record<string, MaskOutput> = {};
  let anyClamped = false;
  let anyUnscored = false;
  const levels: Record<string, Record<string, string>> = {};
  const clamped: Record<string, Record<string, number>> = {};
  const unscored: Record<string, { missingCovariate: number; unknownLevel: number }> = {};
  const done: (InputMap & { role: Marker })[] = [];
  const started = performance.now();
  for (const [k, input] of usable.entries()) {
    const marker = input.role;
    const share = (f: number) => (k + f) / usable.length;
    let result: Awaited<ReturnType<typeof scoreMap>>;
    try {
      result = await scoreMap({
        store: modelStore,
        map: input.map,
        marker,
        covariates: cov,
        tissue,
        fieldOfView: fieldOfView(marker),
        signal,
        onStatus: (message) => status(message),
        onLoadProgress: (f) => progress.setProgress(share(f)),
      });
    } catch (error) {
      // One map with nothing to score must not discard the others; cancellation and real errors still stop the run.
      if (!(error instanceof NothingScoredError)) throw error;
      log.log(error.message, "warning");
      skipped.push({ input, reason: error.message });
      progress.setProgress(share(1));
      continue;
    }
    done.push(input);
    const { z, valid, mapping, scored, nifti } = result;
    levels[marker] = result.levels;
    clamped[marker] = result.counts.clamped;
    const { missingCovariate, unknownLevel } = result.counts;
    unscored[marker] = { missingCovariate, unknownLevel };
    anyUnscored ||= missingCovariate + unknownLevel > 0;
    anyClamped ||= Object.values(result.counts.clamped).some((n) => n > 0);
    for (const notice of result.notices) log.log(`${marker}: ${notice}`, "warning");
    const name = zmapFileName(marker);
    const { nx, ny, nz } = input.map.header;
    const values = new Float32Array(nx * ny * nz).fill(Number.NaN);
    for (let v = 0; v < mapping.length; v++) if (valid[v]) values[mapping[v]] = z[v];
    produced[marker] = {
      description: `${marker} z-map · ${scored.toLocaleString()} voxels`,
      file: new File([nifti as Uint8Array<ArrayBuffer>], name, { type: "application/gzip" }),
      views: displayCopies(z, valid, mapping, input.map, name),
      header: input.map.header,
      values,
      locate: voxelAtMm(input.map.header),
    };
    producedMasks[marker] = {
      description: `${marker} covariates out of range`,
      file: new File([result.outsideNifti as Uint8Array<ArrayBuffer>], outsideFileName(marker), { type: "application/gzip" }),
      viewable: false,
    };
    log.log(`${marker}: ${scored} voxels scored at ${levelsText(result.levels)}`, "info");
    progress.setProgress(share(1));
  }
  outputs = produced;
  masks = producedMasks;
  if (!done.length) throw new Error(skipped.at(-1)!.reason);
  const order = done.map((i) => i.role);
  renderResults(order);
  ($("outputSection") as HTMLDetailsElement).open = true;
  await showOutput(order[0]);
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  progress.end(`${done.length} z-map(s) ready in ${seconds} s`);
  const skippedNote = skipped.length ? ` · skipped ${skipped.map(({ input }) => input.role).join(", ")} (see log)` : "";
  const clampNote = anyClamped ? " · some covariates were outside the training range and clamped (see log and the out-of-range masks)" : "";
  const unscoredNote = anyUnscored ? " · some voxels could not be scored (see log)" : "";
  status(`${done.length} z-map(s) ready · ${seconds} s${unscoredNote}${clampNote}${skippedNote}`, skipped.length > 0);
  return {
    artifacts: [
      ...Object.values(outputs).map((o) => ({ role: "zmap", file: o.file })),
      ...Object.values(masks).map((o) => ({ role: "outside", file: o.file })),
    ],
    provenance: {
      method: "nm_pipeline-blr-apply",
      store: modelStore.label,
      family: modelStore.family,
      covariates: cov,
      tissue: Object.fromEntries(TISSUE_COVARIATES.map((t) => [t, tissueInput(t)?.file.name])),
      markers: order,
      // Site effects are not removed: scored at the store's own most common scanner and sequence.
      levels,
      clamped,
      unscored,
      skipped: skipped.map(({ input, reason }) => ({ file: input.file.name, marker: input.role, reason })),
    },
  };
}

/** One run at a time, from the UI or automation; the footer × cancels it. */
async function guardedRun(cov: Covariates, signal?: AbortSignal): Promise<RunResult> {
  if (running) throw new Error("A run is already in progress.");
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  running = controller;
  setBusy(true);
  progress.begin("Computing z-maps…", { cancellable: true });
  try {
    return await run(cov, controller.signal);
  } catch (error) {
    const aborted = (error as Error).name === "AbortError";
    progress.end(aborted ? "Cancelled" : "Failed", { success: false });
    status(aborted ? "Cancelled" : (error as Error).message, !aborted);
    throw error;
  } finally {
    signal?.removeEventListener("abort", abort);
    running = null;
    progress.setCancellable(false);
    setBusy(false);
  }
}

// --- Raw DWI + T1 ---------------------------------------------------------------------------
// The pipeline worker makes the UK Biobank-space maps, which then go through the maps mode's
// list and scoring as if the user had loaded them; the T1 in UK Biobank space becomes the
// background, so the z-maps over it show how well the registration went.

const rawMode = () => ($("modeRaw") as HTMLInputElement).checked;
let rawPicked: File[] = [];
let rawFiles: RawFiles | null = null;
const rawSettings = () => {
  const readout = Number(($("readoutTime") as HTMLInputElement).value);
  return {
    direction: ($("peDirection") as HTMLSelectElement).value,
    readout: Number.isFinite(readout) && readout > 0 ? readout : null,
    correction: ($("correction") as HTMLSelectElement).value as Correction,
  };
};
/** The threads the device reports: the default and the most the Threads box takes. */
function deviceThreads(): number {
  return Math.max(1, Math.floor(navigator.hardwareConcurrency || 1));
}
/** The Threads box as a budget, or null when it holds something else than 1 to deviceThreads(). */
function rawThreads(): number | null {
  const box = $("threads") as HTMLInputElement;
  // Malformed text in a number box ("1e", "-") reads as "", which would mean all threads.
  if (box.validity.badInput) return null;
  return parseThreads(box.value, deviceThreads());
}
function rawMissing(): string[] {
  return rawFiles ? missingForRun(rawFiles, rawSettings()) : ["the T1 and the DWI series"];
}

// The inactive panel is hidden and inert, so page drops, the shell's handoff and the example
// selector reach only the active mode's file input.
function showMode() {
  const raw = rawMode();
  $("rawMode").hidden = !raw;
  $("rawMode").inert = !raw;
  $("mapsMode").hidden = raw;
  $("mapsMode").inert = raw;
  $("threadsField").hidden = !raw;
  refreshActions();
}

/**
 * Add picked or dropped raw files to the ones already chosen (so anat/ and dwi/ can be picked in
 * turn), sort them, and fill the acquisition fields from a new series' sidecar.
 */
async function loadRaw(files: File[]) {
  if (running) throw new Error("Wait for the current run to finish, or cancel it.");
  const all = addRawFiles(rawPicked, files);
  const counts = new Map<File, number>();
  for (const file of all) if (/\.bval$/i.test(file.name)) counts.set(file, (await file.text()).trim().split(/\s+/).filter(Boolean).length);
  const sorted = sortRawFiles(all, counts);
  if (sorted.sidecar && sorted.sidecar !== rawFiles?.sidecar) {
    let sidecar: Record<string, unknown> | null = null;
    try {
      sidecar = JSON.parse(await sorted.sidecar.text());
    } catch {
      status(`${sorted.sidecar.name} is not valid JSON; enter the acquisition fields`, true);
    }
    const { direction, readout } = acquisitionFromSidecar(sidecar);
    if (direction !== null) ($("peDirection") as HTMLSelectElement).value = direction;
    if (readout !== null) ($("readoutTime") as HTMLInputElement).value = String(readout);
  }
  if (sorted.dwi !== rawFiles?.dwi || sorted.reverse !== rawFiles?.reverse) ($("correction") as HTMLSelectElement).value = defaultCorrection(sorted);
  rawPicked = all;
  rawFiles = sorted;
  const line = (label: string, file: File | null, extra = "") => `${label}: ${file ? file.name + extra : "—"}`;
  const volumes = sorted.bval ? ` (${counts.get(sorted.bval)} volumes)` : "";
  $("rawFileList").hidden = false;
  $("rawFileList").textContent = [
    line("T1", sorted.t1),
    line("DWI", sorted.dwi, volumes),
    line("Reverse phase-encoding", sorted.reverse),
    sorted.unused.length ? `Not used: ${sorted.unused.map((f) => f.name).join(", ")}` : "",
  ].filter(Boolean).join(" · ");
  $("rawDropZone").classList.add("has-files");
  $("clearRawButton").hidden = false;
  reportRawFiles();
  const missing = rawMissing();
  status(missing.length ? `Raw data loaded · still needed: ${missing.join("; ")}` : "Raw data loaded · enter age and sex, then compute");
  refreshActions();
}

/** Forget the raw files and the acquisition fields, which belong to the subject being replaced. */
function clearRaw() {
  if (running) return; // e.g. the status-bar Undo after a page drop, during a run
  rawPicked = [];
  rawFiles = null;
  ($("peDirection") as HTMLSelectElement).value = "";
  ($("readoutTime") as HTMLInputElement).value = "";
  $("rawFileList").hidden = true;
  $("rawFileList").textContent = "";
  $("rawDropZone").classList.remove("has-files");
  $("clearRawButton").hidden = true;
  refreshActions();
}

/** Tell the page drop which raw files are chosen now, so Undo restores them as they were. */
function reportRawFiles() {
  $("rawInput").dispatchEvent(new CustomEvent("nd-files", { bubbles: true, detail: { files: rawPicked } }));
}

/** Preprocess the raw data in the pipeline worker, load its maps, then score them as in the maps mode. */
async function guardedRaw(cov: Covariates): Promise<RunResult> {
  if (running) throw new Error("A run is already in progress.");
  const files = rawFiles;
  const missing = rawMissing();
  if (!files || missing.length) throw new Error(`Still needed: ${missing.join("; ")}`);
  const threads = rawThreads();
  if (threads === null) throw new Error(`Threads: enter a whole number from 1 to ${deviceThreads()}`);
  const settings = rawSettings();
  const controller = new AbortController();
  running = controller;
  setBusy(true);
  progress.begin("Preprocessing the raw data…", { cancellable: true });
  progress.startTimer();
  let maps: Record<string, Uint8Array>;
  try {
    await ensureStore(); // fail early, before the long run, if the store cannot open
    status("Loading the UK Biobank templates…");
    const templates = await loadTemplates(controller.signal);
    const bytes = async (file: File) => new Uint8Array(await file.arrayBuffer());
    const result = await runRawWorker({
      inputs: {
        t1: await bytes(files.t1!),
        dwi: await bytes(files.dwi!),
        bval: await files.bval!.text(),
        bvec: await files.bvec!.text(),
        phaseEncodingDirection: settings.direction,
        totalReadoutTime: settings.readout,
        correction: settings.correction,
        ...(settings.correction === "reverse" && files.reverse ? { reverseB0: await bytes(files.reverse), ...(files.reverseBval ? { reverseBval: await files.reverseBval.text() } : {}) } : {}),
      },
      templates,
      threads,
      signal: controller.signal,
      onStep: (label, fraction, seconds) => {
        progress.setProgress(fraction);
        if (seconds === undefined) status(`${label}…`);
        else log.log(`${label}: ${seconds.toFixed(0)} s`, "info");
      },
      onLog: (line) => log.log(line, "info"),
    });
    maps = result.maps;
    // Testing (?keepIntermediate): the UK Biobank-space maps and every intermediate in one zip.
    if (result.intermediate) {
      const entries: Record<string, Uint8Array> = {};
      for (const [name, value] of Object.entries(result.maps)) entries[`maps_UKB_${name}.nii`] = value;
      for (const [name, value] of Object.entries(result.intermediate)) {
        if (typeof value === "string") entries[`intermediate/${name}.mat`] = new TextEncoder().encode(value);
        else entries[`intermediate/${name}.nii`] = value;
      }
      entries["timings.json"] = new TextEncoder().encode(JSON.stringify(result.timings, null, 2));
      downloadBlob(new Blob([zipSync(entries, { level: 0 }) as Uint8Array<ArrayBuffer>]), "raw_intermediate.zip");
    }
    const total = Object.values(result.timings).reduce((a, b) => a + b, 0);
    log.log(`Preprocessing done in ${(total / 60).toFixed(1)} min`, "info");
  } catch (error) {
    const aborted = (error as Error).name === "AbortError";
    progress.end(aborted ? "Cancelled" : "Failed", { success: false });
    status(aborted ? "Cancelled" : (error as Error).message, !aborted);
    setBusy(false);
    throw error;
  } finally {
    // loadMaps and clearMaps refuse during a run; the controls stay disabled until scoring ends.
    running = null;
    progress.stopTimer();
    progress.setCancellable(false);
  }
  try {
    const file = (name: string) => new File([maps[name] as Uint8Array<ArrayBuffer>], `maps_UKB_${name}.nii`);
    clearMaps();
    await loadMaps([...MARKERS, ...TISSUE_COVARIATES].filter((name) => maps[name]).map(file));
    if (maps.t1) setBackground({ ...(await readBackground("maps_UKB_t1.nii", file("t1"))), file: file("t1") });
  } catch (error) {
    progress.end("Failed", { success: false });
    status(`The preprocessed maps did not load: ${(error as Error).message}`, true);
    setBusy(false);
    throw error;
  }
  return guardedRun(cov);
}

$("runButton").addEventListener("click", () => {
  const cov = uiCovariates();
  if (cov) void (rawMode() ? guardedRaw(cov) : guardedRun(cov)).catch(() => {});
});
for (const id of ["modeRaw", "modeMaps"]) $(id).addEventListener("change", showMode);
for (const id of ["peDirection", "readoutTime", "correction"]) $(id).addEventListener("input", refreshActions);
($("threads") as HTMLInputElement).max = String(deviceThreads());
($("threads") as HTMLInputElement).placeholder = `${deviceThreads()} (all)`;
// The box's own message, not the status line, so a fixed value leaves nothing stale behind.
$("threads").addEventListener("input", () => {
  const valid = rawThreads() !== null;
  $("threads").setAttribute("aria-invalid", String(!valid));
  $("threadsError").hidden = valid;
  $("threadsError").textContent = valid ? "" : `Enter a whole number from 1 to ${deviceThreads()}, or leave it empty for all.`;
  refreshActions();
});
$("rawInput").addEventListener("change", (event) => {
  const target = event.target as HTMLInputElement;
  const files = Array.from(target.files ?? []);
  target.value = "";
  if (files.length) void loadRaw(files).catch((error) => status((error as Error).message, true));
});
bindFileDrop($("rawDropZone"), (files) => {
  void files.then((f) => (f.length ? loadRaw(f) : undefined)).catch((error) => status((error as Error).message, true));
}, undefined, () => Boolean(running));
$("clearRawButton").addEventListener("click", () => {
  clearRaw();
  reportRawFiles();
});
// Raw files add up (data-appends). A whole-window drop replaces the subject:
// the shell fires nd-replace first, then change with the new files.
$("rawInput").addEventListener("nd-replace", clearRaw);
$("cancelButton").onclick = () => {
  exampleControl.cancel();
  running?.abort();
};
for (const id of ["age", "sex"]) $(id).addEventListener("input", refreshActions);
/** Use a store URL and show it in the Advanced settings. */
function useStoreUrl(url: string) {
  ($("storeUrl") as HTMLInputElement).value = url;
  $("storeInfo").hidden = true;
  setStoreSource(urlSource(url));
}

$("storeUrl").addEventListener("change", () => {
  const url = ($("storeUrl") as HTMLInputElement).value.trim();
  setStoreSource(url ? urlSource(url) : DEFAULT_STORE_URL ? urlSource(DEFAULT_STORE_URL) : null);
});
$("storeFolder").addEventListener("change", (event) => {
  const files = Array.from((event.target as HTMLInputElement).files ?? []);
  if (!files.length) return;
  setStoreSource({ kind: "directory", handle: filesDirectory(files) });
  ($("storeUrl") as HTMLInputElement).value = "";
  $("storeInfo").hidden = false;
  $("storeInfo").textContent = `${files[0].webkitRelativePath.split("/")[0]} · ${files.length} files`;
});
$("clearCacheButton").addEventListener("click", () => {
  void clearModelCache().then((cleared) => status(cleared ? "Cached models cleared" : "No cached models"));
});

// The map list appends (data-appends). A whole-window drop replaces the
// session: the shell fires nd-replace first, then change with the new files.
$("imageInput").addEventListener("nd-replace", clearMaps);
$("imageInput").addEventListener("change", (event) => {
  const target = event.target as HTMLInputElement;
  const files = Array.from(target.files ?? []);
  target.value = "";
  exampleControl.cancel();
  if (files.length) void loadMaps(files).catch((error) => status((error as Error).message, true));
});
$("backgroundInput").addEventListener("change", (event) => {
  const target = event.target as HTMLInputElement;
  const files = Array.from(target.files ?? []);
  target.value = "";
  if (files.length) void loadBackground(files).catch((error) => status((error as Error).message, true));
});
// No page-level target: a whole-window drop still goes to the maps.
bindFileDrop($("backgroundDrop"), (files) => {
  void files.then((f) => (f.length ? loadBackground(f) : undefined)).catch((error) => status((error as Error).message, true));
}, undefined, () => Boolean(running));
$("opacityFromZ").addEventListener("change", applyOverlayStyle);
$("zLimit").addEventListener("change", () => {
  const box = $("zLimit") as HTMLInputElement;
  const limit = parseZLimit(box.value);
  if (limit === null) {
    status(`The colour limit must be a |z| from ${Z_LIMIT_RANGE.min} to ${Z_LIMIT_RANGE.max}; kept ${zLimit}`, true);
    box.value = String(zLimit);
    return;
  }
  zLimit = limit;
  if (shownMarker && outputs[shownMarker]) void showOutput(shownMarker);
});
$("overlayOpacity").addEventListener("input", applyOverlayStyle);
$("clearBackgroundButton").addEventListener("click", () => {
  setBackground(null);
  void redisplay();
});
bindFileDrop($("dropZone"), (files) => {
  exampleControl.cancel();
  void files.then((f) => loadMaps(f)).catch((error) => status((error as Error).message, true));
}, document, () => Boolean(running));

const exampleControl = createExampleSelector({
  examples,
  // The maps panel only: its file input is the one "Load files…" and "Load folder…" open.
  scope: $("mapsMode"),
  onStatus: status,
  onLoad: async (_example, { fetchFiles, assertCurrent, signal }) => {
    const files = await fetchFiles();
    assertCurrent();
    clearMaps();
    const loaded = await loadMaps(files, signal);
    if (!loaded.some((i) => isMarker(i.role ?? ""))) throw new Error("The example has no usable maps");
  },
});
$("exampleControl").append(exampleControl);

registerAppAutomation({
  app: APP.id,
  operations: {
    zmap: async ({ inputs: given, parameters, signal }) => {
      const cov = parseCovariates(String(parameters.age ?? ""), String(parameters.sex ?? ""));
      if (!cov) throw new Error("zmap needs age (years, > 0) and sex (female or male)");
      if (running) throw new Error("A run is already in progress.");
      // storeUrl, else the store already chosen in the page (URL or folder), else the default.
      const url = typeof parameters.storeUrl === "string" && parameters.storeUrl ? parameters.storeUrl : null;
      if (url) {
        if (storeSource?.kind !== "url" || storeSource.url !== url) useStoreUrl(url);
      } else if (!storeSource) {
        throw new Error("zmap needs storeUrl until a default model store is published");
      }
      clearMaps();
      await loadMaps(given.maps as File[], signal);
      const unnamed = inputs.filter((i) => !i.role).map((i) => i.file.name);
      if (unnamed.length) throw new Error(`Cannot tell the marker or tissue of ${unnamed.join(", ")} from its name`);
      return guardedRun(cov, signal);
    },
  },
});

window.addEventListener("pagehide", () => {
  exampleControl.destroy();
  running?.abort();
});

void pruneOldCaches();
await viewer.attach().catch((error) => status(`Viewer unavailable: ${(error as Error).message}`, true));
applyOverlayStyle(); // the browser may restore the controls on reload
showMode();
