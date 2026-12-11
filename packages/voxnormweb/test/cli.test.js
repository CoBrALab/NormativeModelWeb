// The command line as a user runs it: a generated store and maps in, z-map
// files out, compared with the float64 kernel. The last test repeats the
// whole-brain check of end-to-end.test.js through the command line; it needs
// local data (NMZARR_STORE and VOXNORMWEB_E2E_DIR) and skips without it.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { gunzipSync } from "fflate";
import { sexLevel } from "../src/model.js";
import { applyLevels } from "../src/model-store/design.js";
import { zmapCpu } from "../src/predictor/kernel.js";
import { gridMapping, loadSubjectMap } from "../src/subject-image/index.js";
import { syntheticMap, syntheticModel, syntheticParams, syntheticTissue, writeSyntheticStore } from "../src/synthetic-store.js";
import { referenceSessions } from "./reference-sessions.js";

const BIN = new URL("../bin/voxnormweb.js", import.meta.url).pathname;
const model = syntheticModel({ markers: ["FA", "MD", "OD"] });
const grid = { ...model, affine: Float64Array.from(model.affine) };
const tissue = syntheticTissue(model);

/** Run the command line; resolves with { code, stdout, stderr } whatever the exit code. */
async function cli(args, options = {}) {
  try {
    const { stdout, stderr } = await promisify(execFile)(process.execPath, [BIN, ...args], options);
    return { code: 0, stdout, stderr };
  } catch (error) {
    return { code: error.code, stdout: error.stdout, stderr: error.stderr };
  }
}

let folder;
/** The tissue maps' options. */
let T;
test.before(async () => {
  folder = await mkdtemp(join(tmpdir(), "voxnormweb-cli-"));
  await writeSyntheticStore(join(folder, "store"), model);
  await writeFile(join(folder, "sub-01_FA.nii"), syntheticMap(model, "FA", 11, "ras").bytes);
  await writeFile(join(folder, "sub-01_MD.nii"), syntheticMap(model, "MD", 12, "minc").bytes);
  await writeFile(join(folder, "subject.nii"), syntheticMap(model, "MD", 12, "las").bytes);
  await writeFile(join(folder, "subject-b.nii"), syntheticMap(model, "OD", 13, "ras").bytes);
  await writeFile(join(folder, "sub-01_probCSF.nii"), tissue.probCSF.bytes);
  await writeFile(join(folder, "sub-01_probWM.nii"), syntheticTissue(model, 23, "minc").probWM.bytes);
  T = ["--prob-csf", join(folder, "sub-01_probCSF.nii"), "--prob-wm", join(folder, "sub-01_probWM.nii")];
  // A store whose MD models were fitted with another warp: refused only when MD is read, after FA is scored.
  await writeSyntheticStore(join(folder, "store-bad-md"), model);
  const root = JSON.parse(await readFile(join(folder, "store-bad-md", "zarr.json"), "utf8"));
  root.consolidated_metadata.metadata.MD.attributes.regression.warp_name = "warpboxcox";
  await writeFile(join(folder, "store-bad-md", "zarr.json"), JSON.stringify(root));
});
test.after(() => rm(folder, { recursive: true, force: true }));

/** Every voxel of a written z-map against the float64 kernel: z (as float32) where scored, 0 elsewhere. */
async function assertMatchesKernel(path, marker, seed, layout, covariates) {
  const written = await loadSubjectMap(path, await readFile(path));
  const { y } = syntheticMap(model, marker, seed, layout);
  const params = syntheticParams(model, marker);
  const levels = applyLevels(params.beLevelColumns, params.levelTotals, sexLevel(covariates.sex));
  const expected = await zmapCpu(params, { age: covariates.age, levels, tissue: { probCSF: tissue.probCSF.p, probWM: tissue.probWM.p } }, y);
  const mapping = gridMapping(written, grid);
  let scored = 0;
  for (let v = 0; v < model.nVox; v++) {
    assert.equal(written.data[mapping[v]], expected.valid[v] ? Math.fround(expected.z[v]) : 0, `voxel ${v}`);
    scored += expected.valid[v];
  }
  assert.equal(written.data.filter((value) => value !== 0).length, scored, "nothing written off the modelled grid");
  return scored;
}

test("scores each map against its marker's models and writes the web app's z-maps", async () => {
  const out = join(folder, "out-both");
  const result = await cli(["--store", join(folder, "store"), "--age", "66", "--sex", "female", ...T, "-o", out, join(folder, "sub-01_FA.nii"), join(folder, "sub-01_MD.nii")]);
  assert.equal(result.code, 0, result.stderr);
  assert.deepEqual(result.stdout.trim().split("\n"), [join(out, "FA_zscore.nii.gz"), join(out, "MD_zscore.nii.gz")]);
  const covariates = { age: 66, sex: "female" };
  const fa = await assertMatchesKernel(join(out, "FA_zscore.nii.gz"), "FA", 11, "ras", covariates);
  await assertMatchesKernel(join(out, "MD_zscore.nii.gz"), "MD", 12, "minc", covariates);
  assert.match(result.stderr, new RegExp(`^FA: ${fa} voxels scored at Sex=0, Scanner=cheadle, Sequence=UKB$`, "m"));
  assert.match(result.stderr, /^FA: CSF probability outside the training range at [\d,]+ voxels; scored at the range's nearest end$/m);
  assert.doesNotMatch(result.stderr, /Age .* outside/);
  for (const marker of ["FA", "MD"]) {
    const bytes = gunzipSync(await readFile(join(out, `${marker}_outside_range.nii.gz`)));
    assert.equal(new DataView(bytes.buffer, bytes.byteOffset).getInt16(70, true), 2, "uint8");
    const outside = await loadSubjectMap("mask", bytes);
    assert.ok(outside.data.some((code) => code === 2 || code === 6) && outside.data.every((code) => [0, 2, 4, 6].includes(code)));
  }
});

test("a map whose name gives no marker is scored with --marker, which takes the file-name aliases too", async () => {
  const out = join(folder, "out-marker");
  const result = await cli(["--store", join(folder, "store"), "--age", "71.5", "--sex", "male", ...T, "-o", out, "--marker", "subject.nii=md", "--marker", "subject-b.nii=ODI", join(folder, "subject.nii"), join(folder, "subject-b.nii")]);
  assert.equal(result.code, 0, result.stderr);
  await assertMatchesKernel(join(out, "MD_zscore.nii.gz"), "MD", 12, "las", { age: 71.5, sex: "male" });
  await assertMatchesKernel(join(out, "OD_zscore.nii.gz"), "OD", 13, "ras", { age: 71.5, sex: "male" });
});

test("an age outside the training range is scored at its nearest end, with a warning", async () => {
  const out = join(folder, "out-young");
  const result = await cli(["--store", join(folder, "store"), "--age", "30", "--sex", "female", ...T, "-o", out, join(folder, "sub-01_FA.nii")]);
  assert.equal(result.code, 0, result.stderr);
  assert.match(result.stderr, /^FA: Age 30 is outside the training range at [\d,]+ voxels; scored at the range's nearest end$/m);
  await assertMatchesKernel(join(out, "FA_zscore.nii.gz"), "FA", 11, "ras", { age: 30, sex: "female" });
});

test("existing z-maps are not overwritten", async () => {
  const out = join(folder, "out-again");
  const args = ["--store", join(folder, "store"), "--age", "66", "--sex", "female", ...T, "-o", out, join(folder, "sub-01_FA.nii")];
  assert.equal((await cli(args)).code, 0);
  const again = await cli(args);
  assert.equal(again.code, 1);
  assert.match(again.stderr, /Not overwriting .*FA_zscore\.nii\.gz/);
});

test("a map that fails while scoring leaves nothing behind, not even the maps scored before it", async () => {
  const out = join(folder, "out-partial", "nested");
  const result = await cli(["--store", join(folder, "store-bad-md"), "--age", "66", "--sex", "female", ...T, "-o", out, join(folder, "sub-01_FA.nii"), join(folder, "sub-01_MD.nii")]);
  assert.equal(result.code, 1);
  assert.match(result.stderr, /^FA: \d+ voxels scored at /m, "FA was scored");
  assert.match(result.stderr, /MD: unsupported model design \(regression\.warp_name is "warpboxcox"/);
  assert.equal(result.stdout, "");
  assert.ok(!existsSync(join(folder, "out-partial")), "no z-map and no folder left");
});

test("a path that appears at write time is not overwritten, and the run's other z-maps are removed", async () => {
  const out = join(folder, "out-link");
  await mkdir(out);
  // A dangling link passes the existence check before scoring; the exclusive write still refuses it.
  await symlink(join(folder, "elsewhere.nii.gz"), join(out, "MD_zscore.nii.gz"));
  const result = await cli(["--store", join(folder, "store"), "--age", "66", "--sex", "female", ...T, "-o", out, join(folder, "sub-01_FA.nii"), join(folder, "sub-01_MD.nii")]);
  assert.equal(result.code, 1);
  assert.match(result.stderr, /Not overwriting .*MD_zscore\.nii\.gz/);
  assert.deepEqual(await readdir(out), ["MD_zscore.nii.gz"], "FA's z-map removed, the link left alone");
  assert.ok(!existsSync(join(folder, "elsewhere.nii.gz")), "nothing written through the link");
});

test("bad input fails before anything is written, and says why", async () => {
  const store = join(folder, "store");
  const fa = join(folder, "sub-01_FA.nii");
  const offGrid = join(folder, "sub-02_FA.nii");
  const { bytes } = syntheticMap(syntheticModel({ shape: [10, 14, 12], markers: ["FA"] }), "FA");
  await writeFile(offGrid, bytes);
  const out = join(folder, "out-bad");
  // Usage errors exit with 2, errors found in the inputs with 1.
  for (const [code, args, message] of [
    [2, ["--age", "66", "--sex", "female", ...T, fa], /--store/],
    [2, ["--store", store, "--sex", "female", ...T, fa], /--age .* --sex/],
    [2, ["--store", store, "--age", "66", "--sex", "F", ...T, fa], /--age .* --sex/],
    [2, ["--store", store, "--age", "66,5", "--sex", "female", ...T, fa], /--age .* --sex/],
    [2, ["--store", store, "--age", "72y", "--sex", "female", ...T, fa], /--age .* --sex/],
    [2, ["--store", store, "--age", "0x42", "--sex", "female", ...T, fa], /--age .* --sex/],
    [2, ["--store", store, "--age", "66", "--age", "70", "--sex", "female", ...T, fa], /--age is given 2 times/],
    [2, ["--store", store, "--store", store, "--age", "66", "--sex", "female", ...T, fa], /--store is given 2 times/],
    [2, ["--store", store, "--age", "66", "--sex", "female", ...T], /Give at least one map/],
    [2, ["--store", store, "--age", "66", "--sex", "female", ...T, "--marker", "FA", fa], /expected FILE=MARKER/],
    [2, ["--store", store, "--age", "66", "--sex", "female", ...T, "--unknown", fa], /Unknown option '--unknown'/],
    [1, ["--store", join(folder, "nowhere"), "--age", "66", "--sex", "female", ...T, fa], /not a folder/],
    [1, ["--store", folder, "--age", "66", "--sex", "female", ...T, fa], /is not a readable model store/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, join(folder, "subject.nii")], /names no single marker; add --marker subject\.nii=/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, join(folder, "sub-01_space-FA_label-WM_probseg.nii")], /names no single marker; add --marker sub-01_space-FA_label-WM_probseg\.nii=/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, "--marker", "subject.nii=XY", join(folder, "subject.nii")], /XY is not a marker/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, "--marker", "other.nii=FA", fa], /--marker other\.nii: no such map/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, fa, offGrid], /Two maps for FA/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, "--marker", "subject.nii=NDI", join(folder, "subject.nii")], /the store has no ICVF models/],
    [1, ["--store", store, "--age", "66", "--sex", "female", ...T, offGrid], /sub-02_FA\.nii: not on the 12×14×12 template grid/],
  ]) {
    const result = await cli([...args, "-o", out]);
    assert.equal(result.code, code, `${args.join(" ")} should exit with ${code}`);
    assert.match(result.stderr, message, args.join(" "));
    assert.equal(result.stdout, "");
    assert.ok(!existsSync(out), "nothing written");
  }
});

test("ISOVF is scored only inside the FA map's field of view, and needs that map", async () => {
  const all = syntheticModel();
  const dir = join(folder, "fov");
  await mkdir(dir);
  await writeSyntheticStore(join(dir, "store"), all);
  const fa = syntheticMap(all, "FA", 11, "ras");
  const isovf = syntheticMap(all, "ISOVF", 14, "ras");
  // FA is 0 or not a number outside the field of view: blank every third
  // voxel of it, alternately.
  const dataStart = fa.bytes.length - 4 * all.shape[0] * all.shape[1] * all.shape[2];
  const view = new DataView(fa.bytes.buffer, fa.bytes.byteOffset);
  for (let at = dataStart, k = 0; at < fa.bytes.length; at += 12, k++) view.setFloat32(at, k % 2 ? Number.NaN : 0, true);
  await writeFile(join(dir, "FA.nii"), fa.bytes);
  await writeFile(join(dir, "ISOVF.nii"), isovf.bytes);
  const maps = syntheticTissue(all);
  for (const name of ["probCSF", "probWM"]) await writeFile(join(dir, `${name}.nii`), maps[name].bytes);
  const args = ["--store", join(dir, "store"), "--age", "66", "--sex", "female", "--prob-csf", join(dir, "probCSF.nii"), "--prob-wm", join(dir, "probWM.nii")];

  const alone = await cli([...args, "-o", join(dir, "alone"), join(dir, "ISOVF.nii")]);
  assert.equal(alone.code, 1);
  assert.match(alone.stderr, /ISOVF needs the FA map of the same session too/);
  assert.ok(!existsSync(join(dir, "alone")));

  const both = await cli([...args, "-o", join(dir, "both"), join(dir, "ISOVF.nii"), join(dir, "FA.nii")]);
  assert.equal(both.code, 0, both.stderr);
  const z = await loadSubjectMap("z", await readFile(join(dir, "both", "ISOVF_zscore.nii.gz")));
  const faMap = await loadSubjectMap("fa", fa.bytes);
  const unmasked = await loadSubjectMap("isovf", isovf.bytes);
  const masked = { zero: 0, nan: 0 };
  for (let i = 0; i < z.data.length; i++) {
    const inside = faMap.data[i];
    if (inside !== 0 && Number.isFinite(inside)) continue;
    assert.equal(z.data[i], 0, `voxel ${i} is outside the field of view`);
    if (unmasked.data[i] !== 0) masked[inside === 0 ? "zero" : "nan"]++;
  }
  assert.ok(masked.zero > 0 && masked.nan > 0, `ISOVF values masked where FA is 0 and where it is not a number: ${JSON.stringify(masked)}`);
  assert.ok(z.data.some((value) => value !== 0), "voxels inside it are scored");
});

test("skipped voxels are reported, and a run that scores none fails", async () => {
  const fa = join(folder, "sub-01_FA.nii");
  const base = ["--store", join(folder, "store"), "--age", "66", "--sex", "female"];
  const some = await cli([...base, ...T, "-o", join(folder, "out-notice"), fa]);
  assert.match(some.stderr, /^FA: [\d,]+ voxels not scored: the CSF or WM probability there is −1e-6 or less, or not a number, so its log is undefined$/m);

  const blank = join(folder, "blank_probCSF.nii");
  const bytes = Uint8Array.from(tissue.probCSF.bytes);
  const dataStart = bytes.length - 4 * model.shape[0] * model.shape[1] * model.shape[2];
  const view = new DataView(bytes.buffer);
  for (let at = dataStart; at < bytes.length; at += 4) view.setFloat32(at, Number.NaN, true);
  await writeFile(blank, bytes);
  const out = join(folder, "out-none");
  const none = await cli([...base, "--prob-csf", blank, "--prob-wm", join(folder, "sub-01_probWM.nii"), "-o", out, fa]);
  assert.equal(none.code, 1);
  assert.match(none.stderr, /FA: no voxel could be scored \([\d,]+ voxels not scored/);
  assert.ok(!existsSync(out), "nothing written");
});

test("help and self-check", async () => {
  for (const args of [["--help"], []]) {
    const help = await cli(args);
    assert.equal(help.code, 0);
    assert.match(help.stdout, /^Usage: voxnormweb --store STORE/);
  }
  const check = await cli(["self-check"]);
  assert.equal(check.code, 0, check.stderr);
  const report = JSON.parse(check.stdout);
  assert.equal(report.ok, true);
  assert.ok(report.scored > 0);
  assert.equal((await cli(["self-check", "--age", "66"])).code, 2);
});

if (process.env.NORMATIVE_E2E_DIR && !process.env.VOXNORMWEB_E2E_DIR) {
  throw new Error("NORMATIVE_E2E_DIR was renamed to VOXNORMWEB_E2E_DIR; update your environment.");
}

const STORE = process.env.NMZARR_STORE;
const DIR = process.env.VOXNORMWEB_E2E_DIR;
test("whole brain through the command line matches nm_pipeline's apply-ukb z-maps", { skip: STORE && DIR ? false : "set NMZARR_STORE and VOXNORMWEB_E2E_DIR", timeout: 900000 }, async () => {
  const [session] = referenceSessions(DIR);
  assert.ok(session, `no finished session in ${DIR}`);
  const out = join(folder, "out-real");
  const inputs = await session.writeInputs(join(folder, "real-inputs"));
  const result = await cli(["--store", STORE, "--age", session.ageText, "--sex", session.sex, "--prob-csf", inputs.probCSF, "--prob-wm", inputs.probWM, "-o", out, ...session.scored.map((marker) => inputs[marker])]);
  assert.equal(result.code, 0, result.stderr);
  for (const marker of session.markers) {
    const got = await loadSubjectMap("out", await readFile(join(out, `${marker}_zscore.nii.gz`)));
    const { worst, mismatched, scored } = await session.compare(marker, got);
    assert.equal(mismatched, 0, `${marker}: voxels scored by one side only`);
    assert.ok(scored > 200000, `${marker}: only ${scored} voxels scored`);
    assert.ok(worst < 1e-5, `${marker}: max |Δz| ${worst}`);
  }
});
