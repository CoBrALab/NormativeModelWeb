// ModelStore on a generated store: reading, and the design and layout checks.
// Needs no data.
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { openModelStore } from "../src/model-store/index.js";
import { folderDirectory } from "../src/node.js";
import { readdir } from "node:fs/promises";
import { CHUNK_VOXELS, SHARD_VOXELS, SYNTHETIC_FAMILY, SYNTHETIC_LEVEL_COLUMNS, syntheticModel, syntheticParams, writeSyntheticStore } from "../src/synthetic-store.js";

const model = syntheticModel();

async function withStore(edit, run, options) {
  const dir = await mkdtemp(join(tmpdir(), "nmzarr-"));
  try {
    await writeSyntheticStore(dir, model, options);
    if (edit) await edit(dir);
    return await run(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

async function editJson(path, change) {
  const doc = JSON.parse(await readFile(path, "utf8"));
  change(doc);
  await writeFile(path, JSON.stringify(doc));
}

const FIELDS = ["hasModel", "covUsed", "nWeights", "nVarWeights", "m", "aTriu", "hyp", "meanKnots", "inscaler", "outscaler", "beMap", "covRanges"];

test("a generated store opens and streams its parameters exactly, in blocks of four inner chunks", () =>
  withStore(null, async (dir) => {
    const store = await openModelStore({ kind: "directory", handle: folderDirectory(dir) });
    assert.equal(store.family, SYNTHETIC_FAMILY);
    assert.deepEqual(store.grid.shape, model.shape);
    assert.equal(store.grid.nVox, model.nVox);
    const marker = await store.loadMarker("ICVF");
    assert.deepEqual(marker.beLevelColumns, SYNTHETIC_LEVEL_COLUMNS);
    assert.deepEqual(marker.batchEffectDims, ["Sex", "Scanner", "Sequence"]);
    assert.deepEqual(marker.covariates, ["Age", "probCSF", "probWM"]);
    assert.deepEqual([marker.D, marker.nHyp, marker.nCov, marker.nKnots], [25, 7, 3, 10]);
    assert.deepEqual(marker.levelTotals, syntheticParams(model, "ICVF").levelTotals);
    const fractions = [];
    const blocks = [];
    for await (const block of marker.blocks({ onProgress: (f) => fractions.push(f) })) blocks.push(block);
    const step = 4 * CHUNK_VOXELS;
    assert.equal(blocks.length, Math.ceil(model.nVox / step));
    assert.deepEqual(blocks.map((b) => b.start), blocks.map((_, k) => k * step));
    assert.equal(fractions.at(-1), 1);
    for (const key of FIELDS) {
      const expected = model.params.ICVF[key];
      const width = expected.length / model.nVox;
      for (const block of blocks) {
        assert.deepEqual(block[key], expected.subarray(block.start * width, block.stop * width), `${key} at ${block.start}`);
      }
    }
  }));

test("blocks follow the streamed arrays' chunks, not has_model's", () =>
  withStore(null, async (dir) => {
    const store = await openModelStore({ kind: "directory", handle: folderDirectory(dir) });
    const marker = await store.loadMarker("ICVF");
    const blocks = [];
    for await (const block of marker.blocks()) blocks.push(block);
    assert.ok(model.nVox > 4 * CHUNK_VOXELS, "the store needs more than one block");
    assert.equal(blocks.length, Math.ceil(model.nVox / (4 * CHUNK_VOXELS)));
    assert.deepEqual(blocks.map((b) => b.start), blocks.map((_, k) => k * 4 * CHUNK_VOXELS));
    assert.deepEqual(blocks.at(-1).hasModel, model.params.ICVF.hasModel.subarray(blocks.at(-1).start));
  }, { whole: ["has_model"] }));

test("the generated store is sharded and compressed like the real store", () =>
  withStore(null, async (dir) => {
    const root = JSON.parse(await readFile(join(dir, "zarr.json"), "utf8"));
    const meta = root.consolidated_metadata.metadata["FA/A_triu"];
    const sharding = meta.codecs[0];
    assert.equal(sharding.name, "sharding_indexed");
    assert.deepEqual(sharding.configuration.codecs.map((c) => c.name), ["bytes", "blosc"]);
    assert.deepEqual(sharding.configuration.index_codecs.map((c) => c.name), ["bytes", "crc32c"]);
    const shards = await readdir(join(dir, "FA", "A_triu", "c"));
    assert.equal(shards.length, Math.ceil(model.nVox / SHARD_VOXELS));
    assert.ok(model.nVox % SHARD_VOXELS !== 0, "the last shard is partial");
  }));

for (const [label, change, message] of [
  ["another warp", (attrs) => (attrs.regression.warp_name = "warpaffine"), /regression.warp_name is "warpaffine"/],
  ["an unknown covariate", (attrs) => (attrs.covariates = ["Age", "probGM"]), /covariates are \["Age","probGM"\]/],
  ["Age not first", (attrs) => (attrs.covariates = ["probCSF", "Age", "probWM"]), /expected Age first/],
  ["no Sex batch effect", (attrs) => (attrs.batch_effect_dims = ["Scanner", "Sequence"]), /expected Sex among them/],
  ["a linear term in the basis", (attrs) => (attrs.basis_mean.part.include_linear = true), /basis_mean.include_linear/],
  ["a transferred model", (attrs) => (attrs.regression_state.transfered = true), /regression_state.transfered is true/],
  ["batch-effect slopes", (attrs) => (attrs.regression.fixed_effect_slope = true), /regression.fixed_effect_slope is true/],
]) {
  test(`a marker fitted with ${label} is refused`, () =>
    withStore(
      (dir) => editJson(join(dir, "zarr.json"), (root) => change(root.consolidated_metadata.metadata.FA.attributes)),
      async (dir) => {
        const store = await openModelStore({ kind: "directory", handle: folderDirectory(dir) });
        await assert.rejects(store.loadMarker("FA"), message);
        await store.loadMarker("MD");
      },
    ));
}

test("optional options may be absent (PCNtoolkit's default), required ones may not", () =>
  withStore(
    (dir) => editJson(join(dir, "zarr.json"), (root) => {
      const fa = root.consolidated_metadata.metadata.FA.attributes;
      delete fa.y_transform;
      delete fa.regression.fixed_effect_var;
      delete fa.regression_state;
      delete root.consolidated_metadata.metadata.MD.attributes.regression.warp_name;
    }),
    async (dir) => {
      const store = await openModelStore({ kind: "directory", handle: folderDirectory(dir) });
      await store.loadMarker("FA");
      await assert.rejects(store.loadMarker("MD"), /regression.warp_name is missing, expected "warpsinharcsinh"/);
    },
  ));

test("a store of another format version is refused", () =>
  withStore(
    (dir) => editJson(join(dir, "zarr.json"), (root) => (root.attributes.nmzarr_format_version = "0.1")),
    async (dir) => {
      await assert.rejects(openModelStore({ kind: "directory", handle: folderDirectory(dir) }), /model store format 0.1 is not supported \(expected 0.3\)/);
    },
  ));

test("an array with the wrong width per voxel is refused", () =>
  withStore(
    (dir) => editJson(join(dir, "zarr.json"), (root) => (root.consolidated_metadata.metadata["FA/be_map"].shape[1] = 3)),
    async (dir) => {
      const store = await openModelStore({ kind: "directory", handle: folderDirectory(dir) });
      await assert.rejects(store.loadMarker("FA"), /FA\/be_map: expected 6 values per voxel, found 3/);
    },
  ));

test("a level column without its effect or level, or sizes the kernel cannot hold, are refused", () =>
  withStore(
    (dir) => editJson(join(dir, "zarr.json"), (root) => {
      const meta = root.consolidated_metadata.metadata;
      meta.FA.attributes.be_level_columns[3] = "Sequence";
      meta.ICVF.attributes.be_level_columns[3] = "Sequence=";
      meta.ISOVF.attributes.be_level_columns[3] = "=UKB";
      meta.MD.attributes.dims.n_knots = 7;
      meta.OD.attributes.dims.n_hyp = 6;
    }),
    async (dir) => {
      const store = await openModelStore({ kind: "directory", handle: folderDirectory(dir) });
      await assert.rejects(store.loadMarker("FA"), /level column Sequence is not effect=level/);
      await assert.rejects(store.loadMarker("ICVF"), /level column Sequence= is not effect=level/);
      await assert.rejects(store.loadMarker("ISOVF"), /level column =UKB is not effect=level/);
      await assert.rejects(store.loadMarker("MD"), /MD: unsupported model sizes \(n_knots is 7, expected at least 8\)/);
      await assert.rejects(store.loadMarker("OD"), /OD: unsupported model sizes \(n_hyp is 6, expected at least 7 for 3 covariates\)/);
    },
  ));
