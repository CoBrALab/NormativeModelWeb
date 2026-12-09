// ModelStore: open an nmzarr store (format 0.3, nm_pipeline
// docs/nmzarr/reference/format.md) and stream one marker's voxel models, a
// block of inner chunks at a time, as typed arrays. Hides zarrita, sharding
// and codecs, consolidated metadata and where the bytes come from. Caching is
// the caller's: a URL source takes the fetch to use (the web app passes its
// persistent cache).
//
// A marker is never held whole: with D = 25, A_triu alone is ~790 MB for
// the UK Biobank grid.
import * as zarr from "zarrita";
import { MARKERS } from "../model.js";
import { checkDesign, checkSizes } from "./design.js";
import { directoryStore } from "./directory-store.js";

export const FORMAT_VERSION = "0.3";
const BLOCK_CHUNKS = 4;

// The arrays the kernel reads; gamma (a copy of part of hyp), the minmax
// arrays, be_cov_ranges, N and nlZ are never fetched. Every width is checked,
// so a store with another layout fails here instead of being read past each
// voxel's row.
const FIELDS = [
  { key: "hasModel", array: "has_model", dtype: "bool", width: () => 1 },
  { key: "covUsed", array: "cov_used", dtype: "bool", width: ({ nCov }) => nCov },
  { key: "nWeights", array: "n_weights", dtype: "int16", width: () => 1 },
  { key: "nVarWeights", array: "n_var_weights", dtype: "int16", width: () => 1 },
  { key: "m", array: "m", dtype: "float64", width: ({ D }) => D },
  { key: "aTriu", array: "A_triu", dtype: "float64", width: ({ D }) => (D * (D + 1)) / 2 },
  { key: "hyp", array: "hyp", dtype: "float64", width: ({ nHyp }) => nHyp },
  { key: "meanKnots", array: "mean_knots", dtype: "float64", width: ({ nCov, nKnots }) => nCov * nKnots },
  { key: "inscaler", array: "inscaler", dtype: "float64", width: ({ nCov }) => nCov * 4 },
  { key: "outscaler", array: "outscaler", dtype: "float64", width: () => 4 },
  { key: "beMap", array: "be_map", dtype: "int16", width: ({ nBe }) => nBe },
  { key: "covRanges", array: "cov_ranges", dtype: "float64", width: ({ nCov }) => nCov * 2 },
];


function baseStore(source) {
  switch (source.kind) {
    case "url": {
      const url = source.url.replace(/\/+$/, "");
      // Suffix ranges read a shard's index in one request (no HEAD first); the
      // store format requires hosts to support them.
      return { store: new zarr.FetchStore(url, { fetch: source.fetch, useSuffixRequest: true }), label: url };
    }
    case "directory":
      return { store: directoryStore(source.handle), label: source.handle.name };
    case "store":
      return { store: source.store, label: source.label };
  }
  throw new Error(`Unknown model store source ${JSON.stringify(source.kind)}`);
}

function bytesOf(data) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof zarr.BoolArray) return new Uint8Array(data.buffer);
  throw new Error("Unexpected boolean array encoding");
}

async function readRows(array, dtype, start, stop, signal) {
  const selection = [zarr.slice(start, stop), ...array.shape.slice(1).map(() => null)];
  const chunk = await zarr.get(array, selection, { signal });
  return dtype === "bool" ? bytesOf(chunk.data) : chunk.data;
}

export async function openModelStore(source) {
  const { store: raw, label } = baseStore(source);
  let store;
  try {
    store = await zarr.withConsolidatedMetadata(raw, { format: "v3" });
  } catch (error) {
    throw new Error(`${label} is not a readable model store (${error.message})`, { cause: error });
  }
  const root = await zarr.open.v3(zarr.root(store), { kind: "group" });
  const attrs = root.attrs;
  if (attrs.nmzarr_format_version !== FORMAT_VERSION) {
    throw new Error(`${label}: model store format ${String(attrs.nmzarr_format_version)} is not supported (expected ${FORMAT_VERSION})`);
  }
  const markers = attrs.markers.filter((m) => MARKERS.includes(m));
  const nVox = Number(attrs.n_vox);

  const [mask, affine, ijk] = await Promise.all(
    ["mask", "affine", "ijk"].map((name) => zarr.open.v3(root.resolve(name), { kind: "array" }).then((a) => zarr.get(a))),
  );
  const shape = mask.shape;
  if (shape.length !== 3) throw new Error(`${label}: mask must be 3-D`);
  const grid = {
    shape: [shape[0], shape[1], shape[2]],
    affine: Float64Array.from(affine.data),
    ijk: Int32Array.from(ijk.data),
    nVox,
  };
  if (grid.ijk.length !== 3 * nVox) throw new Error(`${label}: ijk does not hold ${nVox} voxels`);

  /**
   * One marker's models: its design (sizes, covariates, level columns), the
   * training rows of each level summed over its modelled voxels, and
   * blocks(), which reads the voxel models BLOCK_CHUNKS inner chunks at a time.
   */
  async function loadMarker(marker, options = {}) {
    if (!markers.includes(marker)) throw new Error(`${label} has no ${marker} models`);
    const group = await zarr.open.v3(root.resolve(marker), { kind: "group" });
    const groupAttrs = group.attrs;
    checkDesign(marker, groupAttrs);
    const d = groupAttrs.dims;
    const covariates = [...groupAttrs.covariates];
    const beLevelColumns = [...groupAttrs.be_level_columns];
    const dims = { D: d.D, nHyp: d.n_hyp, nKnots: d.n_knots, nCov: covariates.length, nBe: beLevelColumns.length };
    if (d.n_cov !== dims.nCov || d.n_be_levels !== dims.nBe) throw new Error(`${marker}: dims do not match its covariates and level columns`);
    checkSizes(marker, dims);

    const open = async (name, dtype, width) => {
      const array = await zarr.open.v3(group.resolve(name), { kind: "array" });
      if (array.dtype !== dtype) throw new Error(`${marker}/${name}: expected ${dtype}, found ${array.dtype}`);
      if (array.shape[0] !== nVox) throw new Error(`${marker}/${name}: expected ${nVox} rows`);
      const found = array.shape.slice(1).reduce((a, b) => a * b, 1);
      if (found !== width) throw new Error(`${marker}/${name}: expected ${width} values per voxel, found ${found}`);
      return array;
    };
    const arrays = await Promise.all(FIELDS.map(async (field) => ({ field, width: field.width(dims), array: await open(field.array, field.dtype, field.width(dims)) })));
    // has_model (~300 kB for UK Biobank) is read once and kept: the level
    // totals and every block use it.
    const hasModel = await readRows(arrays[0].array, "bool", 0, nVox, options.signal);
    const streamed = arrays.filter(({ field }) => field.key !== "hasModel");

    // Blocks of BLOCK_CHUNKS inner chunks (zarrita's `chunks` is the inner
    // chunk of a sharded array): 16,384 voxels, ~45 MB of parameters, for the
    // UK Biobank store. Whole shards (65,536) are ~30% faster but triple the
    // peak memory, which matters more in a browser tab. The smallest row chunk
    // of the streamed arrays sets the block, so no array is read in larger
    // pieces than it was written.
    const step = BLOCK_CHUNKS * Math.min(...streamed.map(({ array }) => array.chunks[0]));

    // Level totals for applyLevels: be_counts (~7 MB) summed over modelled voxels.
    const counts = await open("be_counts", "int32", dims.nBe);
    const levelTotals = new Float64Array(dims.nBe);
    for (let start = 0; start < nVox; start += step) {
      options.signal?.throwIfAborted();
      const stop = Math.min(start + step, nVox);
      const rows = await readRows(counts, "int32", start, stop, options.signal);
      for (let v = 0; v < stop - start; v++) if (hasModel[start + v]) for (let c = 0; c < dims.nBe; c++) levelTotals[c] += rows[v * dims.nBe + c];
    }

    /** The voxel models, BLOCK_CHUNKS inner chunks per block, in voxel order. */
    async function* blocks({ signal, onProgress } = {}) {
      for (let start = 0; start < nVox; start += step) {
        signal?.throwIfAborted();
        const stop = Math.min(start + step, nVox);
        const values = await Promise.all(streamed.map(({ field, array }) => readRows(array, field.dtype, start, stop, signal)));
        const block = { start, stop, hasModel: hasModel.subarray(start, stop) };
        streamed.forEach(({ field }, k) => (block[field.key] = values[k]));
        onProgress?.(stop / nVox);
        yield block;
      }
    }

    return {
      marker,
      nVox,
      ...dims,
      covariates,
      batchEffectDims: [...groupAttrs.batch_effect_dims],
      beLevelColumns,
      levelTotals,
      blocks,
    };
  }

  return { label, family: String(attrs.family), markers, grid, loadMarker };
}
