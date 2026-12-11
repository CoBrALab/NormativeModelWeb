import type { AsyncReadable } from "zarrita";
import type { Grid, Marker, MarkerModel } from "../model.js";
import type { DirectoryLike } from "./directory-store.js";

export const FORMAT_VERSION: "0.3";

export type StoreSource =
  /** Served with HTTP Range requests; `fetch` defaults to the global fetch. */
  | { kind: "url"; url: string; fetch?: (request: Request) => Promise<Response> }
  | { kind: "directory"; handle: DirectoryLike }
  /** Any zarrita store, under its own label (the command line's local folder, tests). */
  | { kind: "store"; store: AsyncReadable; label: string };

export interface ModelStore {
  label: string;
  family: string;
  markers: readonly Marker[];
  grid: Grid;
  /** One marker's design and level totals; its voxel models are read block by block through blocks(). */
  loadMarker(marker: Marker, options?: { signal?: AbortSignal }): Promise<MarkerModel>;
}

export function openModelStore(source: StoreSource): Promise<ModelStore>;
