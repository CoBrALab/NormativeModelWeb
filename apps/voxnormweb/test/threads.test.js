import assert from "node:assert/strict";
import test from "node:test";
import { MAX_THREADS } from "@neurodesk/shoreline";
import { describePlan, threadPlan } from "../src/raw/threads.js";

test("an isolated page spends the whole budget on every threaded tool, within each tool's limit", () => {
  assert.deepEqual(threadPlan({ threads: 22, isolated: true }), { synthstrip: 22, shoreline: MAX_THREADS, greedy: 22, fits: 22, denoise: 22, syn: 2 });
  assert.deepEqual(threadPlan({ threads: 4, isolated: true }), { synthstrip: 4, shoreline: 4, greedy: 4, fits: 4, denoise: 4, syn: 2 });
});

test("one thread runs every tool on one thread", () => {
  assert.deepEqual(threadPlan({ threads: 1, isolated: true }), { synthstrip: 1, shoreline: 1, greedy: 1, fits: 1, denoise: 1, syn: 1 });
});

test("without cross-origin isolation only the fits and the denoise slabs use the budget", () => {
  assert.deepEqual(threadPlan({ threads: 8, isolated: false }), { synthstrip: 1, shoreline: 1, greedy: 1, fits: 8, denoise: 8, syn: 2 });
});

test("a budget that is not a positive whole number counts as 1", () => {
  for (const threads of [0, -3, 2.5, Number.NaN, undefined]) assert.deepEqual(threadPlan({ threads, isolated: true }), threadPlan({ threads: 1, isolated: true }), String(threads));
});

test("the log line names each tool's share", () => {
  const line = describePlan(16, threadPlan({ threads: 16, isolated: true }), true);
  assert.match(line, /^Threads: 16: SynthStrip 16, shoreline 8, DTI\/NODDI fits 16, DenoiseImage slabs 16, greedy 16, SyN-SDC 2 kernels at once; N4, BET and PyHySCO use 1$/);
  assert.match(describePlan(4, threadPlan({ threads: 4, isolated: false }), false), /not cross-origin isolated/);
});
