import assert from "node:assert/strict";
import test from "node:test";
import { MAX_THREADS } from "@neurodesk/shoreline";
import { describePlan, threadPlan } from "../src/raw/threads.js";

const plan = (fields) => ({ synthstrip: 1, shoreline: 1, greedy: 1, denoise: 1, syn: 1, noddi: 1, ...fields });

test("an isolated page spends the whole budget on every threaded tool, within each tool's limit", () => {
  assert.deepEqual(threadPlan({ threads: 22, isolated: true }), plan({ budget: 22, isolated: true, synthstrip: 22, shoreline: MAX_THREADS, greedy: 8, denoise: 22, syn: 2, noddi: 22 }));
  assert.deepEqual(threadPlan({ threads: 4, isolated: true }), plan({ budget: 4, isolated: true, synthstrip: 4, shoreline: 4, greedy: 4, denoise: 4, syn: 2, noddi: 4 }));
});

test("one thread runs every tool on one thread", () => {
  assert.deepEqual(threadPlan({ threads: 1, isolated: true }), plan({ budget: 1, isolated: true }));
});

test("without cross-origin isolation only the NODDI workers, plain workers, use the budget", () => {
  assert.deepEqual(threadPlan({ threads: 8, isolated: false }), plan({ budget: 8, isolated: false, noddi: 8 }));
});

test("a budget that is not a positive whole number counts as 1", () => {
  for (const threads of [0, -3, 2.5, Number.NaN, undefined]) assert.deepEqual(threadPlan({ threads, isolated: true }), threadPlan({ threads: 1, isolated: true }), String(threads));
});

test("the log line names each tool's share and the budget actually used", () => {
  assert.equal(describePlan(threadPlan({ threads: 16, isolated: true })),
    "Threads: 16: SynthStrip 16, DenoiseImage slabs 16, SyN-SDC 2 kernels at once, shoreline 8, NODDI fit workers 16, greedy 8; N4, BET, PyHySCO and the DTI fit use 1");
  assert.match(describePlan(threadPlan({ threads: 0, isolated: true })), /^Threads: 1: /);
  assert.match(describePlan(threadPlan({ threads: 4, isolated: false })), /^Threads: 4 \(the page is not cross-origin isolated/);
});
