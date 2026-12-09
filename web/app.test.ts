import { expect, test } from "bun:test";
import { barDomain } from "./model";

test("range bar agrees with the verdict", () => {
  // 05-like: 294 ± 12 against 280–300 → the ± line crosses the max edge (near a limit)
  const a = barDomain({ value: 294, u: 12, limit: { min: 280, max: 300 } }, 1);
  expect(a.err[1]).toBeGreaterThan(a.ok[1]);
  expect(a.dot).toBeGreaterThan(a.ok[0]);
  expect(a.dot).toBeLessThan(a.ok[1]);
  // 02-like: min only → permitted range runs to the right edge; value sits left of it (fail)
  const b = barDomain({ value: 507, u: 9, limit: { min: 750 } }, 1);
  expect(b.ok[1]).toBe(100);
  expect(b.err[1]).toBeLessThan(b.ok[0]);
  // everything stays on the axis
  for (const d of [a, b]) for (const x of [...d.ok, ...d.err, d.dot]) expect(x >= 0 && x <= 100).toBe(true);
  // k scales the line
  const c = barDomain({ value: 294, u: 12, limit: { min: 280, max: 300 } }, 2);
  expect(c.pct(294 + 24)).toBeCloseTo(c.err[1]);
});

import { coverage } from "./picker";

test("picker coverage: missing / thin / ok per check", () => {
  const ph = (name: string, ...tags: string[]) => ({ name, tags });
  const photos = [ph("b1", "board"), ph("b2", "board"), ...Array.from({ length: 15 }, (_, i) => ph(`w${i}`, "ceramic", "bar"))];
  const all = new Set(photos.map(p => p.name));
  const ids = ["01_wc", "03_flush", "05_bar"];
  const [c01, c03, c05] = coverage(photos, all, ids);
  expect(c01.level).toBe("ok");
  expect(c03.level).toBe("missing"); // no flush photos at all
  expect(c05.level).toBe("ok");
  // drop the chessboard → every check is missing; keep 3 WC photos → thin
  const few = new Set(["w0", "w1", "w2", "b1"]);
  const [d01] = coverage(photos, few, ids);
  expect(d01.level).toBe("thin");
  expect(coverage(photos, new Set(["w0", "w1"]), ids).every(c => c.level === "missing")).toBe(true);
});

import { stageOf } from "./upload";

test("progress: last stage in run.py's log", () => {
  expect(stageOf("")).toBeNull();
  expect(stageOf("== stage 1 reconstruction\n   75s\n== stage 2 chessboard scale\n")).toEqual({ step: 2, name: "chessboard scale" });
  expect(stageOf("== stage 3a detection (YOLOE): cached\n")).toEqual({ step: 3, name: "detection (YOLOE)" });
  expect(stageOf("== stage 5 rules + evidence\nresults: out/x")).toEqual({ step: 6, name: "rules + evidence" });
});
