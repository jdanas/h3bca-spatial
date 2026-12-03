import { expect, test } from "bun:test";
import { barDomain } from "./app";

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
