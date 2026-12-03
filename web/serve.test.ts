import { expect, test } from "bun:test";
import { inside } from "./serve";

test("only files inside the output dir are served", () => {
  expect(inside("/data/out", "results.json")).toBe("/data/out/results.json");
  expect(inside("/data/out", "evidence/01.png")).toBe("/data/out/evidence/01.png");
  expect(inside("/data/out", "../secret.txt")).toBeNull();
  expect(inside("/data/out", "evidence/../../secret.txt")).toBeNull();
  expect(inside("/data/out", "/etc/passwd")).toBeNull();
  expect(inside("/data/out", "")).toBeNull(); // the folder itself
  expect(inside("/data/out", "../out-other/x")).toBeNull(); // sibling with the same prefix
});
