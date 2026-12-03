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

import { photoTags } from "./serve";

test("photo tags: confident, non-decoy groups only", () => {
  const t = photoTags({
    a: { masks: [{ group: "bar", conf: 0.5 }, { group: "bar", conf: 0.9 }, { group: "decoy", conf: 0.9 }, { group: "soap", conf: 0.1 }] },
    b: { masks: [] },
  }, 0.3);
  expect(t).toEqual({ a: ["bar"], b: [] });
  expect(photoTags({ a: { masks: [{ group: "soap", conf: 0.16 }] } }, 0.15)).toEqual({ a: ["soap"] }); // pipeline conf
});
