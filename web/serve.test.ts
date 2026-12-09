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

import { photoName, setKeys, uploadSettings } from "./serve";

test("uploaded names: photos only, no folders, safe characters", () => {
  expect(photoName("IMG_1.JPG")).toBe("IMG_1.JPG");
  expect(photoName("trip/../../etc/a b.jpeg")).toBe("a_b.jpeg");
  expect(photoName("C:\\x\\y.png")).toBe("y.png");
  expect(photoName("__MACOSX/._IMG_1.jpg")).toBeNull(); // macOS resource fork
  expect(photoName("notes.txt")).toBeNull(); // COLMAP would try to read it
  expect(photoName("IMG_1.heic")).toBeNull();
});

test("dataset.toml keys are replaced, sigma keys untouched", async () => {
  const toml = await Bun.file(`${import.meta.dir}/../config/dataset.toml`).text();
  const t = setKeys(toml, { dir: "/r/images", inner_corners: [6, 9], square_mm: 25, board_top_above_floor_mm: 5, lid: "raised" });
  const p = Bun.TOML.parse(t) as any;
  expect(p.images.dir).toBe("/r/images");
  expect(p.chessboard.inner_corners).toEqual([6, 9]);
  expect(p.chessboard.square_mm).toBe(25);
  expect(p.chessboard.square_mm_sigma).toBe(0.3);
  expect(p.chessboard.board_top_above_floor_mm).toBe(5);
  expect(p.chessboard.board_top_above_floor_sigma_mm).toBe(10);
  expect(p.elements.lid).toBe("raised");
  expect(p.elements.bar_radius_mm).toBe(16);
  expect(() => setKeys(toml, { nope: 1 })).toThrow();
});

test("upload settings are validated", () => {
  const f = (o: Record<string, string>) => { const d = new FormData(); for (const [k, v] of Object.entries(o)) d.set(k, v); return d; };
  const ok = { cols: "3", rows: "7", square_mm: "19.6", board_top_mm: "40", lid: "closed" };
  expect(uploadSettings(f(ok))).toEqual({ inner_corners: [3, 7], square_mm: 19.6, board_top_above_floor_mm: 40, lid: "closed" });
  for (const bad of [{ cols: "3.5" }, { rows: "1" }, { square_mm: "0" }, { square_mm: "abc" }, { board_top_mm: "-1" }, { lid: "x\nevil = 1" }])
    expect("error" in uploadSettings(f({ ...ok, ...bad }))).toBe(true);
});
