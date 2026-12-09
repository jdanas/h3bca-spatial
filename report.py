"""Stage 5: compare measurements with the BCA rules, write results.json / results.csv, evidence images
and model.json (the 3D model in room-frame mm, for the web viewer).

Usage: python report.py <rules.toml> <dataset.toml> <sparse_model_dir> <segment_dir> <geometry_dir> <out_dir>
"""
import csv, json, sys, tomllib
from pathlib import Path
import cv2, numpy as np

RED, GREEN, BLUE, ORANGE, MAGENTA, GRAY = (0, 0, 230), (0, 160, 0), (230, 120, 0), (0, 140, 255), (200, 0, 200), (150, 150, 150)


def judge(v, u, lo, hi, k=1.0):
    """-> (outcome, near_threshold, margin_mm). Margin > 0 means inside the permitted range."""
    if v is None:
        return "unable_to_assess", False, None
    margins = [m for m in ((v - lo) if lo is not None else None, (hi - v) if hi is not None else None) if m is not None]
    margin = min(margins)
    a, b = v - k * u, v + k * u
    if (lo is None or a >= lo) and (hi is None or b <= hi):
        return "pass", False, margin
    if (lo is not None and b < lo) or (hi is not None and a > hi):
        return "fail", False, margin
    return ("pass" if margin >= 0 else "fail"), True, margin


def limit_text(lo, hi):
    return f"{lo}-{hi} mm" if lo is not None and hi is not None else (f">= {lo} mm" if lo is not None else f"<= {hi} mm")


# ---------- evidence ----------

def sd(P, plane):
    return P[..., :2] @ np.array(plane["normal"]) - plane["d"]


class Canvas:
    """Metric drawing surface: (u, v) in mm -> pixels, v up."""

    def __init__(self, u_rng, v_rng, px_per_mm=0.5, pad=60):
        self.u0, self.v1, self.f, self.pad = u_rng[0], v_rng[1], px_per_mm, pad
        self.img = np.full((int((v_rng[1] - v_rng[0]) * px_per_mm) + 2 * pad,
                            int((u_rng[1] - u_rng[0]) * px_per_mm) + 2 * pad, 3), 255, np.uint8)

    def p(self, u, v):
        return int(self.pad + (u - self.u0) * self.f), int(self.pad + (self.v1 - v) * self.f)

    def dots(self, U, V, color, r=2):
        for u, v in zip(U, V):
            cv2.circle(self.img, self.p(u, v), r, color, -1)

    def line(self, a, b, color, w=2):
        cv2.line(self.img, self.p(*a), self.p(*b), color, w)

    def text(self, a, s, color=(0, 0, 0), scale=0.5):
        cv2.putText(self.img, s, self.p(*a), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def dim(self, a, b, label, color):
        cv2.arrowedLine(self.img, self.p(*a), self.p(*b), color, 2, tipLength=0.03)
        cv2.arrowedLine(self.img, self.p(*b), self.p(*a), color, 2, tipLength=0.03)
        self.text(((a[0] + b[0]) / 2 + 10, (a[1] + b[1]) / 2 + 10), label, color, 0.55)


def plan_view(E, F, M, path):
    """Top view in WC axes: x = distance from side wall, y = distance from rear surface."""
    H = E["wc_hull_band"][::4]
    x, y = sd(H, F["side"]), sd(H, F["rear"])
    c = Canvas((-150, 1100), (-F["rear_to_wall_mm"] - 100, 1000))
    c.dots(x, y, (200, 200, 255), 2)
    c.line((0, -F["rear_to_wall_mm"] - 50), (0, 980), (0, 0, 0), 3)
    c.text((10, 960), "side wall", (0, 0, 0))
    c.line((0, 0), (1050, 0), (90, 90, 90), 3)
    c.text((700, 15), "rear surface (ledge face)", (90, 90, 90))
    c.line((0, -F["rear_to_wall_mm"]), (1050, -F["rear_to_wall_mm"]), (0, 0, 0), 3)
    c.text((700, -F["rear_to_wall_mm"] + 15), "tiled rear wall", (0, 0, 0))
    m1, m2, wc = M["01_wc_centreline_to_side_wall"], M["02_wc_front_to_rear_wall"], M.get("_wc", {})
    if m1["value_mm"] is not None:
        c.line((m1["value_mm"], -50), (m1["value_mm"], 950), RED, 1)
        c.text((m1["value_mm"] + 8, 930), "WC centreline", RED)
        c.dim((0, 880), (m1["value_mm"], 880), f"01: {m1['value_mm']:.0f} mm", RED)
        for e in wc.get("lateral_mm", []):
            c.line((e, 0), (e, wc["front_mm"]), (180, 180, 180), 1)
    if m2["value_mm"] is not None:
        c.line((150, m2["value_mm"]), (800, m2["value_mm"]), BLUE, 1)
        c.text((810, m2["value_mm"]), "front edge", BLUE)
        c.dim((900, 0), (900, m2["value_mm"]), f"02: {m2['value_mm']:.0f}", BLUE)
    c.text((-140, 990), "PLAN (top view), WC lid/rim band of the visual hull, 1 px = 2 mm", (0, 0, 0), 0.5)
    cv2.imwrite(str(path), c.img)


def elevation(E, F, M, path):
    """Heights above the finished floor: x = distance from side wall."""
    c = Canvas((-150, 2000), (0, 1400))
    c.line((-150, 0), (2000, 0), (0, 0, 0), 3)
    c.text((1700, 15), "finished floor", (0, 0, 0))
    for k, col in (("wc_hull_band", (200, 200, 255)), ("bar", ORANGE), ("flush", BLUE), ("soap", MAGENTA)):
        if k in E:
            P = E[k][::3] if k == "wc_hull_band" else E[k]
            c.dots(sd(P, F["side"]), P[:, 2], col, 2 if k == "wc_hull_band" else 4)
    wc = M.get("_wc", {})
    labels = []
    for key, name, col, el in (("03_flush_control_height", "03 flush control", BLUE, "flush"),
                               ("04_soap_control_height", "04 soap control", MAGENTA, "soap")):
        v = M[key]["value_mm"]
        if v is not None:
            x = sd(E[el], F["side"]).max() + 30 if el in E else 1250
            labels.append((v, f"{name} {v:.0f} mm", col, x, 8))
    m5 = M["05_bar_above_seat"]
    if m5["value_mm"] is not None and "top_mm" in wc:
        seat = M["_bar_axis_mm"] - m5["value_mm"]
        how = "top of closed lid" if wc["lid"] == "closed" else "measured, lid raised"
        labels.append((seat, f"seat top {seat:.0f} ({how})", RED, 1250, -28))
        labels.append((M["_bar_axis_mm"], f"bar axis {M['_bar_axis_mm']:.0f}", ORANGE, 1250, 8))
        c.dim((1050, seat), (1050, M["_bar_axis_mm"]), f"05: {m5['value_mm']:.0f}", RED)
    for z, s, col, x, dz in labels:
        c.line((-150, z), (2000, z), col, 1)
        c.text((x, z + dz), s, col)
    c.text((-140, 1390), "ELEVATION: x = distance from side wall, z = height above floor, 1 px = 2 mm", (0, 0, 0), 0.5)
    cv2.imwrite(str(path), c.img)


def project(rec, im, Xm):
    """Model points -> pixel coords in photo im (points behind the camera dropped)."""
    M = (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
    pc = Xm @ M[:, :3].T + M[:, 3]
    return rec.cameras[im.camera_id].img_from_cam(pc[pc[:, 2] > 0]) if (pc[:, 2] > 0).any() else np.zeros((0, 2))


def best_photo(rec, inst, Xm, group):
    """Photo whose YOLOE masks of this group contain the most of the element's projected points.
    Mask containment rejects photos where the element is occluded or out of shot."""
    best = (0, None, None)
    for im in rec.images.values():
        polys = [np.float32(k["polygon"]) for k in inst.get(im.name, {}).get("masks", []) if k["group"] == group]
        if not polys:
            continue
        uv = project(rec, im, Xm)
        n = sum(any(cv2.pointPolygonTest(q, (float(u), float(v)), False) >= 0 for q in polys) for u, v in uv)
        if n > best[0]:
            best = (n, im, polys)
    return best


def photo_evidence(rec, inst, to_model, img_dir, P, group, title, color, path):
    Xm = to_model(P)
    n, im, polys = best_photo(rec, inst, Xm, group)
    if im is None:
        return None
    img = cv2.imread(str(Path(img_dir) / im.name))
    uv = project(rec, im, Xm)
    hit = [q for q in polys if any(cv2.pointPolygonTest(q, (float(u), float(v)), False) >= 0 for u, v in uv)]
    ov = img.copy()
    cv2.fillPoly(ov, [np.int32(q) for q in hit], (255, 255, 255))
    img = cv2.addWeighted(img, 0.6, ov, 0.4, 0)  # masks that hold the element (other same-label masks left out)
    for u, v in uv:
        cv2.circle(img, (int(u), int(v)), 16, (0, 0, 0), -1)
        cv2.circle(img, (int(u), int(v)), 12, color, -1)
    label = f"{title}: 3D points (dots) in YOLOE '{group}' mask (light fill), {n}/{len(P)} inside, {im.name}"
    for col, w in (((255, 255, 255), 12), (color, 5)):
        cv2.putText(img, label, (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.8, col, w, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.resize(img, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path.name


# ---------- driver ----------

# ---------- 3D model for the web viewer ----------
def dimensions(E, F, M, rows):
    """One 3D line per measured check, from reference to element, so the viewer can draw what was measured.
    Each line has exactly the measured length; 01/02 run along the wall normals at lid height, 03-05 are vertical."""
    by_id, dims = {r["id"]: r for r in rows}, []
    foot = lambda p, w: p - sd(p, w) * np.r_[w["normal"], 0]  # nearest point on a vertical wall plane
    nrm = lambda w: np.r_[w["normal"], 0]
    add = lambda cid, a, b: dims.append({"id": cid, "from": np.round(a, 1).tolist(), "to": np.round(b, 1).tolist(),
                                         **{k: by_id[cid].get(k) for k in ("title", "description", "clause", "elements", "value", "u",
                                                                          "outcome", "near_threshold", "margin", "limit")}})
    v = lambda cid: by_id[cid]["value"] if cid in by_id else None
    wc, top = E.get("wc_hull_band"), M.get("_wc", {}).get("top_mm")
    if wc is not None and top is not None and F.get("side"):
        p = np.r_[wc[:, :2].mean(0), top]
        if v("01") is not None:  # p moved onto the WC centreline, then back to the side wall
            p = p - (sd(p, F["side"]) - v("01")) * nrm(F["side"])
            add("01", foot(p, F["side"]), p)
        if v("02") is not None and F.get("rear"):
            a = foot(p, F["rear"])
            add("02", a, a + v("02") * nrm(F["rear"]))
    for cid, el in (("03", "flush"), ("04", "soap")):
        if v(cid) is not None and el in E:
            xy = E[el][:, :2].mean(0)
            add(cid, np.r_[xy, 0], np.r_[xy, v(cid)])
    if v("05") is not None and "bar" in E and "_bar_axis_mm" in M:
        xy = E["bar"][np.argmin(np.linalg.norm(E["bar"][:, :2] - (wc[:, :2].mean(0) if wc is not None else 0), axis=1)), :2]
        add("05", np.r_[xy, M["_bar_axis_mm"] - v("05")], np.r_[xy, M["_bar_axis_mm"]])
    return dims


def model_json(rec, seg_dir, E, F, M, rows, to_room, path):
    """Sparse points (with their 3D label), WC hull band, picked elements, walls, cameras and the measured
    dimensions with their outcome, in room-frame mm."""
    labels = json.loads((Path(seg_dir) / "points.json").read_text())
    ids = list(rec.points3D)
    P = to_room(np.array([rec.points3D[i].xyz for i in ids]))
    lo, hi = np.percentile(P, 1, 0) - 300, np.percentile(P, 99, 0) + 300
    keep = np.all((P > lo) & (P < hi), 1)  # drop far outliers so the viewer frames the room
    groups = ["", *sorted({v["group"] for v in labels.values()})]
    g = [groups.index(labels.get(str(i), {}).get("group", "")) for i in ids]
    flat = lambda X: np.round(np.asarray(X), 0).astype(int).ravel().tolist()
    cams = sorted((im.name, im.projection_center()) for im in rec.images.values() if im.has_pose)
    path.write_text(json.dumps({
        "points": flat(P[keep]), "groups": groups, "group": [x for x, k in zip(g, keep) if k],
        "hull": flat(E["wc_hull_band"][::8]) if "wc_hull_band" in E else [],  # ponytail: 1/8 of the voxels keeps it ~200 KB
        "elements": {k: flat(E[k]) for k in ("flush", "soap", "bar", "basin") if k in E},
        "walls": {k: F[k] for k in ("side", "rear", "rear_wall") if F.get(k)},
        "dimensions": dimensions(E, F, M, rows),
        "cameras": {"names": [n for n, _ in cams], "xyz": flat(to_room(np.array([c for _, c in cams]))) if cams else []},
    }, separators=(",", ":")))


def run(rules, ds, model_dir, seg_dir, geo_dir, out):
    import pycolmap
    geo_dir, out = Path(geo_dir), Path(out)
    ev = out / "evidence"
    ev.mkdir(parents=True, exist_ok=True)
    M = json.loads((geo_dir / "measurements.json").read_text())
    E = dict(np.load(geo_dir / "elements.npz"))
    F, T = M["_frame"], M["_transform"]
    c0, B, s = np.array(T["c0"]), np.array(T["B"]), T["mm_per_unit"]
    to_model = lambda P: c0 + (np.asarray(P) / s) @ B
    to_room = lambda X: (np.asarray(X) - c0) @ B.T * s
    scale_warnings = json.loads((out / "scale.json").read_text()).get("warnings", []) if (out / "scale.json").exists() else []

    # drawings need the walls they are drawn against; a missing wall already makes its checks unable_to_assess
    drawn = set()
    if F["side"] and F["rear"] and "wc_hull_band" in E:
        plan_view(E, F, M, ev / "plan_view.png")
        drawn.add("plan_view.png")
    if F["side"]:  # ponytail: no side wall -> no elevation; draw against the rear surface if that case shows up
        elevation(E, F, M, ev / "elevation.png")
        drawn.add("elevation.png")
    rec = pycolmap.Reconstruction(model_dir)
    img_dir = ds["images"]["dir"]
    photos = {}
    inst = json.loads((Path(seg_dir) / "instances.json").read_text())
    for k, g, title, col in (("wc_hull_band", "ceramic", "WC hull band", RED), ("flush", "flush", "flush", BLUE),
                             ("soap", "soap", "soap", MAGENTA), ("bar", "bar", "grab bar", ORANGE)):
        if k in E:
            P = E[k][::max(1, len(E[k]) // 300)]
            photos[k] = photo_evidence(rec, inst, to_model, img_dir, P, g, title, col, ev / f"photo_{k}.jpg")

    which = {"01": ["plan_view.png", photos.get("wc_hull_band")], "02": ["plan_view.png", photos.get("wc_hull_band")],
             "03": ["elevation.png", photos.get("flush")], "04": ["elevation.png", photos.get("soap")],
             "05": ["elevation.png", photos.get("bar"), photos.get("wc_hull_band")]}
    rows = []
    for ck in rules["check"]:
        m = M[ck["id"]]
        lo, hi = ck.get("min_mm"), ck.get("max_mm")
        outcome, near, margin = judge(m["value_mm"], m["u_mm"] or 0, lo, hi, rules["k_sigma"])
        missing = m["value_mm"] is None
        rows.append({"id": ck["id"][:2], "title": ck["title"], "description": ck.get("description", ""), "clause": ck["clause"], "elements": ck["elements"],
                     "value": m["value_mm"], "unit": "mm", "u": None if missing else m["u_mm"],
                     "limit": {k: v for k, v in (("min", lo), ("max", hi)) if v is not None},
                     "outcome": outcome, "margin": None if margin is None else round(margin, 1),
                     "near_threshold": near, "method": m["method"], "note": m["note"],
                     "reason": m["method"] if missing else "",
                     "evidence": [f"evidence/{e}" for e in which[ck["id"][:2]] if e and (e in drawn or e.startswith("photo_"))]})
    model_json(rec, seg_dir, E, F, M, rows, to_room, out / "model.json")
    meta = {"k_sigma": rules["k_sigma"], "frame": F,
            "assumptions": [
                "02: measured to the face of the boxed-in ledge behind the WC, the obstruction the clear space ends at "
                "(assessor). With no ledge, to the wall the WC is fixed to. The full-height wall value is in the note.",
                ("05: seat height = finished floor to the top of the closed lid (assessor); no lid thickness is subtracted."
                 if ds["elements"]["lid"] == "closed" else
                 "05: lid raised in the photos (config lid), so the seat top is measured directly."),
                "03: finished floor to the centre of the flush button, taken as the centre of the flush plate (assessor).",
                "04: finished floor to the lowest point of the soap dispenser (assessor).",
                f"Needs human review: the measured value ± {rules['k_sigma']:g}σ uncertainty reaches a limit, so the "
                "pass or fail rests on the point estimate alone (assessor)."]}
    (out / "results.json").write_text(json.dumps({"dataset": img_dir, "scale": {"mm_per_unit": s, "rel_uncertainty": T["rel_sigma"],
                                                          "warnings": scale_warnings},
                                                "checks": rows, "meta": meta}, indent=1))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "elements": "; ".join(r["elements"]), "evidence": "; ".join(r["evidence"]),
                        "limit": limit_text(r["limit"].get("min"), r["limit"].get("max"))})
    return rows


if __name__ == "__main__":
    rules = tomllib.loads(Path(sys.argv[1]).read_text())
    ds = tomllib.loads(Path(sys.argv[2]).read_text())
    for r in run(rules, ds, *sys.argv[3:7]):
        flag = " (uncertain: needs human review)" if r["near_threshold"] else ""
        v = "n/a" if r["value"] is None else f"{r['value']:.0f} ± {r['u']:.0f} mm"
        lim = limit_text(r["limit"].get("min"), r["limit"].get("max"))
        print(f"{r['clause']:15s} {r['title'][:45]:45s} {v:16s} limit {lim:12s} -> {r['outcome'].upper()}{flag}")
