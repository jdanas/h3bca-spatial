"""Stage 5: compare measurements with the BCA rules, write results.json / results.csv, evidence images
and model.json (the 3D model in room-frame mm, for the web viewer).

Usage: python report.py <rules.toml> <dataset.toml> <sparse_model_dir> <segment_dir> <geometry_dir> <out_dir>
"""
import csv, json, sys, tomllib
from pathlib import Path
import cv2, numpy as np

RED, BLUE, ORANGE, MAGENTA = (0, 0, 230), (230, 120, 0), (0, 140, 255), (200, 0, 200)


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


# Drawing sheets in the style of the status report: black ink, one grey, signal red for fail / needs review
INK, MUTE, LINE, WIN, ALERT = "#0b0b0b", "#6b6b6b", "#bdbdbd", "#d6d6d6", "#e4002b"
SOLID = "#3a3a3a"  # walls and floor, cut in section


def hull2d(X, Y):
    """Outline (convex hull) of 2D points, for drawing a fitting as one shape instead of a dot cloud."""
    return cv2.convexHull(np.float32(np.c_[X, Y]))[:, 0]


def tone(r):
    return ALERT if r["outcome"] == "fail" or r["near_threshold"] else INK


def verdict(r):
    return {"pass": "PASS", "fail": "FAIL"}.get(r["outcome"], "UNABLE") + (" · needs review" if r["near_threshold"] else "")


def sheet(xlim, ylim, title, sub):
    """Blank drawing at a true 1:1 aspect, with the title block above."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"]})
    w = 11.0
    fig, ax = plt.subplots(figsize=(w, w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) + 1.1))
    fig.subplots_adjust(0.02, 0.02, 0.98, 1 - 1.1 / fig.get_figheight())
    ax.set_xlim(*xlim), ax.set_ylim(*ylim), ax.set_aspect("equal"), ax.axis("off")
    fig.text(0.02, 1 - 0.32 / fig.get_figheight(), title, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.68 / fig.get_figheight(), sub, fontsize=10.5, color=MUTE, va="top")
    return fig, ax


def dim(ax, a, b, r, vertical):
    """Dimension line a<->b in the check's tone, labelled on a white plate: id, value ± u, verdict."""
    c = tone(r)
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<|-|>", color=c, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=12), zorder=5)
    m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    ax.text(*m, f"{r['id']}   {r['value']:.0f} ± {r['u']:.0f} mm\n{verdict(r)}", color=c, fontsize=10, fontweight="bold",
            ha="center", va="center", linespacing=1.4, zorder=6, bbox=dict(fc="white", ec=c, lw=1, pad=4))


def window(ax, at, r, vertical, ext=None, base=0.0, w=44):
    """The permitted range as a grey band along a dimension line that starts at `base`; an open limit runs to `ext`."""
    from matplotlib.patches import Rectangle
    mn, mx = r["limit"].get("min"), r["limit"].get("max")
    lo, hi = base + (mn or 0), base + mx if mx is not None else ext
    ax.add_patch(Rectangle((at - w / 2, lo), w, hi - lo, fc=WIN, ec="none", zorder=1) if vertical
                 else Rectangle((lo, at - w / 2), hi - lo, w, fc=WIN, ec="none", zorder=1))
    s = "permitted " + limit_text(mn, mx).replace(">=", "≥").replace("<=", "≤") + (" above seat" if base else "")
    if vertical:
        ax.text(at + w / 2 + 12, hi - 8, s, fontsize=8.5, color=MUTE, va="top", zorder=2)
    else:
        ax.text(hi + 12, at, s, fontsize=8.5, color=MUTE, va="center", zorder=2)


def scale_bar(ax, x, y, mm=500):
    from matplotlib.patches import Rectangle
    for i in range(5):
        ax.add_patch(Rectangle((x + i * mm / 5, y), mm / 5, 14, fc=INK if i % 2 == 0 else "white", ec=INK, lw=0.8))
    for t in (0, mm):
        ax.text(x + t, y - 14, f"{t}", fontsize=8.5, color=MUTE, ha="center", va="top")
    ax.text(x + mm + 30, y + 7, "mm", fontsize=8.5, color=MUTE, va="center")


def finish(fig, ax, path, note):
    ax.text(0.0, 0.0, note, transform=ax.transAxes, fontsize=8.5, color=MUTE, va="bottom")
    fig.savefig(path, dpi=150, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plan_view(E, F, M, R, path):
    """Top view at WC lid height: x = distance from the side wall, y = distance out from the rear surface."""
    from matplotlib.patches import Polygon, Rectangle
    r1, r2, wc = R.get("01"), R.get("02"), M.get("_wc", {})
    led, t = F["rear_to_wall_mm"], 70  # ledge depth; wall thickness as drawn
    H = E["wc_hull_band"][::4]
    x, y = sd(H, F["side"]), sd(H, F["rear"])
    X1, Y1 = 1250, max(1000, y.max() + 380)
    fig, ax = sheet((-t - 30, X1), (-led - t - 120, Y1), "Plan view · checks 01 and 02",
                    "Top-down at WC lid height. Walls and the WC outline come from the 3D model; dimensions in mm.")
    for rect in ((-t, -led - t, t, Y1 + led + t), (-t, -led - t, X1 + t, t)):  # side wall, tiled rear wall
        ax.add_patch(Rectangle(rect[:2], *rect[2:], fc=SOLID, ec="none"))
    ax.add_patch(Rectangle((0, -led), X1, led, fc="#efefef", ec=INK, lw=0.8, hatch="////", zorder=1))
    ax.text(X1 - 20, -led / 2, f"boxed-in ledge, {led:.0f} mm deep", fontsize=9, color=INK, ha="right", va="center",
            bbox=dict(fc="#efefef", ec="none", pad=2), zorder=2)
    ax.text(12, Y1 - 30, "side wall", fontsize=9, color=MUTE, va="top", rotation=90)
    ax.text(X1 - 20, -led - t - 14, "tiled rear wall", fontsize=9, color=MUTE, ha="right", va="top")
    ax.add_patch(Polygon(hull2d(x, y), fc="white", ec=INK, lw=1.8, zorder=3))
    ax.text(np.median(x), y.max() * 0.45, "WC", fontsize=12, fontweight="bold", color=INK, ha="center", zorder=4)
    if r1 and r1["value"] is not None:
        v, yd = r1["value"], y.max() + 230
        ax.plot([v, v], [-led, yd + 60], color=tone(r1), lw=1, ls=(0, (12, 4, 2, 4)), zorder=4)
        ax.text(v + 8, yd + 70, "WC centreline", fontsize=9, color=tone(r1))
        window(ax, yd, r1, False)
        dim(ax, (0, yd), (v, yd), r1, False)
    if r2 and r2["value"] is not None:
        v, xd = r2["value"], x.max() + 180
        ax.plot([np.median(x), xd + 30], [v, v], color=LINE, lw=0.8, zorder=2)
        ax.text(xd + 30, v + 10, "front edge", fontsize=9, color=MUTE, ha="right", va="bottom")
        window(ax, xd, r2, True, Y1 - 60)
        dim(ax, (xd, 0), (xd, v), r2, True)
    scale_bar(ax, X1 - 560, -led - t - 95)
    finish(fig, ax, path, "Grey band = permitted range (BCA 2025 Ch. 5).  Red = fail or needs human review.")


def elevation(E, F, M, R, path):
    """View facing the rear wall: x = distance from the side wall, z = height above the finished floor."""
    from matplotlib.patches import Polygon, Rectangle
    wc, t = M.get("_wc", {}), 70
    xs = {k: sd(E[k], F["side"]) for k in ("wc_hull_band", "flush", "soap", "bar") if k in E}
    X1 = max(1400, max(v.max() for v in xs.values()) + 450)
    fig, ax = sheet((-t - 30, X1), (-t - 130, 1500), "Elevation · checks 03, 04 and 05",
                    "Facing the rear wall. Heights above the finished floor; fittings outlined from their 3D points.")
    ax.add_patch(Rectangle((-t, -t), X1 + t, t, fc=SOLID, ec="none"))
    ax.add_patch(Rectangle((-t, -t), t, 1500 + t, fc=SOLID, ec="none"))
    ax.text(X1 - 20, -t - 14, "finished floor", fontsize=9, color=MUTE, ha="right", va="top")
    ax.text(12, 1470, "side wall", fontsize=9, color=MUTE, va="top", rotation=90)
    top = "closed-lid top" if wc.get("lid") == "closed" else "seat top"
    names = {"wc_hull_band": f"WC, {top} {wc['top_mm']:.0f}" if "top_mm" in wc else "WC", "flush": "flush plate", "soap": "soap dispenser", "bar": "grab bar (end on)"}
    for k, X in xs.items():
        P = E[k][::50] if k == "wc_hull_band" else E[k]
        ax.add_patch(Polygon(hull2d(X[::50] if k == "wc_hull_band" else X, P[:, 2]), fc="white" if k == "wc_hull_band" else "#e9e9e9",
                             ec=INK, lw=1.6 if k == "wc_hull_band" else 1.2, joinstyle="round", zorder=3))
        ax.text(X.max() + 14 if k != "wc_hull_band" else np.median(X), P[:, 2].max() + 18, names[k], fontsize=9, color=INK,
                ha="left" if k != "wc_hull_band" else "center", va="bottom", zorder=4)
    for cid, k in (("03", "flush"), ("04", "soap")):
        r = R.get(cid)
        if r and r["value"] is not None and k in xs:
            xd = xs[k].max() + 110 if k == "soap" else max(xs[k].max(), xs.get("wc_hull_band", xs[k]).max()) + 140
            ax.plot([xs[k].min(), xd + 30], [r["value"]] * 2, color=LINE, lw=0.8, zorder=2)
            window(ax, xd, r, True)
            dim(ax, (xd, 0), (xd, r["value"]), r, True)
    r5 = R.get("05")
    if r5 and r5["value"] is not None and "_bar_axis_mm" in M:
        bar, seat = M["_bar_axis_mm"], M["_bar_axis_mm"] - r5["value"]
        xw = xs.get("wc_hull_band", np.array([400]))
        xd = xw.min() - 90
        ax.plot([xs["bar"].min() if "bar" in xs else xd - 30, xd + 30], [bar, bar], color=LINE, lw=0.8, zorder=2)
        ax.plot([xd - 30, xw.max()], [seat, seat], color=LINE, lw=0.8, ls="--", zorder=2)
        window(ax, xd, r5, True, base=seat)
        dim(ax, (xd, seat), (xd, bar), r5, True)
    scale_bar(ax, X1 - 560, -t - 105)
    finish(fig, ax, path, "Grey band = permitted range (BCA 2025 Ch. 5).  Red = fail or needs human review.")


def project(rec, im, Xm):
    """Model points -> pixel coords in photo im (points behind the camera dropped)."""
    M = (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
    pc = Xm @ M[:, :3].T + M[:, 3]
    return rec.cameras[im.camera_id].img_from_cam(pc[pc[:, 2] > 0]) if (pc[:, 2] > 0).any() else np.zeros((0, 2))


def best_photo(rec, inst, Xm, group, ok=lambda im: True):
    """Photo whose YOLOE masks of this group contain the most of the element's projected points.
    Mask containment rejects photos where the element is occluded or out of shot. Among photos holding at
    least half as many points as the best, prefer one where ok(im) (its dimension lines are in frame)."""
    cands = []
    for im in rec.images.values():
        polys = [np.float32(k["polygon"]) for k in inst.get(im.name, {}).get("masks", []) if k["group"] == group]
        if not polys:
            continue
        uv = project(rec, im, Xm)
        n = sum(any(cv2.pointPolygonTest(q, (float(u), float(v)), False) >= 0 for q in polys) for u, v in uv)
        if n:
            cands.append((n, im, polys))
    if not cands:
        return 0, None, None
    top = max(c[0] for c in cands)
    return max(cands, key=lambda c: (2 * c[0] >= top and ok(c[1]), c[0]))


# Names of each dimension's two ends, as on the elevation drawing
ENDS = {"01": ("side wall", "WC centreline"), "02": ("rear surface", "front edge"), "03": ("floor", "flush centre height"),
        "04": ("floor", "soap lowest point"), "05": ("seat top", "bar axis")}


def dim_px(rec, im, to_model, d):
    """A 3D dimension line -> its two ends in photo pixels, or None if an end is behind the camera or out of frame."""
    uv = project(rec, im, to_model(np.array([d["from"], d["to"]])))
    cam = rec.cameras[im.camera_id]
    return uv if len(uv) == 2 and ((uv >= 0) & (uv < [cam.width, cam.height])).all() else None


def halo_text(img, s, xy, color, scale=1.8):
    for col, w in (((255, 255, 255), 12), (color, 5)):
        cv2.putText(img, s, (int(xy[0]), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, col, w, cv2.LINE_AA)


def dashed(img, a, b, color, dash=28):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.linalg.norm(b - a) / dash))
    for i in range(0, n, 2):
        for col, w in (((255, 255, 255), 12), (color, 5)):
            cv2.line(img, tuple(int(x) for x in a + (b - a) * i / n), tuple(int(x) for x in a + (b - a) * min(i + 1, n) / n), col, w, cv2.LINE_AA)


def draw_dim(img, a, b, label, ends, color, tick=90):
    """Elevation-style dimension drawn in a photo: double arrow a<->b, a tick across each end with its name,
    the value beside the arrow. a, b in pixels; white halo so it reads on any background."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = max(np.linalg.norm(b - a), 1.0)
    t = (b - a) / L
    n = np.array([-t[1], t[0]]) * tick
    P = lambda p: (int(p[0]), int(p[1]))
    for col, w in (((255, 255, 255), 16), (color, 6)):
        for p in (a, b):
            cv2.line(img, P(p - n), P(p + n), col, w, cv2.LINE_AA)
        cv2.arrowedLine(img, P(a), P(b), col, w, cv2.LINE_AA, tipLength=min(0.3, 45 / L))
        cv2.arrowedLine(img, P(b), P(a), col, w, cv2.LINE_AA, tipLength=min(0.3, 45 / L))
    for p, name in zip((a, b), ends):
        halo_text(img, name, p + n * 1.2, color, 1.4)
    halo_text(img, label, (a + b) / 2 + n * 0.4, color)


def photo_evidence(rec, inst, to_model, img_dir, P, group, title, color, path, dims=()):
    """Best photo of an element: its 3D points over the detector mask, plus each of `dims` (3D dimension lines
    from dimensions()) projected in, drawn like the elevation."""
    Xm = to_model(P)
    in_frame = lambda im: all(dim_px(rec, im, to_model, d) is not None for d in dims)
    n, im, polys = best_photo(rec, inst, Xm, group, in_frame)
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
    for d in dims:
        uv = dim_px(rec, im, to_model, d)
        if uv is not None:  # ponytail: an end out of frame drops the line; clip it if photos often miss the floor
            if "anchor" in d:  # dashed leader from the fitting to the dimension carried forward to the ledge face
                q = project(rec, im, to_model(np.array([d["anchor"]])))
                if len(q):
                    dashed(img, q[0], uv[1], RED)
            draw_dim(img, uv[0], uv[1], f"{d['id']}: {d['value']:.0f} mm", ENDS[d["id"]], RED)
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
            if F.get("rear") and sd(xy, F["rear"]) < 0:  # behind the ledge face: the floor below it is inside the ledge,
                fwd = foot(np.r_[xy, 0], F["rear"])      # so draw the height at the ledge face, with a leader back to the fitting
                add(cid, fwd, fwd + [0, 0, v(cid)])
                dims[-1]["anchor"] = np.round(np.r_[xy, v(cid)], 1).tolist()
            else:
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
                     "reason": m["method"] if missing else "", "evidence": []})

    # drawings need the walls they are drawn against; a missing wall already makes its checks unable_to_assess
    drawn, R = set(), {r["id"]: r for r in rows}
    if F["side"] and F["rear"] and "wc_hull_band" in E:
        plan_view(E, F, M, R, ev / "plan_view.png")
        drawn.add("plan_view.png")
    if F["side"]:  # ponytail: no side wall -> no elevation; draw against the rear surface if that case shows up
        elevation(E, F, M, R, ev / "elevation.png")
        drawn.add("elevation.png")
    rec = pycolmap.Reconstruction(model_dir)
    img_dir = ds["images"]["dir"]
    photos = {}
    inst = json.loads((Path(seg_dir) / "instances.json").read_text())
    dims = dimensions(E, F, M, rows)
    for k, g, title, col, ids in (("wc_hull_band", "ceramic", "WC hull band", RED, ("01", "02")), ("flush", "flush", "flush", BLUE, ("03",)),
                                  ("soap", "soap", "soap", MAGENTA, ("04",)), ("bar", "bar", "grab bar", ORANGE, ("05",))):
        if k in E:
            P = E[k][::max(1, len(E[k]) // 300)]
            photos[k] = photo_evidence(rec, inst, to_model, img_dir, P, g, title, col, ev / f"photo_{k}.jpg",
                                       [d for d in dims if d["id"] in ids])

    which = {"01": ["plan_view.png", photos.get("wc_hull_band")], "02": ["plan_view.png", photos.get("wc_hull_band")],
             "03": ["elevation.png", photos.get("flush")], "04": ["elevation.png", photos.get("soap")],
             "05": ["elevation.png", photos.get("bar"), photos.get("wc_hull_band")]}
    for r in rows:
        r["evidence"] = [f"evidence/{e}" for e in which[r["id"]] if e and (e in drawn or e.startswith("photo_"))]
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
