"""Stage 4: room frame, element picking by 3D rules, and the five measurements.

Usage: python geometry.py <dataset.toml> <sparse_model_dir> <scale.json> <segment_dir> <out_dir>
All geometry below works in a metric room frame: millimetres, z = height above the finished floor.
"""
import json, sys, tomllib
from pathlib import Path
import numpy as np


# ---------- frame ----------

def to_room(X, c0, n, s):
    """Model units -> mm, z along the floor normal. Horizontal axes are arbitrary until the walls fix them."""
    e1 = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    B = np.stack([e1, e2, n])
    return (X - c0) @ B.T * s, B


def fit_walls(P, z_band=(150, 2000), tol=10.0, min_pts=60, max_walls=8, iters=2000, seed=0):
    """Sequential RANSAC of vertical planes. Each wall: unit horizontal normal (nx, ny) and offset d (n·p = d)."""
    rng = np.random.default_rng(seed)
    Q = P[(P[:, 2] > z_band[0]) & (P[:, 2] < z_band[1])]
    walls = []
    while len(Q) > min_pts and len(walls) < max_walls:
        best = None
        for _ in range(iters):
            a, b = Q[rng.choice(len(Q), 2, replace=False)]
            t = (b - a)[:2]
            if np.linalg.norm(t) < 50:
                continue
            nrm = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            inl = np.abs(Q[:, :2] @ nrm - a[:2] @ nrm) < tol
            if best is None or inl.sum() > best[1].sum():
                best = (nrm, inl)
        if best is None or best[1].sum() < min_pts:
            break
        W = Q[best[1]]
        c = W[:, :2].mean(0)
        nrm = np.linalg.svd(W[:, :2] - c)[2][-1]  # least-squares refit
        tang = np.array([-nrm[1], nrm[0]])
        u = (W[:, :2] - c) @ tang
        walls.append({"normal": nrm, "d": float(c @ nrm), "n_pts": int(best[1].sum()),
                      "z_range": (float(W[:, 2].min()), float(W[:, 2].max())),
                      "ends": [(c + np.percentile(u, q) * tang).tolist() for q in (2, 98)]})
        Q = Q[~best[1]]
    return walls


def orient_walls(walls, cams):
    """Flip each wall normal to point into the room (towards the median camera)."""
    c = np.median(cams[:, :2], 0)
    for w in walls:
        if c @ w["normal"] - w["d"] < 0:
            w["normal"], w["d"] = -w["normal"], -w["d"]
    return walls


def signed_dist(p, w):
    return p[..., :2] @ w["normal"] - w["d"]


def bounds_room(w):
    """A wall bounds the room: more points on it than behind it ("n_behind", set in run). A plane fitted through a ledge
    front or a grab bar has the real wall, and what is mounted on it, behind it."""
    return w.get("n_behind", 0) < w["n_pts"]


def ghosts(P, walls, min_height=1500, tol=30):
    """Points behind a full-height wall that bounds the room: mirror reflections and mismatches. The height span alone
    is not enough: stray inliers can stretch a ledge front's span past min_height."""
    bad = np.zeros(len(P), bool)
    for w in walls:
        if w["z_range"][1] - w["z_range"][0] >= min_height and bounds_room(w):
            bad |= signed_dist(P, w) < -tol
    return bad


# ---------- candidates ----------

def clusters(P, radius):
    """Single-linkage clusters (labels per point). ponytail: O(n²), fine for a few thousand sparse points."""
    lab = -np.ones(len(P), int)
    k = 0
    for i in range(len(P)):
        if lab[i] >= 0:
            continue
        lab[i], stack = k, [i]
        while stack:
            j = stack.pop()
            nb = np.where((lab < 0) & (np.linalg.norm(P - P[j], axis=1) < radius))[0]
            lab[nb] = k
            stack += nb.tolist()
        k += 1
    return lab


def describe(Y, votes, walls):
    d = [abs(float(np.median(signed_dist(Y, w)))) for w in walls]
    return {"pts": Y, "n_pts": len(Y), "support": int(votes.sum()),
            "centroid": np.median(Y, 0).round(1).tolist(),
            "z": [round(float(np.percentile(Y[:, 2], q)), 1) for q in (5, 50, 95)],
            "extent_mm": round(float(np.ptp(Y, 0).max()), 1),
            "wall_dist_mm": round(min(d), 1) if d else None}


def candidates(P, groups, votes, walls, radius=120, min_pts=4):
    out = {}
    for g in sorted(set(groups)):
        m = groups == g
        lab = clusters(P[m], radius)
        cs = [describe(P[m][lab == k], votes[m][lab == k], walls) for k in set(lab) if (lab == k).sum() >= min_pts]
        out[g] = sorted(cs, key=lambda c: -c["support"])
    return out




def manhattan(walls, tol_deg=5):  # real walls here agree to ~1 deg; a 9.2 deg spurious plane at 180 mm/unit passed 10 deg and its "ghost" cut removed the basin
    """Keep walls parallel or perpendicular to the best-supported wall (rectangular rooms); drops diagonal fits."""
    d0 = walls[0]["normal"]
    c = np.cos(np.radians(tol_deg))
    return [w for w in walls if abs(w["normal"] @ d0) > c or abs(w["normal"] @ d0) < np.sin(np.radians(tol_deg))]


def horiz_dist(a, b):
    return float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))


# ---------- element picking (generic 3D rules from config [elements]) ----------

def wc_top(pts, r):
    """Top of the WC (room mm): the closed lid's top, or with the lid raised the seat top. None if not found.

    Closed: median of the upper half of the points (flat lid top from sparse points; hull tops are unreliable).
    Raised: the densest 10 mm height layer inside wc_top_mm. The seat is horizontal, so its points share one height;
    the raised lid is vertical and spreads its points over ~400 mm."""
    z = pts[:, 2]
    if r["lid"] == "closed":
        return float(np.median(z[z >= np.median(z)]))
    lo, hi = r["wc_top_mm"]
    zb = z[(z >= lo) & (z <= hi)]
    if len(zb) < 3:
        return None
    n, e = np.histogram(zb, np.arange(lo, hi + 10, 10))
    k = n.argmax()
    return float(np.median(zb[(zb >= e[k] - 5) & (zb <= e[k + 1] + 5)]))


def pick_wc(cands, r):
    if r["lid"] not in ("closed", "raised"):
        raise ValueError(f'[elements] lid must be "closed" or "raised", got {r["lid"]!r}')
    top = (lambda c: c["z"][2]) if r["lid"] == "closed" else (lambda c: wc_top(c["pts"], r))
    ok = [c for c in cands.get("ceramic", []) if (t := top(c)) is not None and r["wc_top_mm"][0] <= t <= r["wc_top_mm"][1]]
    return max(ok, key=lambda c: c["support"]) if ok else None


def pick_basin(cands, r):
    ok = [c for c in cands.get("ceramic", []) if r["basin_top_mm"][0] <= c["z"][2] <= r["basin_top_mm"][1]]
    return max(ok, key=lambda c: c["support"]) if ok else None


def wall_mounted(cands, r):
    return [c for c in cands if c["wall_dist_mm"] is not None and c["wall_dist_mm"] <= r["max_wall_dist_mm"]
            and r["min_height_mm"] <= c["z"][1] <= r["max_height_mm"]]


def nearest(cands, anchor):
    return min(cands, key=lambda c: horiz_dist(c["centroid"], anchor["centroid"])) if cands and anchor else None


def wall_roles(walls, wc):
    """Rear surface: the face the WC is fixed to (a ledge if there is one): the wall in front of which the WC sits that
    its points come closest to (p5). Not the wall nearest its centre: a deep pan's centre can be further from the rear
    surface than from the side wall, while the WC still touches the rear surface and keeps clear of the side wall.
    Rear wall: the nearest full-height wall parallel to it (the rear surface itself when there is no ledge).
    Side wall: the nearest wall perpendicular to the rear surface that bounds the room (not a plane through the grab bar).
    Returns (rear, rear_wall, side); a role is None when no wall fits it (no WC -> all None)."""
    if wc is None:
        return None, None, None
    c = np.array(wc["centroid"])
    front = [w for w in walls if signed_dist(c, w) > 0]
    if not front:
        return None, None, None
    rear = min(front, key=lambda w: np.percentile(signed_dist(np.asarray(wc["pts"]), w), 5))
    full = [w for w in front if abs(w["normal"] @ rear["normal"]) > 0.98 and w["z_range"][1] - w["z_range"][0] > 1500]
    rear_wall = min(full, key=lambda w: signed_dist(c, w)) if full else rear
    sides = [w for w in front if abs(w["normal"] @ rear["normal"]) < 0.17 and bounds_room(w)]
    side = min(sides, key=lambda w: signed_dist(c, w)) if sides else None
    return rear, rear_wall, side


def horizontal_lines(Q, min_len, tol=25.0, max_tilt_deg=5, iters=3000, n_lines=4, seed=0):
    """Sequential RANSAC of near-horizontal 3D lines (grab bars). Returns inlier arrays, longest support first."""
    rng = np.random.default_rng(seed)
    out = []
    while len(Q) > 10 and len(out) < n_lines:
        best = None
        for _ in range(iters):
            a, b = Q[rng.choice(len(Q), 2, replace=False)]
            d = b - a
            L = np.linalg.norm(d)
            if L < 100 or abs(d[2]) / L > np.sin(np.radians(max_tilt_deg)):
                continue
            d /= L
            inl = np.linalg.norm(np.cross(Q - a, d), axis=1) < tol
            if best is None or inl.sum() > best[1].sum():
                best = (d, inl)
        if best is None:
            break
        Y = Q[best[1]]
        if np.ptp((Y - Y.mean(0)) @ best[0]) >= min_len:
            out.append({"pts": Y, "dir": best[0]})
        Q = Q[~best[1]]
    return out


# ---------- WC visual hull ----------

def visual_hull(rec, inst, to_model, roi, voxel, seed_pts, miss_frac=0.15):
    """Carve a voxel grid (room mm) with the ceramic masks that contain the WC seed in each photo.

    to_model(P_mm) -> model coords. roi: (lo, hi) corners in room mm. Returns kept voxel centres (room mm), n_views.
    """
    import cv2
    axes = [np.arange(lo + voxel / 2, hi, voxel) for lo, hi in zip(*roi)]
    V = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    Vm = to_model(V)
    Sm = to_model(seed_pts)
    n_img = np.zeros(len(V), np.int16)
    n_in = np.zeros(len(V), np.int16)
    used = 0
    for im in rec.images.values():
        d = inst.get(im.name)
        if not d:
            continue
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = T.matrix()
        cam = rec.cameras[im.camera_id]
        sc = Sm @ M[:, :3].T + M[:, 3]
        if (sc[:, 2] <= 0).any():
            continue
        s_uv = cam.img_from_cam(sc)
        polys = [k["polygon"] for k in d["masks"] if k["group"] == "ceramic"]
        hit = [p for p in polys  # the WC's mask: contains most of the WC seed points
               if np.mean([cv2.pointPolygonTest(np.float32(p), (float(u), float(v)), False) >= 0 for u, v in s_uv]) >= 0.5]
        if not hit:
            continue  # WC not detected in this photo (or occluded): no evidence either way
        f = 4
        mask = np.zeros((d["height"] // f + 1, d["width"] // f + 1), np.uint8)
        for p in hit:
            cv2.fillPoly(mask, [np.round(np.asarray(p) / f).astype(np.int32)], 1)
        vc = Vm @ M[:, :3].T + M[:, 3]
        front = vc[:, 2] > 0
        uv = np.full((len(V), 2), -1.0)
        uv[front] = cam.img_from_cam(vc[front])
        inside_img = front & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < d["width"]) & (uv[:, 1] < d["height"])
        ij = (uv[inside_img] / f).astype(int)
        n_img[inside_img] += 1
        n_in[np.where(inside_img)[0][mask[ij[:, 1], ij[:, 0]] > 0]] += 1
        used += 1
    keep = (n_img >= 3) & (n_in >= n_img - np.maximum(1, np.round(miss_frac * n_img)))
    return V[connected_to(keep.reshape([len(a) for a in axes]), axes, seed_pts)], used


def connected_to(grid, axes, seed_pts):
    """Voxels of grid 6-connected to any voxel containing a seed point (flood fill by repeated dilation)."""
    idx = [np.clip(np.searchsorted(a, seed_pts[:, k]), 0, len(a) - 1) for k, a in enumerate(axes)]
    reach = np.zeros_like(grid)
    reach[tuple(idx)] = True
    reach &= grid
    while True:
        grown = reach.copy()
        for ax in range(3):
            grown[tuple(slice(1, None) if a == ax else slice(None) for a in range(3))] |= \
                reach[tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))]
            grown[tuple(slice(None, -1) if a == ax else slice(None) for a in range(3))] |= \
                reach[tuple(slice(1, None) if a == ax else slice(None) for a in range(3))]
        grown &= grid
        if grown.sum() == reach.sum():
            return grown.ravel()
        reach = grown


# ---------- measurements ----------

def measure(P_wc_hull, wc_seed, flush, soap, bar, rear, rear_wall, side, cfg_el, rel_scale, voxel):
    r = cfg_el
    out = {}

    def m(key, value, u_abs, method, note=""):
        u_scale = abs(value) * rel_scale if value is not None else None
        u = float(np.hypot(u_abs, u_scale)) if value is not None else None
        out[key] = {"value_mm": None if value is None else round(float(value), 1),
                    "u_mm": None if u is None else round(u, 1), "method": method, "note": note}

    H = P_wc_hull
    closed = r["lid"] == "closed"
    top = wc_top(wc_seed["pts"], r) if wc_seed is not None else None
    # Seat top for 05 = the top surface as photographed: the closed lid's top (assessor's clarification 2: floor to
    # top of the closed lid), or the seat itself when the lid is raised. No lid thickness is subtracted.
    seat = top
    u_seat = 5.0  # ponytail: half a 10 mm height layer; use the spread of the top points once there is ground truth
    if top is not None:
        out["_wc"] = {"top_mm": round(top, 1), "lid": r["lid"]}
    hull_ok = top is not None and H is not None and len(H) > 100
    why = "no WC found" if top is None else "WC visual hull failed" if not hull_ok else ""
    if hull_ok:
        band = (H[:, 2] > top - r["hull_band_mm"]) & (H[:, 2] <= top)  # rim/seat/lid: widest and front-most part
        out["_wc"]["band_voxels"] = int(band.sum())
    if hull_ok and side is not None:
        lo, hi = np.percentile(signed_dist(H[band], side), [0.5, 99.5])
        m("01_wc_centreline_to_side_wall", (lo + hi) / 2, voxel,
          "midpoint of the WC visual hull's extent across the side-wall normal (p0.5-p99.5), lid/rim band",
          f"hull lateral extent {lo:.0f}-{hi:.0f} mm from side wall (width {hi - lo:.0f} mm)")
        out["_wc"]["lateral_mm"] = [round(float(lo), 1), round(float(hi), 1)]
    else:
        m("01_wc_centreline_to_side_wall", None, 0, why or "no side wall found", "unable to assess")
    if hull_ok and rear is not None:
        front = np.percentile(signed_dist(H[band], rear), 99.5)
        ledge = rear is not rear_wall
        m("02_wc_front_to_rear_wall", front, voxel,
          f"front-most WC hull point (p99.5, lid/rim band) to the rear surface ({'ledge face the WC is fixed to' if ledge else 'wall the WC is fixed to'})",
          f"to the full-height wall behind the ledge instead: {np.percentile(signed_dist(H[band], rear_wall), 99.5):.0f} mm" if ledge else "")
        out["_wc"]["front_mm"] = round(float(front), 1)
    else:
        m("02_wc_front_to_rear_wall", None, 0, why or "no rear surface found", "unable to assess")

    if flush:
        z5, z95 = np.percentile(flush["pts"][:, 2], [5, 95])
        m("03_flush_control_height", (z5 + z95) / 2, (z95 - z5) / 4,
          "centre of the flush-plate points (button sits at the plate centre)",
          "assessor: measure to the centre of the flush button")
    else:
        m("03_flush_control_height", None, 0, "no flush plate candidate", "unable to assess")

    if soap:
        # Assessor's clarification 3: floor to the dispenser's lowest point. p5, not the minimum: one stray point
        # below the dispenser would otherwise set the value.
        z0, z5 = np.percentile(soap["pts"][:, 2], [0, 5])
        m("04_soap_control_height", z5, max(z5 - z0, voxel),
          "lowest point of the soap dispenser (p5 of its points' heights)", "assessor: measure to the dispenser's lowest point")
    else:
        m("04_soap_control_height", None, 0, "no soap dispenser candidate", "unable to assess")

    if bar is not None and seat is not None:
        axis, rms = bar_axis(bar["pts"], bar["dir"], r["bar_radius_mm"])
        out["_bar_axis_mm"] = round(axis, 1)
        m("05_bar_above_seat", axis - seat, np.hypot(rms, u_seat),
          "bar axis (circle of the tube radius fitted to the tube points' cross-section) minus seat top "
          + ("(top of the closed lid, per the assessor)" if closed else "(measured: densest height layer of the WC points, lid raised)"),
          f"bar axis {axis:.0f} mm (fit rms {rms:.1f} mm), " + (f"closed-lid top {seat:.0f} mm" if closed else f"seat top {seat:.0f} mm"))
    else:
        m("05_bar_above_seat", None, 0, "no WC found" if seat is None else "no horizontal grab bar found", "unable to assess")
    return out


def bar_axis(pts, d, radius, half=40.0, step=1.0, clip=8.0):
    """Grab-bar axis height (mm) and fit rms: a circle of the known tube radius fitted to the points' cross-section.

    Cameras look down on the bar, so its points cover mostly the upper half of the tube and their mid-height sits
    ~radius/2 above the axis. Grid search over the centre; residuals clipped at `clip` so stray points don't drag it.
    The centre is kept at or below the points' median height: a near-flat top cap fits a circle hanging below it
    equally well, and the cameras only ever see the top.
    """
    h = np.cross([0.0, 0.0, 1.0], d)
    h /= np.linalg.norm(h)  # horizontal, across the bar
    q = np.c_[pts @ h, pts[:, 2]]
    c0 = np.median(q, 0)
    g = np.arange(-half, half + step / 2, step)
    C = c0 + np.stack(np.meshgrid(g, g[g <= 0], indexing="ij"), -1).reshape(-1, 2)
    res = np.abs(np.linalg.norm(q[None] - C[:, None], axis=2) - radius)
    cost = (np.minimum(res, clip) ** 2).mean(1)
    best = cost.argmin()
    return float(C[best, 1]), float(np.sqrt(cost[best]))


# ---------- driver ----------

def load(model_dir, scale_path, seg_dir):
    import pycolmap
    rec = pycolmap.Reconstruction(model_dir)
    S = json.loads(Path(scale_path).read_text())
    c0, n, s = np.array(S["floor"]["point"]), np.array(S["floor"]["normal"]), S["mm_per_unit"]
    ids = np.array(list(rec.points3D.keys()))
    X = np.array([rec.points3D[i].xyz for i in ids])
    P, B = to_room(X, c0, n, s)
    cams = []
    for im in rec.images.values():
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = T.matrix()
        cams.append(-M[:, :3].T @ M[:, 3])
    C, _ = to_room(np.array(cams), c0, n, s)
    lab = json.loads((Path(seg_dir) / "points.json").read_text())
    idx = {int(i): k for k, i in enumerate(ids)}
    groups = np.array([None] * len(ids), object)
    votes = np.zeros(len(ids))
    for pid, v in lab.items():
        groups[idx[int(pid)]] = v["group"]
        votes[idx[int(pid)]] = v["votes"][v["group"]]
    to_model = lambda Pm: c0 + (Pm / s) @ B
    return rec, P, C, groups, votes, S, to_model


def run(cfg, model_dir, scale_path, seg_dir, out):
    r = cfg["elements"]
    rec, P, C, groups, votes, S, to_model = load(model_dir, scale_path, seg_dir)
    walls = orient_walls(manhattan(fit_walls(P)), C)
    for w in walls:  # for bounds_room
        w["n_behind"] = int((signed_dist(P, w) < -30).sum())
    bad = ghosts(P, walls)
    keep = ~bad & (groups != None)  # noqa: E711
    cands = candidates(P[keep], groups[keep], votes[keep], walls)

    wc = pick_wc(cands, r)  # None -> the checks that need it report unable_to_assess
    rear, rear_wall, side = wall_roles(walls, wc)
    basin = pick_basin(cands, r)
    flush = nearest(wall_mounted(cands.get("flush", []), r), wc)
    soap = nearest(wall_mounted(cands.get("soap", []), r), basin)
    bar = None
    if side is not None:
        lines = horizontal_lines(P[keep & (groups == "bar")], r["bar_min_len_mm"])
        lines = [L for L in lines if abs(L["dir"][:2] @ side["normal"]) < 0.26]  # parallel to the side wall (±15°)
        bar = min(lines, key=lambda L: abs(np.median(signed_dist(L["pts"], side)))) if lines else None

    # WC visual hull in a box in front of the rear surface, beside the side wall
    hull, n_views = None, 0
    if wc is not None:
        inst = json.loads((Path(seg_dir) / "instances.json").read_text())
        c = np.array(wc["centroid"])
        roi = (np.r_[c[:2] - 700, 0], np.r_[c[:2] + 700, r["wc_top_mm"][1] + 100])
        hull, n_views = visual_hull(rec, inst, to_model, roi, r["voxel_mm"], wc["pts"])
        if rear is not None:
            hull = hull[signed_dist(hull, rear) > 0]  # nothing behind the surface the WC is fixed to

    res = measure(hull, wc, flush, soap, bar, rear, rear_wall, side, r, S["rel_sigma"], r["voxel_mm"])
    res["_transform"] = {"c0": S["floor"]["point"], "B": to_room(np.zeros((1, 3)), np.array(S["floor"]["point"]),
                                                              np.array(S["floor"]["normal"]), 1.0)[1].tolist(),
                          "mm_per_unit": S["mm_per_unit"], "rel_sigma": S["rel_sigma"]}
    plane = lambda w: None if w is None else {"normal": w["normal"].tolist(), "d": w["d"]}
    res["_frame"] = {"rear": plane(rear), "rear_wall": plane(rear_wall), "side": plane(side),
                     "rear_to_wall_mm": None if rear is None else round(abs(rear["d"] - rear_wall["d"]), 1),
                     "hull_views": n_views, "hull_voxels": 0 if hull is None else int(len(hull)),
                     "ghost_points": int(bad.sum())}
    strip = lambda c: None if c is None else {k: v for k, v in c.items() if k != "pts"}
    res["_elements"] = {"wc_seed": strip(wc), "basin": strip(basin), "flush": strip(flush), "soap": strip(soap),
                        "bar": None if bar is None else {"n_pts": len(bar["pts"]), "dir": bar["dir"].round(3).tolist(),
                                                         "length_mm": round(float(np.ptp(bar["pts"] @ bar["dir"])), 1)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "measurements.json").write_text(json.dumps(res, indent=1, default=float))
    pts = {}
    if "_wc" in res:
        top = res["_wc"]["top_mm"]
        pts["wc_seed"] = wc["pts"]
        if hull is not None and len(hull):
            pts["wc_hull_band"] = hull[(hull[:, 2] > top - r["hull_band_mm"]) & (hull[:, 2] <= top)]
    for k, c in {"basin": basin, "flush": flush, "soap": soap, "bar": bar}.items():
        if c is not None:
            pts[k] = c["pts"]
    np.savez_compressed(out / "elements.npz", **pts)  # room-frame mm, for evidence images
    return res


if __name__ == "__main__":
    cfg = tomllib.loads(Path(sys.argv[1]).read_text())
    res = run(cfg, *sys.argv[2:5], Path(sys.argv[5]))
    for k, v in res.items():
        print(k, json.dumps(v, default=float))
