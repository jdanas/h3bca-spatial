"""Stage 2: metric scale from a chessboard lying on the floor.

Usage: python scale.py <dataset.toml> <sparse_model_dir> <out.json>

Each valid chessboard view: corner pixels -> camera rays -> intersect with a plane parallel to the RANSAC floor,
lifted to the board's height -> mean square size in model units. mm_per_unit = square_mm / mean over views.
Board height: median of the sparse points on the board if there are >= min_board_points, else the configured
board_top_above_floor_mm (with its sigma added to the uncertainty). Only a few points ever land on a plain board,
and which ones depends on the photo set, so the configured value is what keeps subsets consistent.
"""
import json, sys, time, tomllib
from pathlib import Path
import cv2, numpy as np

cv2.setNumThreads(4)  # keep a laptop usable


def pose(im):
    """World->camera rotation R (3x3) and translation t (3,) of a pycolmap Image."""
    T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    M = T.matrix()
    return M[:, :3], M[:, 3]


def camera_up(Rs):
    """Average world 'up' from camera rotations: image y points down, people hold phones upright."""
    up = -np.mean([R[1] for R in Rs], 0)
    return up / np.linalg.norm(up)


def fit_floor(X, up, max_tilt_deg=15, iters=3000, tol_frac=0.005, min_frac=0.03, max_below=0.02, seed=0):
    """Best-supported plane within max_tilt_deg of up that has almost nothing below it (<= max_below of all points:
    drains, noise). A tabletop has the floor below it; a plane tilted through the floor has half the floor below it.
    (Ranking by height instead let a 7 deg plane with 331 inliers beat the floor's 886 on one GLOMAP run, which
    skewed the room frame's walls to 84 deg and lost the side wall.) Returns (point, unit normal toward up)."""
    # ponytail: 2% below-floor budget; a glossy floor that reflects more points than that needs a larger max_below
    rng = np.random.default_rng(seed)
    tol = tol_frac * np.ptp(X @ up)
    best = None  # inlier mask
    for _ in range(iters):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n = n / np.linalg.norm(n) * np.sign(n @ up)
        if n @ up < np.cos(np.radians(max_tilt_deg)):
            continue
        dist = (X - a) @ n
        inl = np.abs(dist) < tol
        if inl.sum() < min_frac * len(X) or (dist < -tol).mean() > max_below:
            continue
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        raise RuntimeError("no floor plane found")
    P = X[best]
    c0 = P.mean(0)
    n = np.linalg.svd(P - c0)[2][-1]
    return c0, n * np.sign(n @ up)


def grid_residual(C):
    """Max deviation of corners from a homography-fitted perfect grid, in squares (0 = perfect)."""
    ideal = np.array([[x, y] for y in range(C.shape[0]) for x in range(C.shape[1])], np.float32)
    H, _ = cv2.findHomography(ideal, C.reshape(-1, 2).astype(np.float32))
    proj = cv2.perspectiveTransform(ideal[None], H)[0]
    sq = np.linalg.norm(np.diff(C, axis=1), axis=-1).mean()
    return np.linalg.norm(proj - C.reshape(-1, 2), axis=1).max() / sq


def detect_board(path, pattern, max_residual):
    """Full-pattern chessboard corners (rows x cols x 2, full-res pixels) or None. Detects at half size, refines at full."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for flags in (cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE, cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE):
        ok, c = cv2.findChessboardCornersSB(small, tuple(pattern), flags=flags)
        if not ok:
            continue
        c = cv2.cornerSubPix(g, (c * 2).astype(np.float32), (7, 7), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))
        C = c.reshape(pattern[1], pattern[0], 2)
        if grid_residual(C) < max_residual:  # rejects drains/tiles the detector accepts
            return C
    return None


def rays_to_plane(o, d, c0, n):
    """Intersect rays o + s*d (d: Nx3) with plane (c0, n)."""
    return o + (((c0 - o) @ n) / (d @ n))[:, None] * d


def square_size(P):
    """Mean edge length and its coefficient of variation for a rows x cols x 3 corner grid."""
    e = np.concatenate([np.linalg.norm(np.diff(P, axis=0), axis=-1).ravel(),
                        np.linalg.norm(np.diff(P, axis=1), axis=-1).ravel()])
    return e.mean(), e.std() / e.mean()


def board_height(rec, im, px, sq_px, c0, n):
    """(median height above the floor plane of the sparse 3D points seen on the board in this view or None, count)."""
    hull = cv2.convexHull(px.astype(np.float32))
    on = [rec.points3D[p.point3D_id].xyz for p in im.points2D if p.has_point3D()
          and cv2.pointPolygonTest(hull, (float(p.xy[0]), float(p.xy[1])), True) > -0.5 * sq_px]
    return (float(np.median((np.array(on) - c0) @ n)) if on else None), len(on)


def solve_scale(views, square_mm, offset_mm, c0, n, iters=5):
    """mm_per_unit from views [(o, d, shape, h_units or None)]. A view with h None is lifted by offset_mm, which needs
    the scale itself (offset_units = offset_mm / mm_per_unit): fixed-point iteration, converges in ~3 steps
    because the lift moves the scale by only a few %. Returns (mm_per_unit, per-view square sizes in units)."""
    s = None
    for _ in range(iters):
        q = []
        for o, d, shape, h in views:
            lift = h if h is not None else (offset_mm / s if s else 0.0)
            q.append(square_size(rays_to_plane(o, d, c0 + n * lift, n).reshape(*shape, 3)))
        s = square_mm / np.mean([x[0] for x in q])
    return s, q


def measure_scale(cfg, rec):
    cb = cfg["chessboard"]
    if cb.get("on", "floor") != "floor":
        raise NotImplementedError("board must lie on the floor")  # ponytail: wall boards need a local plane fit
    img_dir = Path(cfg["images"]["dir"])
    ims = list(rec.images.values())
    X = np.array([p.xyz for p in rec.points3D.values()])
    up = camera_up([pose(im)[0] for im in ims])
    c0, n = fit_floor(X, up)

    min_pts = cb.get("min_board_points", 3)
    off_mm, off_sigma = cb.get("board_top_above_floor_mm", 0.0), cb.get("board_top_above_floor_sigma_mm", 0.0)
    views, raw = {}, []
    for im in sorted(ims, key=lambda im: im.name):
        C = detect_board(img_dir / im.name, cb["inner_corners"], cb["max_grid_residual"])
        if C is None:
            continue
        R, t = pose(im)
        px = C.reshape(-1, 2).astype(np.float64)
        rays = rec.cameras[im.camera_id].cam_from_img(px)
        d = np.c_[rays, np.ones(len(rays))] @ R  # rows of R^T @ ray
        # Lift onto the board's own height, not the global floor fit: here the board top sits ~40 mm above it
        # (~20 mm floor fall toward the drain + ~20 mm board thickness), which made squares read 3.5% large.
        h, n_on = board_height(rec, im, px, np.median(np.linalg.norm(np.diff(C, axis=1), axis=2)), c0, n)
        raw.append((im.name, -R.T @ t, d, C, h if n_on >= min_pts else None, h, n_on))

    if not raw:
        raise RuntimeError("chessboard not found in any registered image")
    mm_per_unit, q = solve_scale([(o, d, C.shape[:2], h) for _, o, d, C, h, _, _ in raw], cb["square_mm"], off_mm, c0, n)
    off_rel = 0.0
    for (name, o, d, C, h, h_pts, n_on), (size, cv) in zip(raw, q):
        cam_mm = ((o - c0) @ n) * mm_per_unit - (off_mm if h is None else h * mm_per_unit)  # camera above board top
        if h is None:
            off_rel = max(off_rel, off_sigma / cam_mm)  # a lift error of sigma moves the scale by sigma / distance
        views[name] = {"square_units": size, "edge_cv": cv, "grid_residual": grid_residual(C),
                       "board_height_source": "points" if h is not None else "config",
                       "board_points": n_on, "board_height_points_mm": None if h_pts is None else h_pts * mm_per_unit,
                       "camera_above_board_mm": cam_mm}
    sizes = np.array([v["square_units"] for v in views.values()])
    spread = sizes.std() / sizes.mean() if len(sizes) > 1 else max(v["edge_cv"] for v in views.values())
    rel = float(np.sqrt((cb["square_mm_sigma"] / cb["square_mm"]) ** 2 + spread ** 2 + off_rel ** 2))
    tilt = float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))
    return {
        "mm_per_unit": mm_per_unit,
        "rel_sigma": rel,
        "square_mm": cb["square_mm"], "square_mm_sigma": cb["square_mm_sigma"],
        "cross_view_spread": float(spread),
        "views": views,
        "floor": {"point": c0.tolist(), "normal": n.tolist(), "tilt_vs_camera_up_deg": tilt},
        "up": up.tolist(),
        "warnings": (["only near-identical views may be used; spread understates error"] if len(views) < 3 else [])
                    + ([f"fewer than {min_pts} sparse points on the board: used board_top_above_floor_mm = {off_mm} ± {off_sigma}"]
                       if any(v["board_height_source"] == "config" for v in views.values()) else [])
                    + ([f"floor normal {tilt:.0f} deg from camera-up"] if tilt > 20 else []),
    }


if __name__ == "__main__":
    import pycolmap
    cfg = tomllib.loads(Path(sys.argv[1]).read_text())
    t = time.time()
    res = measure_scale(cfg, pycolmap.Reconstruction(sys.argv[2]))
    Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1, default=float))
    print(f"{len(res['views'])} board views: {list(res['views'])}")
    print(f"scale = {res['mm_per_unit']:.2f} mm/unit ± {res['rel_sigma'] * 100:.1f}%  ({time.time() - t:.0f}s)")
    for w in res["warnings"]:
        print("WARNING:", w)
