"""Synthetic room with known dimensions: stage-4 geometry must recover them. Run: python test_geometry.py"""
import numpy as np
from geometry import (fit_walls, orient_walls, manhattan, signed_dist, horizontal_lines, connected_to, measure,
                      bar_axis, wall_roles, pick_wc, ghosts)

rng = np.random.default_rng(0)
U = lambda lo, hi, n: rng.uniform(lo, hi, n)
th = np.radians(30)
Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
cfg = {"lid": "closed", "bar_radius_mm": 16, "hull_band_mm": 120, "wc_top_mm": [350, 550]}
expect = {"01_wc_centreline_to_side_wall": 470, "02_wc_front_to_rear_wall": 760, "03_flush_control_height": 1000,
          "04_soap_control_height": 960,  # lowest point: p5 of heights uniform on 950-1150
          "05_bar_above_seat": 750 - 480}  # from the top of the closed lid (480), no lid thickness subtracted


def check(m, expect):
    for k, v in expect.items():
        got = m[k]["value_mm"]
        assert got is not None and abs(got - v) <= 6, (k, got, v)


def room(mirror):
    """Room 1700 x 1800 mm, rotated 30° in plan; rear wall y=0, side wall x=0 (room frame mm, z up).
    mirror=True puts the room, WC and grab bar on the other side of the side wall (left- vs right-handed layout)."""
    T = Rz @ np.diag([-1.0 if mirror else 1.0, 1, 1])
    to = lambda X: np.asarray(X, float) @ T.T
    rear = np.c_[U(0, 1700, 800), rng.normal(0, 2, 800), U(0, 2400, 800)]
    side = np.c_[rng.normal(0, 2, 800), U(0, 1800, 800), U(0, 2400, 800)]
    far_x = np.c_[1700 + rng.normal(0, 2, 500), U(0, 1800, 500), U(0, 2400, 500)]
    far_y = np.c_[U(0, 1700, 500), 1800 + rng.normal(0, 2, 500), U(0, 2400, 500)]
    cams = to(np.c_[U(400, 1300, 40), U(500, 1400, 40), U(1100, 1500, 40)])
    walls = orient_walls(manhattan(fit_walls(to(np.r_[rear, side, far_x, far_y]))), cams)
    assert len(walls) == 4, len(walls)
    # horizontal grab bar along the side wall at axis z=750, 32 mm tube, 900 mm long; points on its upper half
    t = U(100, 1000, 300); a = U(0, np.pi, 300)
    bar = to(np.c_[60 + 16 * np.cos(a), t, 750 + 16 * np.sin(a)])
    # WC as a voxel box fixed to the rear wall: centreline 470 from side wall, front 760 from rear wall, lid top 480
    H = to(np.stack(np.meshgrid(np.arange(290, 651, 5.0), np.arange(0, 761, 5.0), np.arange(360, 481, 5.0),
                                indexing="ij"), -1).reshape(-1, 3))
    seed = {"pts": to(np.c_[U(300, 640, 40), U(20, 740, 40), np.full(40, 480.0)]),
            "centroid": to([470, 380, 420]).tolist()}
    flush = {"pts": to(np.c_[np.full(200, 5.0), U(400, 600, 200), U(900, 1100, 200)])}
    soap = {"pts": to(np.c_[np.full(200, 5.0), U(1300, 1400, 200), U(950, 1150, 200)])}
    return to, walls, bar, H, seed, flush, soap


# a) both hands of the same room recover all five checks through wall_roles, as the pipeline does
for mirror in (False, True):
    to, walls, bar, H, seed, flush, soap = room(mirror)
    rear, rear_wall, side = wall_roles(walls, seed)
    assert rear is rear_wall, "no ledge: the rear surface is the wall itself"
    assert abs(signed_dist(to([500, 700, 0]), rear) - 700) < 3 and abs(signed_dist(to([500, 700, 0]), side) - 500) < 3
    lines = horizontal_lines(bar, 300)
    assert lines and np.ptp(lines[0]["pts"] @ lines[0]["dir"]) > 800
    m = measure(H, seed, flush, soap, lines[0], rear, rear_wall, side, cfg, 0.0, 5)
    check(m, expect)
    assert m["02_wc_front_to_rear_wall"]["note"] == "", "no ledge: no second rear value"

# b) a boxed-in ledge 194 mm in front of the tiled wall becomes the rear surface; the tiled-wall value goes in the note
to, walls, bar, H, seed, flush, soap = room(False)
w_rear = min(walls, key=lambda w: abs(signed_dist(to([850, 0, 0]), w)))
ledge = {**w_rear, "d": w_rear["d"] + 194, "z_range": (0.0, 1000.0)}
rear, rear_wall, side = wall_roles(walls + [ledge], seed)
assert rear is ledge and rear_wall is w_rear, (rear, rear_wall)
H_ledge = H[signed_dist(H, ledge) > 0]  # the pipeline cuts the hull behind the rear surface
m = measure(H_ledge, seed, flush, soap, horizontal_lines(bar, 300)[0], rear, rear_wall, side, cfg, 0.0, 5)
assert abs(m["02_wc_front_to_rear_wall"]["value_mm"] - (760 - 194)) <= 6, m["02_wc_front_to_rear_wall"]
assert "760 mm" in m["02_wc_front_to_rear_wall"]["note"] or "761 mm" in m["02_wc_front_to_rear_wall"]["note"]

# deep pan: front 1000 mm from the rear wall puts the WC's centre (500) further from the rear wall than from the side
# wall (470); the rear surface must still be the wall the WC is fixed to, not the side wall
deep = {"pts": to(np.c_[U(300, 640, 40), U(20, 980, 40), np.full(40, 480.0)]), "centroid": to([470, 500, 420]).tolist()}
rear_d, _, side_d = wall_roles(walls, deep)
assert rear_d is w_rear and abs(signed_dist(to([470, 500, 0]), side_d) - 470) < 3, "deep pan swapped rear and side"

# a short plane fitted through the grab bar (60 mm in front of the side wall, the wall's points behind it) is nearer
# the WC than the side wall but must not become the side wall
w_side = min(walls, key=lambda w: abs(signed_dist(to([0, 900, 0]), w)))
bar_plane = {**w_side, "d": w_side["d"] + 60, "n_pts": 90, "n_behind": 700, "z_range": (740.0, 880.0)}
assert wall_roles([bar_plane] + walls, seed)[2] is w_side, "grab bar plane taken as the side wall"
# a ledge front whose stray inliers span 1650 mm in height still has the rear wall behind it: a plate mounted on the
# rear wall is not a ghost of it
w_rear = min(walls, key=lambda w: abs(signed_dist(to([850, 0, 0]), w)))
ledge_tall = {**w_rear, "d": w_rear["d"] + 194, "n_pts": 200, "n_behind": 1300, "z_range": (160.0, 1810.0)}
on_rear = to(np.c_[U(400, 600, 50), np.full(50, 5.0), U(900, 1100, 50)])
assert not ghosts(on_rear, walls + [ledge_tall]).any(), "plate on the rear wall dropped as a ghost of the ledge front"

# c) raised lid: the seat top (440) is measured from the densest height layer, not the top of the WC points.
# The lid stands up at the back, 440-840 mm high; the hull is cut at the seat, so the raised lid does not enter the band.
lid_up = to(np.c_[U(300, 640, 30), U(200, 220, 30), U(440, 840, 30)])
seat_pts = to(np.c_[U(300, 640, 40), U(20, 740, 40), 440 + rng.normal(0, 1, 40)])
seed_up = {"pts": np.r_[seat_pts, lid_up], "centroid": seed["centroid"]}
H_up = np.r_[H[H[:, 2] <= 440],  # the room rotates about z only, so heights are unchanged
             to(np.stack(np.meshgrid(np.arange(290, 651, 5.0), np.arange(200, 231, 5.0), np.arange(445, 841, 5.0),
                                     indexing="ij"), -1).reshape(-1, 3))]
raised = {**cfg, "lid": "raised"}
m = measure(H_up, seed_up, flush, soap, horizontal_lines(bar, 300)[0], rear_wall, rear_wall, side, raised, 0.0, 5)
check(m, {**expect, "05_bar_above_seat": 750 - 440})
assert "lid raised" in m["05_bar_above_seat"]["method"]
# the raised-lid WC's 95th-percentile height is far above wc_top_mm, so only lid = "raised" picks it
cand = {"ceramic": [{"pts": seed_up["pts"], "z": [0, 0, float(np.percentile(seed_up["pts"][:, 2], 95))], "support": 9}]}
assert pick_wc(cand, cfg) is None and pick_wc(cand, raised) is not None
try:
    pick_wc(cand, {**cfg, "lid": "rasied"})
    raise AssertionError("a misspelt lid setting must fail loudly")
except ValueError:
    pass

# bar axis from the tube's upper half only: noisy points and stray outliers must not pull it toward the top
to, walls, bar, H, seed, flush, soap = room(False)
lines = horizontal_lines(bar, 300)
noisy = np.r_[bar + rng.normal(0, 2, bar.shape), to(np.c_[U(55, 75, 15), U(100, 1000, 15), U(770, 790, 15)])]
axis, rms = bar_axis(noisy, lines[0]["dir"], 16)
assert abs(axis - 750) <= 2 and rms < 6, (axis, rms)

# missing pieces give unable_to_assess with a reason, never a crash
w_rear = min(walls, key=lambda w: abs(signed_dist(to([850, 0, 0]), w)))
w_far_y = next(w for w in walls if abs(signed_dist(to([850, 1800, 0]), w)) < 5)
assert wall_roles(walls, None) == (None, None, None)
assert wall_roles([w_rear, w_far_y], seed)[2] is None  # no wall perpendicular to the rear
m = measure(H, seed, flush, soap, lines[0], w_rear, w_rear, None, cfg, 0.0, 5)
assert m["01_wc_centreline_to_side_wall"]["value_mm"] is None and "side wall" in m["01_wc_centreline_to_side_wall"]["method"]
assert abs(m["02_wc_front_to_rear_wall"]["value_mm"] - 760) <= 6
m = measure(None, None, flush, soap, None, None, None, None, cfg, 0.0, 5)
for k in ("01_wc_centreline_to_side_wall", "02_wc_front_to_rear_wall", "05_bar_above_seat"):
    assert m[k]["value_mm"] is None and m[k]["method"] == "no WC found", (k, m[k])
assert m["03_flush_control_height"]["value_mm"] is not None and m["04_soap_control_height"]["value_mm"] is not None

# flood fill keeps only the component touching the seed
g = np.zeros((10, 10, 10), bool); g[1:4, 1:4, 1:4] = True; g[6:9, 6:9, 6:9] = True
axes = [np.arange(10.0)] * 3
kept = connected_to(g, axes, np.array([[2.0, 2.0, 2.0]]))
assert kept.sum() == 27

print("test_geometry: all checks passed")
