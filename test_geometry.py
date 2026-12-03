"""Synthetic room with known dimensions: stage-4 geometry must recover them. Run: python test_geometry.py"""
import numpy as np
from geometry import (fit_walls, orient_walls, manhattan, signed_dist, horizontal_lines, connected_to, measure,
                      bar_axis, wall_roles)

rng = np.random.default_rng(0)
U = lambda lo, hi, n: rng.uniform(lo, hi, n)

# room 1700 x 1800 mm, rotated 30° in plan; rear wall y=0, side wall x=0 (room frame mm, z up)
th = np.radians(30)
Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
rear = np.c_[U(0, 1700, 800), rng.normal(0, 2, 800), U(0, 2400, 800)]
side = np.c_[rng.normal(0, 2, 800), U(0, 1800, 800), U(0, 2400, 800)]
far_x = np.c_[1700 + rng.normal(0, 2, 500), U(0, 1800, 500), U(0, 2400, 500)]
far_y = np.c_[U(0, 1700, 500), 1800 + rng.normal(0, 2, 500), U(0, 2400, 500)]
P = np.r_[rear, side, far_x, far_y] @ Rz.T
cams = np.c_[U(400, 1300, 40), U(500, 1400, 40), U(1100, 1500, 40)] @ Rz.T

walls = orient_walls(manhattan(fit_walls(P)), cams)
assert len(walls) == 4, len(walls)
w_rear = min(walls, key=lambda w: abs(signed_dist(np.array([850, 0, 0]) @ Rz.T, w)))
w_side = min(walls, key=lambda w: abs(signed_dist(np.array([0, 900, 0]) @ Rz.T, w)))
assert abs(signed_dist(np.array([500, 700, 0]) @ Rz.T, w_rear) - 700) < 3
assert abs(signed_dist(np.array([500, 700, 0]) @ Rz.T, w_side) - 500) < 3

# horizontal grab bar along the side wall at axis z=750, 32 mm tube, 900 mm long; points on its upper half
t = U(100, 1000, 300); a = U(0, np.pi, 300)
bar = np.c_[60 + 16 * np.cos(a), t, 750 + 16 * np.sin(a)] @ Rz.T
lines = horizontal_lines(bar, 300)
assert lines and np.ptp(lines[0]["pts"] @ lines[0]["dir"]) > 800

# WC as a voxel box: centreline 470 from side wall, front 760 from rear wall, lid top 480
H = np.stack(np.meshgrid(np.arange(290, 651, 5.0), np.arange(200, 761, 5.0), np.arange(360, 481, 5.0),
                         indexing="ij"), -1).reshape(-1, 3) @ Rz.T
seed = {"pts": np.c_[U(300, 640, 40), U(250, 700, 40), np.full(40, 480.0)] @ Rz.T}
flush = {"pts": np.c_[np.full(200, 5.0), U(400, 600, 200), U(900, 1100, 200)] @ Rz.T}
soap = {"pts": np.c_[np.full(200, 5.0), U(1300, 1400, 200), U(950, 1150, 200)] @ Rz.T}
cfg = {"lid_thickness_mm": 20, "lid_thickness_sigma_mm": 5, "soap_control_frac": 0.25, "bar_radius_mm": 16,
       "hull_band_mm": 120}
m = measure(H, seed, flush, soap, lines[0], w_rear, w_rear, w_side, cfg, 0.0, 5)
expect = {"01_wc_centreline_to_side_wall": 470, "02_wc_front_to_rear_wall": 760, "03_flush_control_height": 1000,
          "04_soap_control_height": 1000, "05_bar_above_seat": 750 - 460}
for k, v in expect.items():
    got = m[k]["value_mm"]
    assert abs(got - v) <= 6, (k, got, v)

# bar axis from the tube's upper half only: noisy points and stray outliers must not pull it toward the top
noisy = np.r_[bar + rng.normal(0, 2, bar.shape), np.c_[U(55, 75, 15), U(100, 1000, 15), U(770, 790, 15)] @ Rz.T]
axis, rms = bar_axis(noisy, lines[0]["dir"], 16)
assert abs(axis - 750) <= 2 and rms < 6, (axis, rms)

# missing pieces give unable_to_assess with a reason, never a crash
w_far_y = next(w for w in walls if abs(signed_dist(np.array([850, 1800, 0]) @ Rz.T, w)) < 5)
wc_c = {"centroid": (np.array([470, 480, 400]) @ Rz.T).tolist()}
assert wall_roles(walls, None, "ledge") == (None, None, None)
assert wall_roles([w_rear, w_far_y], wc_c, "ledge")[2] is None  # no wall perpendicular to the rear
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
