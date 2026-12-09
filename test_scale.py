"""Synthetic checks for scale.py with known answers. Run: python test_scale.py"""
import numpy as np
from scale import fit_floor, rays_to_plane, square_size, grid_residual, solve_scale

rng = np.random.default_rng(1)

# room: floor z=0, wall x=0, ceiling z=2.5, plus a tabletop z=0.8 (must not win: not the lowest)
floor = np.c_[rng.uniform(0, 2, 600), rng.uniform(0, 2, 600), rng.normal(0, 0.002, 600)]
wall = np.c_[rng.normal(0, 0.002, 400), rng.uniform(0, 2, 400), rng.uniform(0, 2.5, 400)]
ceil = np.c_[rng.uniform(0, 2, 400), rng.uniform(0, 2, 400), 2.5 + rng.normal(0, 0.002, 400)]
table = np.c_[rng.uniform(1, 1.5, 300), rng.uniform(1, 1.5, 300), 0.8 + rng.normal(0, 0.002, 300)]
X = np.r_[floor, wall, ceil, table]
up = np.array([0.1, 0.05, 1.0]); up /= np.linalg.norm(up)  # camera-up is ~6 deg off true vertical
c0, n = fit_floor(X, up)
assert abs(c0[2]) < 0.01 and n[2] > 0.999, (c0, n)

# a few points below the floor (drain, reflections) must not tilt it: a plane through one of them and a strip of
# floor used to count as "lower" than the floor itself (7 deg off on a real GLOMAP run, room walls skewed to 84 deg)
low = np.c_[rng.uniform(0, 2, 30), rng.uniform(0, 2, 30), rng.uniform(-0.3, -0.05, 30)]
for s in range(5):
    c0, n = fit_floor(np.r_[X, low], up, seed=s)
    assert abs(c0[2]) < 0.01 and n[2] > 0.999, (s, c0, n)

# board on the floor, 20 mm squares, 3x7 inner corners, seen obliquely from a camera at 1.3 m
sq = 0.02
grid = np.array([[[0.6 + i * sq, 0.4 + j * sq, 0.0] for i in range(3)] for j in range(7)])
o = np.array([1.5, -0.5, 1.3])
d = (grid.reshape(-1, 3) - o) * rng.uniform(0.5, 2, (21, 1))  # ray lengths arbitrary
P = rays_to_plane(o, d, c0, n).reshape(7, 3, 3)
s, cv = square_size(P)
assert abs(s - sq) / sq < 0.005 and cv < 0.01, (s, cv)

# board top 40 mm above the floor fit: lifting onto the floor inflates squares ~3%, onto the board height doesn't
raised = grid + [0, 0, 0.04]
d = raised.reshape(-1, 3) - o
s_floor, _ = square_size(rays_to_plane(o, d, c0, n).reshape(7, 3, 3))
s_board, _ = square_size(rays_to_plane(o, d, c0 + n * 0.04, n).reshape(7, 3, 3))
assert s_floor / sq > 1.025 and abs(s_board - sq) / sq < 0.005, (s_floor, s_board)

# no sparse points on the board: the configured 40 mm lift (needs the scale itself, solved by iteration) recovers it.
# World units are metres here, so the true answer is 1000 mm/unit for 20 mm squares.
v = [(o, d, (7, 3), None)]
s_cfg, _ = solve_scale(v, 20.0, 40.0, c0, n)
s_zero, _ = solve_scale(v, 20.0, 0.0, c0, n)
s_pts, _ = solve_scale([(o, d, (7, 3), 0.04)], 20.0, 999.0, c0, n)  # measured height wins over the config value
assert abs(s_cfg - 1000) < 5 and s_zero < 975 and abs(s_pts - 1000) < 5, (s_cfg, s_zero, s_pts)

# grid check: a projected perfect grid passes, a scrambled one fails
C = np.array([[[100 + 50 * i + 3 * j, 200 + 40 * j] for i in range(3)] for j in range(7)], float)
assert grid_residual(C) < 0.01
bad = C.copy(); bad[3, 1] += [20, -15]
assert grid_residual(bad) > 0.05

print("test_scale: all checks passed")
