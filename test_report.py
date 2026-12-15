"""Decision rule checks. Run: python test_report.py"""
import numpy as np
from report import judge, dimensions, sd, draw_dim, RED

assert judge(470, 5, 460, 480) == ("pass", False, 10)              # interval inside
assert judge(449, 8, 460, 480) == ("fail", False, -11)             # interval [441, 457] fully below
assert judge(285, 12, 280, 300) == ("pass", True, 5)               # straddles 280, point estimate inside
assert judge(455, 8, 460, 480) == ("fail", True, -5)               # straddles 460, point estimate outside
assert judge(800, 9, 750, None) == ("pass", False, 50)             # one-sided limit
assert judge(492, 9, 750, None) == ("fail", False, -258)
assert judge(None, 0, 460, 480) == ("unable_to_assess", False, None)
assert judge(285, 12, 280, 300, k=0) == ("pass", False, 5)         # k=0: point estimate only

# 3D dimension lines: each is as long as its value; 01 starts on the side wall, 02 on the rear surface.
# Rotated room: side wall n·p = 100, rear surface ⟂ to it; WC box centred 470 mm off the side wall.
th = np.radians(30); ns, nr = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
F = {"side": {"normal": ns.tolist(), "d": 100.0}, "rear": {"normal": nr.tolist(), "d": -50.0}}
g = np.random.default_rng(0).uniform([-180, 0], [180, 500], (500, 2))  # across, out from rear
wc = np.c_[(100 + 470 + g[:, :1]) * ns + (-50 + g[:, 1:]) * nr, np.full(500, 480.0)]
E = {"wc_hull_band": wc, "flush": np.array([[0, 0, 1000.0], [10, 10, 1020]]), "bar": np.array([[5, 5, 760.0], [600, 5, 760]])}
M = {"_wc": {"top_mm": 480.0, "lid": "closed"}, "_bar_axis_mm": 760.0}
rows = [{"id": i, "title": i, "value": v, "u": 5, "outcome": "pass", "near_threshold": False, "limit": {}}
        for i, v in (("01", 470.0), ("02", 500.0), ("03", 1010.0), ("04", None), ("05", 290.0))]
D = {d["id"]: d for d in dimensions(E, F, M, rows)}
assert sorted(D) == ["01", "02", "03", "05"], D.keys()  # 04 has no value -> no line
for i, d in D.items():
    assert abs(np.linalg.norm(np.subtract(d["to"], d["from"])) - d["value"]) < 0.2, (i, d)
assert abs(sd(np.array(D["01"]["from"]), F["side"])) < 0.2 and abs(sd(np.array(D["02"]["from"]), F["rear"])) < 0.2
assert D["05"]["to"][2] == 760.0 and D["03"]["from"][2] == 0
# A fitting behind the rear surface (flush plate on the wall behind a ledge): its floor point would be inside the
# ledge, so the line moves forward onto the rear surface, keeps its length, and remembers the fitting as its anchor
E2 = {**E, "flush": np.array([[*(-120 * nr + 300 * ns), 1000.0], [*(-120 * nr + 300 * ns), 1020.0]])}
d3 = {d["id"]: d for d in dimensions(E2, F, M, rows)}["03"]
assert abs(sd(np.array(d3["from"]), F["rear"])) < 0.2 and d3["from"][2] == 0 and d3["to"][2] == 1010.0, d3
assert abs(sd(np.array(d3["anchor"]), F["rear"]) + 70) < 0.2 and "anchor" not in D["03"], d3

# Photo dimension: arrow from a to b in the dimension colour, ticks across both ends, nothing drawn far away
img = np.zeros((800, 800, 3), np.uint8)
draw_dim(img, (400, 600), (400, 200), "05: 268 mm", ("seat top", "bar axis"), RED)
red = lambda x, y: tuple(img[y, x]) == RED
assert red(400, 400) and red(400, 600) and red(400, 200), "arrow"
assert red(350, 600) and red(450, 200), "end ticks"
assert not img[20:80, 20:80].any(), "stray paint"
print("test_report: all checks passed")
