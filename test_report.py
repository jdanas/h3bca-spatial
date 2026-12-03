"""Decision rule checks. Run: python test_report.py"""
from report import judge

assert judge(470, 5, 460, 480) == ("pass", False, 10)              # interval inside
assert judge(449, 8, 460, 480) == ("fail", False, -11)             # interval [441, 457] fully below
assert judge(285, 12, 280, 300) == ("pass", True, 5)               # straddles 280, point estimate inside
assert judge(455, 8, 460, 480) == ("fail", True, -5)               # straddles 460, point estimate outside
assert judge(800, 9, 750, None) == ("pass", False, 50)             # one-sided limit
assert judge(492, 9, 750, None) == ("fail", False, -258)
assert judge(None, 0, 460, 480) == ("unable_to_assess", False, None)
assert judge(285, 12, 280, 300, k=0) == ("pass", False, 5)         # k=0: point estimate only
print("test_report: all checks passed")
