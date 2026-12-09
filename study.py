"""Robustness study: rerun the whole pipeline from scratch on random photo subsets and report the spread per check.

Usage: python study.py [n_runs=5] [fraction=0.8] [dataset.toml] [out_dir=out/study]

Each run gets its own reconstruction, scale, labels, geometry and verdicts. Only the YOLOE masks are reused from
out/segment/instances.json when it exists (they are per photo, so a subset's are exact); otherwise run.py detects.
"""
import json, random, re, subprocess, sys
from pathlib import Path
import numpy as np

n, frac, ds, out = (sys.argv[1:] + ["5", "0.8", "config/dataset.toml", "out/study"][len(sys.argv) - 1:])[:4]
n, frac, out = int(n), float(frac), Path(out)
cfg_text = Path(ds).read_text()
img_dir = Path(re.search(r'^dir\s*=\s*"(.*)"', cfg_text, re.M).group(1)).resolve()
photos = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
cached = Path("out/segment/instances.json")
inst = json.loads(cached.read_text()) if cached.exists() else None

runs = []
for i in range(n):
    d = (out / str(i)).resolve()
    pick = sorted(random.Random(i).sample(photos, round(frac * len(photos))))
    if not (d / "results.json").exists():
        (d / "images").mkdir(parents=True, exist_ok=True)
        for p in pick:
            if not (d / "images" / p).exists():
                (d / "images" / p).symlink_to(img_dir / p)
        (d / "dataset.toml").write_text(re.sub(r'^dir\s*=.*$', f'dir = "{d / "images"}"', cfg_text, count=1, flags=re.M))
        if inst:  # point_ids belong to the full model; stage 3b recomputes them
            (d / "segment").mkdir(exist_ok=True)
            (d / "segment" / "instances.json").write_text(json.dumps(
                {p: {**inst[p], "masks": [{k: v for k, v in m.items() if k != "point_ids"} for m in inst[p]["masks"]]}
                 for p in pick if p in inst}))
        print(f"== run {i}: {len(pick)} of {len(photos)} photos", flush=True)
        subprocess.run([sys.executable, "run.py", str(d / "dataset.toml"), "config/rules.toml", str(d)], check=True)
    runs.append({c["id"]: c for c in json.loads((d / "results.json").read_text())["checks"]})

summary = {}
print(f"\n| Check | {' | '.join(f'run {i}' for i in range(n))} | spread (max − min) | std | outcomes |")
print("|---|" + "---|" * (n + 3))
for cid in runs[0]:
    v = [r[cid]["value"] for r in runs]
    ok = [x for x in v if x is not None]
    outs = sorted({r[cid]["outcome"] + (" (review)" if r[cid]["near_threshold"] else "") for r in runs})
    spread, std = (max(ok) - min(ok), float(np.std(ok))) if ok else (None, None)
    summary[cid] = {"values": v, "spread_mm": spread, "std_mm": std, "outcomes": outs}
    cells = " | ".join("—" if x is None else f"{x:.0f}" for x in v)
    print(f"| {cid} | {cells} | {'—' if spread is None else f'{spread:.0f}'} | {'—' if std is None else f'{std:.1f}'} | {', '.join(outs)} |")
(out / "summary.json").write_text(json.dumps({"runs": n, "fraction": frac, "checks": summary}, indent=1))
