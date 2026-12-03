"""Run the whole pipeline: photos -> results.json / results.csv / evidence/.

Usage: python run.py [dataset.toml] [rules.toml] [out_dir]     (defaults: config/dataset.toml config/rules.toml out)

Each stage runs in its own process: torch (YOLOE) and pycolmap each bundle libomp and abort if loaded together.
Slow stages cache: delete out/colmap to redo reconstruction, out/segment/instances.json to redo detection.
"""
import subprocess, sys, time
from pathlib import Path

ds, rules, out = (sys.argv[1:] + ["config/dataset.toml", "config/rules.toml", "out"][len(sys.argv) - 1:])[:3]
o = Path(out)
model, seg, geo = o / "colmap/sparse/0", o / "segment", o / "geometry"
stages = [
    ("1 reconstruction", ["recon.py", ds, o / "colmap"]),
    ("2 chessboard scale", ["scale.py", ds, model, o / "scale.json"]),
    ("3a detection (YOLOE)", None if (seg / "instances.json").exists() else ["segment.py", "detect", ds, seg]),
    ("3b label 3D points", ["segment.py", "lift", ds, model, o / "scale.json", seg]),
    ("4 geometry", ["geometry.py", ds, model, o / "scale.json", seg, geo]),
    ("5 rules + evidence", ["report.py", rules, ds, model, seg, geo, o]),
]
for name, args in stages:
    if args is None:
        print(f"== stage {name}: cached")
        continue
    print(f"== stage {name}", flush=True)
    t = time.time()
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=Path(__file__).parent)
    print(f"   {time.time() - t:.0f}s", flush=True)
print(f"\nresults: {o / 'results.csv'}  evidence: {o / 'evidence'}")
