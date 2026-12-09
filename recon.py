"""Stage 1: COLMAP features + GLOMAP global mapping, CPU only. Metric scale is stage 2 (scale.py).
Usage: python recon.py <dataset.toml> <colmap_out_dir>"""
import json, shutil, sys, time, tomllib
from pathlib import Path
import numpy as np
import pycolmap
from scale import camera_up, fit_floor, pose
from geometry import fit_walls

# GLOMAP seeds: run at least MIN_TRIES, then stop at the first square room (squareness >= SQUARE), up to MAX_TRIES.
# How many seeds fail depends on the feature matches: ~1 in 10 on most runs of the supplied photos, but 9 in 11 on one
# fresh run (only seeds 6 and 8 were sound), so a fixed 3 was not enough. Sound models scored 0.41-0.51, broken <= 0.18.
MIN_TRIES, MAX_TRIES, SQUARE = 3, 30, 0.3


def squareness(rec: pycolmap.Reconstruction, cam_height_mm: float = 1400) -> float:
    """Share of wall points on walls within 2 deg of perpendicular to the main wall (0 = no square corner).
    Picks between GLOMAP runs; the room-frame code (geometry.manhattan) already assumes a rectangular room."""
    ims = [im for im in rec.images.values() if im.has_pose]
    X = np.array([p.xyz for p in rec.points3D.values()])
    c0, n = fit_floor(X, camera_up([pose(im)[0] for im in ims]))
    C = np.array([-pose(im)[0].T @ pose(im)[1] for im in ims])
    # ponytail: rough mm from a typical camera height, only so fit_walls' mm tolerances apply; scale.py sets the real one
    s = cam_height_mm / np.median((C - c0) @ n)
    a = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]); a /= np.linalg.norm(a)
    Y = np.c_[(X - c0) @ a, (X - c0) @ np.cross(n, a), (X - c0) @ n] * s
    W = fit_walls(Y)
    if len(W) < 2:
        return 0.0
    ang = [np.degrees(np.arccos(min(1.0, abs(w["normal"] @ W[0]["normal"])))) for w in W]
    return sum(w["n_pts"] for w, x in zip(W, ang) if x > 88) / sum(w["n_pts"] for w in W)


def reconstruct(images: Path, out: Path, max_px: int = 1600, threads: int = 4) -> pycolmap.Reconstruction:
    # ponytail: 1600 px / 4096 features / 4 threads keeps a 16 GB laptop usable; raise on a workstation
    out.mkdir(parents=True, exist_ok=True)
    db, sparse = out / "database.db", out / "sparse"
    if (sparse / "0" / "images.bin").exists():  # cache: stage already done
        return pycolmap.Reconstruction(sparse / "0")
    db.unlink(missing_ok=True)

    ext = pycolmap.FeatureExtractionOptions(max_image_size=max_px, num_threads=threads)
    ext.sift.max_num_features = 4096
    reader = pycolmap.ImageReaderOptions(camera_model="OPENCV")  # wide lens: k1,k2,p1,p2
    t = time.time()
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    print(f"features {time.time() - t:.0f}s", flush=True)
    t = time.time()
    pycolmap.match_exhaustive(db, pycolmap.FeatureMatchingOptions(num_threads=threads))  # ponytail: O(n²) pairs, fine to ~300 images; switch to vocab-tree beyond
    print(f"matching {time.time() - t:.0f}s", flush=True)
    # GLOMAP: 115/116 images vs 99/116 incremental (split into 2 models), ~5 s a run. Some seeds converge to a broken
    # model with normal image/point counts and reprojection error, so run a few and keep the most rectangular room.
    tries = []
    for seed in range(MAX_TRIES):
        t = time.time()
        pycolmap.set_random_seed(seed)
        tmp = out / f"try{seed}"
        shutil.rmtree(tmp, ignore_errors=True)
        maps = pycolmap.global_mapping(db, images, tmp)
        rec = max(maps.values(), key=lambda r: r.num_reg_images())
        tries.append((round(squareness(rec), 3), rec.num_reg_images(), seed, rec))
        shutil.rmtree(tmp)
        print(f"mapping seed {seed}: {rec.num_reg_images()} images, squareness {tries[-1][0]} ({time.time() - t:.0f}s)", flush=True)
        if len(tries) >= MIN_TRIES and max(tries, key=lambda x: x[:2])[0] >= SQUARE:
            break
    score, n_img, seed, best = max(tries, key=lambda x: x[:2])
    (sparse / "0").mkdir(parents=True, exist_ok=True)
    best.write(sparse / "0")
    (out / "tries.json").write_text(json.dumps({"chosen_seed": seed, "tries": [
        {"seed": s, "squareness": q, "images": k} for q, k, s, _ in tries]}, indent=1))
    if score < SQUARE:
        print(f"WARNING: no GLOMAP run gave a square room corner (best squareness {score}); check out/colmap/tries.json")
    return best


if __name__ == "__main__":
    cfg = tomllib.loads(Path(sys.argv[1]).read_text())
    t = time.time()
    rec = reconstruct(Path(cfg["images"]["dir"]), Path(sys.argv[2]))
    print(rec.summary(), f"({time.time() - t:.0f}s)")
