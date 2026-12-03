"""Stage 1: COLMAP features + GLOMAP global mapping, CPU only. Metric scale is stage 2 (scale.py).
Usage: python recon.py <dataset.toml> <colmap_out_dir>"""
import sys, time, tomllib
from pathlib import Path
import pycolmap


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
    t = time.time()
    # GLOMAP: 115/116 images vs 99/116 incremental (split into 2 models), 4 s; poses agree to 0.04% of scene span
    maps = pycolmap.global_mapping(db, images, sparse)
    print(f"mapping {time.time() - t:.0f}s", flush=True)
    best = max(maps.values(), key=lambda r: r.num_reg_images())
    return best


if __name__ == "__main__":
    cfg = tomllib.loads(Path(sys.argv[1]).read_text())
    t = time.time()
    rec = reconstruct(Path(cfg["images"]["dir"]), Path(sys.argv[2]))
    print(rec.summary(), f"({time.time() - t:.0f}s)")
