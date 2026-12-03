"""Stage 3: YOLOE text-prompt masks per photo -> element-group votes on COLMAP 3D points.

Two commands, run as separate processes: torch (YOLOE) and pycolmap each bundle libomp and abort if loaded together.
  python segment.py detect <dataset.toml> <out_dir>                              # YOLOE only -> instances.json (cached)
  python segment.py lift   <dataset.toml> <sparse_model_dir> <scale.json> <out_dir>  # pycolmap only -> votes

Outputs (out_dir):
  instances.json   per photo: image size, and per mask: prompt, group, confidence, polygon (+ point_ids after lift)
  points.json      per labelled 3D point: group, votes, track length, xyz (model units)
  labelled.ply     sparse cloud coloured by group, for CloudCompare/MeshLab evidence
"""
import json, sys, time, tomllib
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
COLORS = {"ceramic": (255, 255, 255), "flush": (0, 120, 255), "soap": (255, 0, 255), "bar": (255, 200, 0),
          "decoy": (120, 120, 120), None: (60, 60, 60)}


def load_model(seg):
    from ultralytics import YOLOE
    names = [p for ps in seg["groups"].values() for p in ps]
    model = YOLOE(seg["weights"])
    model.set_classes(names, model.get_text_pe(names))
    return model, names


def pick_device(want):
    """"auto" -> cuda, else Apple mps, else cpu. Any other value is passed through as an override."""
    import torch
    if want != "auto":
        return want
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def detect_all(cfg, out):
    seg = cfg["segment"]
    group_of = {p: g for g, ps in seg["groups"].items() for p in ps}
    model, names = load_model(seg)
    device = pick_device(seg.get("device", "auto"))
    print(f"YOLOE on {device}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    res, t = {}, time.time()
    # Any case: phones often write .JPG, and COLMAP (stage 1) reads every image, so a "*.jpg" glob silently
    # gave a .JPG dataset zero detections and every check unable_to_assess
    photos = [p for p in Path(cfg["images"]["dir"]).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    for path in sorted(photos):
        r = model.predict(str(path), imgsz=seg["imgsz"], conf=seg["conf"], device=device, verbose=False)[0]
        masks = [] if r.masks is None else [
            {"prompt": names[int(c)], "group": group_of[names[int(c)]], "conf": round(float(s), 3),
             "polygon": p.round(1).tolist()}
            for c, s, p in zip(r.boxes.cls, r.boxes.conf, r.masks.xy) if len(p) >= 3]
        res[path.name] = {"height": r.orig_shape[0], "width": r.orig_shape[1], "masks": masks}
    (out / "instances.json").write_text(json.dumps(res))
    print(f"YOLOE on {len(res)} photos: {time.time() - t:.0f}s, {sum(len(v['masks']) for v in res.values())} masks")


def inside(xy, polygon, shape, f=4):
    """Boolean per pixel coordinate: is it inside the polygon (rasterised at 1/f resolution)."""
    m = np.zeros((shape[0] // f + 1, shape[1] // f + 1), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(polygon) / f).astype(np.int32)], 1)
    ij = np.round(xy / f).astype(int)
    return m[ij[:, 1].clip(0, m.shape[0] - 1), ij[:, 0].clip(0, m.shape[1] - 1)].astype(bool)


def label_points(view_votes, track_len, min_views, min_share):
    """view_votes: pid -> Counter(group -> number of photos whose mask of that group contains the point)."""
    labels = {}
    for pid, c in view_votes.items():
        g, n = c.most_common(1)[0]
        if n >= min_views and n / track_len[pid] >= min_share:
            labels[pid] = g
    return labels


def write_ply(path, xyz, rgb):
    head = (f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    body = "\n".join(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}" for (x, y, z), (r, g, b) in zip(xyz, rgb))
    Path(path).write_text(head + body + "\n")


def lift(cfg, rec, scale, out):
    seg = cfg["segment"]
    per_image = json.loads((out / "instances.json").read_text())
    view_votes = defaultdict(Counter)
    for im in rec.images.values():
        if im.name not in per_image:
            continue
        obs = [(p.point3D_id, p.xy) for p in im.points2D if p.has_point3D()]
        ids = np.array([o[0] for o in obs], np.int64)
        xy = np.array([o[1] for o in obs]).reshape(-1, 2)
        d = per_image[im.name]
        for k in d["masks"]:
            k["point_ids"] = ids[inside(xy, k["polygon"], (d["height"], d["width"]))].tolist() if len(ids) else []
        # a photo votes once per group for a point, however many overlapping masks it has
        for g in {k["group"] for k in d["masks"]}:
            for pid in {pid for k in d["masks"] if k["group"] == g for pid in k["point_ids"]}:
                view_votes[pid][g] += 1
    insts_by_group = Counter(k["group"] for d in per_image.values() for k in d["masks"])

    track_len = {pid: rec.points3D[pid].track.length() for pid in view_votes}
    labels = label_points(view_votes, track_len, seg["min_views"], seg["min_share"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "instances.json").write_text(json.dumps(per_image))
    pts = {int(pid): {"group": g, "votes": dict(view_votes[pid]), "track": track_len[pid],
                      "xyz": rec.points3D[pid].xyz.round(5).tolist()} for pid, g in labels.items()}
    (out / "points.json").write_text(json.dumps(pts))
    all_ids = list(rec.points3D.keys())
    write_ply(out / "labelled.ply", [rec.points3D[p].xyz for p in all_ids],
              [COLORS[labels.get(p)] for p in all_ids])

    # rough heights above the floor, mm (sanity only; stage 4 does the real geometry)
    c0, n, s = np.array(scale["floor"]["point"]), np.array(scale["floor"]["normal"]), scale["mm_per_unit"]
    print(f"{len(rec.points3D)} 3D points, {len(labels)} labelled")
    for g in seg["groups"]:
        X = np.array([p["xyz"] for p in pts.values() if p["group"] == g]).reshape(-1, 3)
        n_inst = insts_by_group[g]
        if len(X):
            h = (X - c0) @ n * s
            print(f"  {g:8s} {n_inst:4d} masks, {len(X):4d} points, height mm p10/p50/p90 "
                  f"{np.percentile(h, 10):6.0f} {np.median(h):6.0f} {np.percentile(h, 90):6.0f}")
        else:
            print(f"  {g:8s} {n_inst:4d} masks, no labelled points")


if __name__ == "__main__":
    cmd, cfg = sys.argv[1], tomllib.loads(Path(sys.argv[2]).read_text())
    if cmd == "detect":
        detect_all(cfg, Path(sys.argv[3]))
    elif cmd == "lift":
        import pycolmap
        lift(cfg, pycolmap.Reconstruction(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text()), Path(sys.argv[5]))
    else:
        sys.exit(__doc__)
