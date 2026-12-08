# BCA accessible-toilet checks from photos

Measures five BCA 2025 Chapter 5 checks from ordinary photos of an accessible toilet, using a chessboard on the floor for scale, and reports pass / fail / unable to assess for each with an uncertainty. Runs on a laptop CPU; the detector uses a GPU when there is one (CUDA, or Apple MPS) and falls back to CPU. No CUDA needed, no cloud service, no API keys.

**Result on the supplied dataset (116 photos):**

| Check | Clause | Measured | Limit | Outcome |
|---|---|---|---|---|
| 01 WC centreline to side wall | 5.8.6.1(a) | 463 ± 10 mm | 460–480 | pass, **near threshold** |
| 02 WC front edge to rear wall | 5.8.6.1(b) | 508 ± 10 mm | ≥ 750 | **fail** |
| 03 Flush control height | 5.8.6.1(f)(ii) | 1044 ± 52 mm | 800–1100 | pass |
| 04 Soap control height | 5.8.3.1(b)(ii) | 1049 ± 55 mm | 900–1200 | pass |
| 05 Horizontal grab bar above seat | 5.8.2.1(b) | 287 ± 10 mm | 280–300 | pass, **near threshold** |

These are the current results. v0.1.0 had 05 at 294 ± 12 (tube mid-height, since replaced by a circle fit that removes an upward bias of up to ~r/2) and the scale at 180.3 ± 1.5% (board height from 1–2 sparse points, since replaced by a configured board height; see §5).

Prebuilt 3D model, results and evidence for this dataset: `h3bca-outputs.zip` in the [v0.1.0 release](https://github.com/jdanas/h3bca-spatial/releases/tag/v0.1.0) (`out/` is not in git).

"Near threshold" means the value ± u crosses a limit, so the outcome rests on the point estimate. Read 01 and 05 as unresolved at this accuracy, not as clear passes.

## Run

Put the photos in `data/raw/` (set in `config/dataset.toml`), then from the project root:

    uv run --python 3.12 --with-requirements requirements.txt python run.py

Or `pip install -r requirements.txt` and `python run.py`. On first use Ultralytics downloads the YOLOE weights (`yoloe-26l-seg.pt`) and its text encoder (`mobileclip2_b.ts`).

| Stage | Script | Output | Time (M4, 16 GB) |
|---|---|---|---|
| 1 reconstruction (COLMAP features + GLOMAP) | `recon.py` | `out/colmap/` | ~75 s |
| 2 chessboard scale | `scale.py` | `out/scale.json` | ~60 s |
| 3 detection (YOLOE) and 3D labelling | `segment.py` | `out/segment/` | ~35 s |
| 4 room frame, elements, measurements | `geometry.py` | `out/geometry/` | ~12 s |
| 5 rules, results, evidence | `report.py` | `out/results.json`, `out/results.csv`, `out/evidence/`, `out/model.json` | ~1 s |

- Stages 1 and 3a cache their output; delete `out/colmap/` or `out/segment/instances.json` to redo them.
- Each stage runs in its own process: torch and pycolmap each bundle libomp and abort if loaded together.
- Limits live only in `config/rules.toml`; dataset settings live in `config/dataset.toml`.
- Tests: `python test_scale.py`, `python test_geometry.py`, `python test_report.py`.

### Viewing the results (optional)
The pipeline's output is `out/results.json`, `out/results.csv` and `out/evidence/`. To browse them in a page, run from the project root:

    python -m http.server 8000

and open http://localhost:8000/web/dist/ . Build the page once first (`bun install --cwd web && bun run --cwd web build`); it only reads `out/`.

To pick a subset of photos and rerun the checks on just those, use the Bun server instead (`bun install --cwd web` once):

    bun web/serve.ts out

and open http://localhost:3000/#pick . Each photo shows what the detector found in it, and a table shows, per check, whether the picked photos still cover what it needs (chessboard, WC, flush, soap, bar). **Run** writes `out/runs/<id>/` (reusing the full run's detections, so only reconstruction onward reruns) and links to its results. A single photo cannot be judged alone: every check needs the 3D model. `PIPELINE_PY` overrides the Python command (default: the `uv run` line above). Thumbnails use macOS `sips`; elsewhere the full photos are shown.

The **3D model** page (http://localhost:3000/#model, or `#model` on a subset run's results) shows the sparse cloud coloured by 3D label, the WC hull band, the picked elements, the fitted walls and the camera positions, from `model.json` (written by stage 5). Click a camera to see its photo.

## Technical note

### 1. Problem formulation

Every check is a distance between two things: an element (WC, flush plate, soap dispenser, grab bar) and a reference (floor, side wall, rear wall, seat). Once the photos are turned into a metric 3D frame with z = height above the floor and walls as planes, each check is one subtraction. So the work goes into three things:

1. a correct metric scale,
2. a correct room frame (floor, rear surface, side wall),
3. finding each element in 3D without hard-coded coordinates.

The checks have narrow windows (01 and 05 are 20 mm wide), so every value carries an uncertainty `u` and the decision rule uses it. A missing element gives `unable_to_assess` with a reason, never a guess.

### 2. Selected clauses

| # | Clause | Requirement | How it is measured |
|---|---|---|---|
| 01 | 5.8.6.1(a) | WC centreline 460–480 mm from the side wall | Midpoint of the WC's extent across the side-wall normal (p0.5–p99.5 of the visual hull, in a 120 mm band below the lid top) |
| 02 | 5.8.6.1(b) | WC front edge ≥ 750 mm from the finished rear wall | p99.5 of the hull's distance from the rear surface |
| 03 | 5.8.6.1(f)(ii) | Flush control 800–1100 mm above the floor | Centre of the flush-plate points' height range (p5–p95) |
| 04 | 5.8.3.1(b)(ii) | Soap control 900–1200 mm above the floor | Dispenser bottom + 0.25 × its height (the push-pad) |
| 05 | 5.8.2.1(b) | Horizontal grab bar centreline 280–300 mm above the seat | Bar axis height (circle of the tube radius fitted to the bar points' cross-section) − seat top (lid top − lid thickness, or measured directly when `lid = "raised"`) |

Together they use every reference the frame provides: side wall, rear surface, floor and seat.

### 3. Architecture

```
photos ─► 1 COLMAP/GLOMAP ─► cameras + sparse points (model units)
                 │
                 ├─► 2 chessboard ─► mm per unit, floor plane, up vector
                 │
photos ─► 3a YOLOE masks ─► 3b vote mask labels onto 3D points (≥ 2 views, ≥ 50% share)
                 │
                 └─► 4 room frame (RANSAC walls) ─► pick elements by 3D rules ─► WC visual hull ─► 5 values + u
                                                                                                   │
                                                          config/rules.toml ─► 5 judge ─► results.json / .csv + evidence
```

- **Labels come from geometry, not the detector alone.** YOLOE gives good outlines but unreliable labels: it calls the WC "sink" and the floor drain "flush plate". So similar classes are grouped (toilet / lid / seat / sink → "ceramic") and each element is picked by a 3D rule:
  - WC: ceramic whose top is 350–550 mm high.
  - Basin: ceramic whose top is 700–950 mm high.
  - Flush: wall-mounted (≤ 100 mm from a wall), 300–1500 mm high, nearest the WC.
  - Soap: wall-mounted, nearest the basin. This rejects the air freshener at 2.1 m.
  - Bar: a RANSAC horizontal line ≥ 300 mm long, parallel to the side wall, nearest it.
- **Rule values are generic, never BCA limits.** They live in `config/dataset.toml` `[elements]`.
- **Room frame:**
  - Floor: the lowest large plane near camera-up.
  - Walls: sequential RANSAC on vertical planes, kept only if within 5° of parallel or perpendicular to the main wall.
  - Mirrors: points behind a full-height wall are dropped as mirror reflections.
  - Rear surface: the face the WC hangs on. Side wall: the perpendicular wall nearest the WC.
- **The WC has almost no sparse points** (white glossy ceramic), so its shape comes from a **visual hull**. A 5 mm voxel grid is carved by the WC outlines in 18 photos, keeping only outlines that contain ≥ 50% of the WC's sparse points, and then only voxels connected to those points.

### 4. 3D model: format, scale, method

- **Prebuilt copy:** `h3bca-outputs.zip` in the [v0.1.0 release](https://github.com/jdanas/h3bca-spatial/releases/tag/v0.1.0) contains the model (`model/`) and the results and evidence (`results/`), as written by `python run.py` with the code at tag v0.1.0.
- **Model:** `out/colmap/sparse/0/` in COLMAP binary format (cameras, images, points3D). It has 115 of 116 photos registered, 5,365 sparse points, 1.25 px mean reprojection error and one shared OPENCV camera.
  - Method: SIFT features (1600 px, 4096 per image), exhaustive matching, then GLOMAP global mapping via pycolmap.
  - Incremental mapping split this dataset into two models (99 + 23 photos), which is why GLOMAP was chosen. On the 99 shared photos the two agree to 0.04% of the scene span.
- **Units:** model units. `out/scale.json` gives **180.1 mm per unit ± 1.7%**, plus the floor plane and up vector.
- **Room frame:** `out/geometry/measurements.json` (`_transform`) maps model coordinates into millimetres (x, y on the floor, z = height).
- **Elements:** `out/geometry/elements.npz` holds each element's points in that frame (WC hull band, flush, soap, bar, basin). `out/segment/labelled.ply` is the sparse cloud coloured by label, in model units (opens in CloudCompare or MeshLab).
- **Why sparse + hull, not a dense mesh:** walls, floor and fittings are well covered by sparse points, and the only weakly textured element (the WC) is better bounded by silhouettes than by dense stereo. Dense reconstruction and VGGT-1B were tried first and were too heavy for a 16 GB laptop.

### 5. Scale

- **Method:** chessboard corners are found strictly: the full 3×7 inner-corner grid only, refined to sub-pixel, and rejected if a homography fit leaves more than 5% of a square. Each corner's camera ray is intersected with a plane parallel to the floor, lifted to the board top. The mean square size in model units gives mm per unit.
- **Board height:** the median height of the sparse points on the board when there are at least 3 (`min_board_points`); otherwise `board_top_above_floor_mm` = 40 ± 10 mm from `config/dataset.toml`, with the ±10 mm added to the scale uncertainty (≈ 0.8% at the ~1.3 m camera height). A plain board gets very few sparse points: here only 1–2, and only because photo 21 also sees the board. Dropping photo 21 (in an 83-photo subset from the picker) removed them, the old code then lifted onto the bare floor, and the whole model came out 3.2% small, which flipped check 01. With the configured height the same subset agrees with the full set to 0.3% (01: 459 vs 463 mm, the rest within 3 mm).
- **Why the board's height and not the floor:** the board top sits ~40 mm above the fitted floor (~20 mm floor fall toward the drain + ~20 mm board thickness). Lifting onto the floor made squares read 3.5% large (174.4 instead of 180.3 mm/unit), and that alone flipped check 01 from fail to pass.
- **Cross-check:** a board-plane PnP method, using no floor at all, gives 180.9 (0.3% away).
- **Square size:** the brief says "approximately 20 mm". Reading the tape in the PDF reference photo gives 19.0–19.55 mm. The tape is lifted toward the camera, so it reads low, and **19.6 ± 0.3 mm** is used.
- **Error budget:** this ±1.7% (square size ⊕ board height) is the largest error term (±8 mm at 470 mm).

### 6. Uncertainty and decision rule

- `u = √(u_element² + (value × s)²)`, where `s` is the scale's relative uncertainty from `out/scale.json` (±1.7% here).
- `u_element` per check:

| Check | u_element |
|---|---|
| 01, 02 | Voxel size (5 mm) |
| 03 | Quarter of the plate's height range |
| 04 | The push-pad offset itself |
| 05 | Bar circle-fit rms ⊕ lid-thickness σ (8 mm); 5 mm instead of the lid term when the seat is measured (`lid = "raised"`) |

- **pass** if `[v − k·u, v + k·u]` lies inside the limits; **fail** if it lies wholly outside. Otherwise the point estimate decides and `near_threshold: true` is set. `k = 1` (`config/rules.toml`).
- **unable_to_assess** with a reason when an element or plane is not found (no WC, no side wall, no rear surface, no bar). The other checks still run.

### 7. Validation

No ground truth was available, so validation is layered.

- **Synthetic tests** (`test_geometry.py`): a room rotated 30° with known walls, a box WC, a cylinder bar and wall plates. All five checks are recovered within 6 mm, in the room and in its mirror image (WC and bar on the other hand). A boxed-in ledge becomes the rear surface, with the full-height wall value in the note. With `lid = "raised"` the seat top is found under a standing lid and 05 is recovered within 6 mm. For 05 only the tube's upper half has points: a plain mid-height read 10 mm high, the circle fit is within 1 mm, also with noise and stray points. Missing WC or walls give `unable_to_assess` with a reason.
- **Synthetic scale test** (`test_scale.py`): floor fit with a decoy tabletop, oblique board, raised board (checks the 40 mm bias is removed), and grid-residual rejection.
- **Decision-rule test** (`test_report.py`): pass, fail, near-threshold on both sides, one-sided limit, and unable_to_assess.
- **On the real data:**
  - Scale is cross-checked by two independent methods (§5).
  - Camera heights (median 1.37 m) and ceiling height (~2.5 m) are plausible.
  - Every picked element was checked by projecting its 3D points back into a photo (`out/evidence/photo_*.jpg`). The WC hull outline was checked against photos 47, 61, 103 and 108.
- **Plausibility:** results do not depend on the BCA limits. Element rules use generic heights and distances, and the limits are only read in stage 5.

### 8. Assumptions

- **Rear surface for 02:** the face the WC is fixed to is taken as the finished rear wall. Here that is a boxed-in ledge, 194 mm in front of the tiled wall. When there is a ledge, the note in results.json gives the full-height wall value (686 mm here), which also fails.
- **Seat height for 05:** the lid is closed in every photo (`lid = "closed"`). Seat top = lid top − 20 mm (`lid_thickness_mm`, σ 8 mm). A different lid changes 05 one-for-one. For photos with the lid raised, set `lid = "raised"`: the seat top is then the densest 10 mm height layer of the WC points (tested on synthetic data only).
- **Soap control for 04:** the push-pad is placed at 25% of the dispenser height from its bottom (`soap_control_frac`).
- **Flush control for 03:** the button is at the plate centre.
- **Chessboard:** 19.6 ± 0.3 mm squares, lying on the floor.

### 9. Limitations

- **Scale rests on two near-identical photos** of one small board far from the WC. Their agreement (0.16%) understates the real error. Check 01 hinges on it.
- **The visual hull over-fills above the lid,** because every photo looks down on it. The lid top therefore comes from sparse points, and the hull is read only in a 120 mm band below.
- **Thresholds in mm interact with scale.** A 3.4% scale change once produced a spurious wall 9.2° off-axis, which deleted the basin. The wall filter is now tighter (5°), but after any scale change, rerun the whole pipeline rather than rescaling old results.
- **YOLOE labels are noisy:** it calls the hand dryer "soap" and the WC lid "bar". Multi-view voting and the 3D rules absorb this here, but a new room with unusual fittings may need different prompts in `config/dataset.toml`.
- **Untested on other real datasets.** The mirrored room, the no-ledge room and the raised lid are covered by synthetic tests only.
- **Wall roles come from distance to the WC's centre.** The rear surface is the nearest wall in front of the WC's sparse points, and the side wall the nearest wall perpendicular to it. A toilet centred between two walls can get the wrong side wall. A WC whose points centre further from its rear surface than from the side wall (a pan roughly 940 mm or deeper at a 470 mm centreline) can get the two swapped.
- **Repeatability is not yet measured.** Reruns on the same cached reconstruction moved values by under 1 mm, but no photo-subset resampling study was run.

### 10. Improvements, in order of value

1. **Measure the chessboard with a calliper**, or get the full-resolution reference photo. That cuts the dominant error from ±1.7% to ~0.3% and would likely settle 01.
2. **Capture guidance:** two or more board placements, one near the WC, from views ≥ 10° apart, plus a set with the lid raised, run with `lid = "raised"`. This removes the lid-thickness assumption from 05.
3. **Repeatability study:** rerun on random 80% photo subsets and report the spread per check as an empirical `u`.
4. **Export the room-frame model** (sparse cloud + WC hull in mm) as one PLY for checking against ground truth.
5. **A detector fine-tuned on bathroom fittings,** if open-vocabulary prompts miss elements on new data.

### 11. Running on a new dataset

Edit `config/dataset.toml`: the image folder, the chessboard's inner-corner count and square size (± σ), whether the lid is `closed` or `raised` in the photos (`[elements] lid`), and if needed the text prompts and element rules. No coordinates are hard-coded. If an element is not found, its check reports `unable_to_assess` with the reason.

### 12. Dependencies, models and AI disclosure

| Component | Version | Licence | Role |
|---|---|---|---|
| pycolmap (COLMAP + GLOMAP) | 4.2.1 | BSD-3-Clause | Reconstruction |
| OpenCV (headless) | 5.1.0.95 | Apache-2.0 | Chessboard, projection, drawing |
| NumPy | 2.5.5 | BSD-3-Clause | Geometry |
| Ultralytics + YOLOE-26-L weights | 8.4.226 | **AGPL-3.0** | Open-vocabulary segmentation |
| MobileCLIP2-B text encoder | via Ultralytics | see its model card | Encodes the text prompts for YOLOE |
| PyTorch | 2.15.0 | BSD-3-Clause | Runs YOLOE: `device = "auto"` picks CUDA, then MPS, then CPU, and logs the choice |

- **Runtime AI:** YOLOE-26-L is the only AI model at runtime. `segment.py` calls it programmatically with the prompts in `config/dataset.toml`. It runs locally: no external service, account or key, and no manual step.
- **AGPL:** AGPL-3.0 obliges anyone who distributes the pipeline, or offers it as a network service, to release their source. A commercial deployment would need an Ultralytics licence or another detector behind the same `detect` step.
- **Development:** the code was written with an AI coding assistant (Claude Code, Anthropic). No AI chat output is used at runtime; every result comes from `python run.py`.

### Demo

```bash
python run.py                       # about 3 minutes from scratch, ~70 s with the cache
cat out/results.csv                 # five checks, outcome, margin, evidence paths
ls out/evidence/                    # plan_view.png (01, 02), elevation.png (03-05), photo_*.jpg per element
```
