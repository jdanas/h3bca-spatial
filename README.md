# BCA accessible-toilet checks from photos

Measures five BCA 2025 Chapter 5 checks from ordinary photos of an accessible toilet, using a chessboard on the floor for scale, and reports pass / fail / unable to assess for each with an uncertainty. Runs on a laptop CPU; the detector uses a GPU when there is one (CUDA, or Apple MPS) and falls back to CPU. No CUDA needed, no cloud service, no API keys.

**Result on the supplied dataset (116 photos), three independent from-scratch runs from a fresh clone (code at v0.2.2, nothing cached, detector weights downloaded on first run):**

| Check | Clause | Measured (runs 1 / 2 / 3) | Limit | Outcome (all 3 runs) |
|---|---|---|---|---|
| 01 WC centreline to side wall | 5.8.6.1(a) | 464 / 464 / 464 ± 10 mm | 460–480 | pass, **needs human review** |
| 02 WC front edge to rear surface (ledge) | 5.8.6.1(b) | 508 / 524 / 507 ± 10 mm | ≥ 750 | **fail** |
| 03 Flush button centre height | 5.8.6.1(f)(ii) | 1045 / 1048 / 1045 ± 52 mm | 800–1100 | pass (upper edge 1099.9 in run 2, just inside the limit) |
| 04 Soap dispenser lowest point height | 5.8.3.1(b)(ii) | 1002 / 1004 / 999 ± 18 mm | 900–1200 | pass |
| 05 Horizontal grab bar above closed-lid top | 5.8.2.1(b) | 268 / 268 / 267 ± 8 mm | 280–300 | **fail** |

Each run redid reconstruction, scale, labelling, geometry and rules (COLMAP matching and GLOMAP are randomised, so every run builds a slightly different model: 114–115 photos, 5,621–5,659 points; the model's own units differ per run, 173.8–183.6 mm/unit, and the chessboard fixes each). The largest spread is 17 mm (02, run 2), above its ±10 mm; the others agree within 5 mm. 03 sits on the review boundary: an earlier run read 1049 ± 52, which reaches 1100 and was flagged for review. These are the current results, with the assessor's clarifications applied (§8). Before them, 04 was 1049 ± 55 (push-pad at 25% of the dispenser height) and 05 was 287 ± 10, a pass (seat top = lid top − an assumed 20 mm lid thickness). v0.1.0 had 05 at 294 ± 12 (tube mid-height, since replaced by a circle fit that removes an upward bias of up to ~r/2) and the scale at 180.3 ± 1.5% (board height from 1–2 sparse points, since replaced by a configured board height; see §5).

Prebuilt 3D model, results and evidence for this dataset: `h3bca-outputs.zip` in the [v0.2.3 release](https://github.com/jdanas/h3bca-spatial/releases/tag/v0.2.3) (`out/` is not in git; it holds run 1 of the table). **Demo video:** `h3bca-demo.mp4` in the same release, a 3-minute run-through from uploading the photos to the results and the 3D model.

"Needs human review" (`near_threshold` in results.json) means the value ± u reaches a limit, so the pass or fail rests on the point estimate alone. Read 01 and 03 as unresolved at this accuracy, not as clear passes.

## What it looks like

The results page: each check with its clause, value ± uncertainty, permitted range, outcome and evidence.

![Results page](docs/results.png)

The 3D model page: the detected room as labelled solids, with every check's dimension and permitted range.

![3D model page](docs/model.png)

## Run

**You need:** Python 3.12, about 2 GB of free disk (PyTorch and the models), and internet on the first run: it downloads ~320 MB of detector weights, and Ultralytics pip-installs its CLIP text-encoder package. No GPU, cloud service or API key. Tested on macOS (Apple M4).

### 1. Get the code and the photos

1. Download **Source code (zip)** from the [latest release](https://github.com/jdanas/h3bca-spatial/releases/latest) and unzip it, or `git clone https://github.com/jdanas/h3bca-spatial.git`.
2. Put the photos of one toilet in `data/raw/`.
3. New toilet? Set its chessboard in `config/dataset.toml` (inner corners and square size in mm).

### 2. Run the checks (about 5 minutes)

**Option A: with uv** (recommended: it fetches Python 3.12 and the packages for you). From the project folder:

    uv run --python 3.12 --with-requirements requirements.txt python run.py

No uv yet? Install it: `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows).

**Option B: without uv** (plain Python 3.12 from [python.org](https://www.python.org/downloads/)).

macOS / Linux:

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python run.py

Windows:

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python run.py

Next time, only `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) and `python run.py`. If a package is missing, `run.py` stops at once and prints the install command.

### 3. Look at the results

Everything is in `out/`:

- `out/results.csv` and `out/results.json`: the five checks (clause, elements, value, uncertainty, limit, outcome, margin).
- `out/evidence/`: plan and elevation drawings with the measured dimensions, plus one annotated photo per element.
- `out/colmap/sparse/0/` and `out/scale.json`: the 3D model and its scale.

To browse them in the pages shown above, install [Bun](https://bun.sh), then:

    bun install --cwd web
    bun web/serve.ts out

and open http://localhost:3000 .

- **Results** (`#results`): the table above.
- **3D model** (`#model`): drag to rotate; **Step through** shows one check at a time. The sparse cloud and camera positions are layers you can turn on; click a camera to see its photo. The shapes are for reading the layout only: measurements come from the points and the WC hull.
- **New check** (the home page): drop the photos of another toilet (a folder, a zip or the photos), fill in its chessboard, board height and whether the lid is closed, and press **Check compliance**. It runs all five stages in `out/runs/<id>/` (3–5 minutes) and opens the results. One run at a time; a failed run shows the end of its log.
- **Photos & runs** (`#pick`): rerun the checks on a subset of `data/raw/`, to see which photos each check depends on. It reuses the full run's detections, so only reconstruction onward reruns.

The browser runs the pipeline with uv if it is installed, otherwise with `.venv/bin/python` (Option B), otherwise `python3`. Set `PIPELINE_PY` to use another command (Windows: `PIPELINE_PY=.venv\Scripts\python.exe`). Photo thumbnails use macOS `sips`; elsewhere the full photos are shown.

### Pipeline stages

| Stage | Script | Output | Time (M4, 16 GB) |
|---|---|---|---|
| 1 reconstruction (COLMAP features + GLOMAP) | `recon.py` | `out/colmap/` | ~90 s |
| 2 chessboard scale | `scale.py` | `out/scale.json` | ~60 s |
| 3 detection (YOLOE) and 3D labelling | `segment.py` | `out/segment/` | ~35 s |
| 4 room frame, elements, measurements | `geometry.py` | `out/geometry/` | ~12 s |
| 5 rules, results, evidence | `report.py` | `out/results.json`, `out/results.csv`, `out/evidence/`, `out/model.json` | ~1 s |

- Stages 1 and 3a cache their output; delete `out/colmap/` or `out/segment/instances.json` to redo them.
- Each stage runs in its own process: torch and pycolmap each bundle libomp and abort if loaded together.
- Limits live only in `config/rules.toml`; dataset settings live in `config/dataset.toml`.
- Tests: `python test_scale.py`, `python test_geometry.py`, `python test_report.py`.
- Robustness study: `python study.py 5 0.8` reruns everything on five random 80% photo subsets (~20 min; §7).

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
| 02 | 5.8.6.1(b) | WC front edge ≥ 750 mm from the finished rear wall | p99.5 of the hull's distance from the rear surface (the ledge face, when there is one) |
| 03 | 5.8.6.1(f)(ii) | Flush control 800–1100 mm above the floor | Centre of the flush-plate points' height range (p5–p95), taken as the button centre |
| 04 | 5.8.3.1(b)(ii) | Soap control 900–1200 mm above the floor | Lowest point of the dispenser (p5 of its points' heights) |
| 05 | 5.8.2.1(b) | Horizontal grab bar centreline 280–300 mm above the seat | Bar axis height (circle of the tube radius fitted to the bar points' cross-section) − top of the closed lid (or the seat top, measured directly, when `lid = "raised"`) |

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
  - Floor: the best-supported plane within 15° of camera-up with almost no points below it (≤ 2%: drains, noise). A tabletop has the floor below it, and a plane tilted through the floor has half the floor below it. (Ranking by height instead once picked a plane 7° off the floor, which skewed the walls to 84° and lost the side wall and the bar.)
  - Walls: sequential RANSAC on vertical planes, kept only if within 5° of parallel or perpendicular to the main wall.
  - Mirrors: points behind a full-height wall are dropped as mirror reflections. Only a wall that bounds the room counts: more points on it than behind it. Stray inliers once stretched a ledge front's height span past 1.5 m, and the flush plate and soap dispenser on the wall behind it were dropped as "reflections" (found by the subset study, §7).
  - Rear surface: the face the WC hangs on, i.e. the wall its points come closest to. Side wall: the perpendicular wall nearest the WC's centre that bounds the room. With fewer photos RANSAC also fits a short plane through the grab bar, 75–90 mm in front of the wall; it has the wall's points behind it, so it is skipped.
- **The WC has almost no sparse points** (white glossy ceramic), so its shape comes from a **visual hull**. A 5 mm voxel grid is carved by the WC outlines in 18 photos, keeping only outlines that contain ≥ 50% of the WC's sparse points, and then only voxels connected to those points.

### 4. 3D model: format, scale, method

- **Prebuilt copy:** `h3bca-outputs.zip` in the [v0.2.3 release](https://github.com/jdanas/h3bca-spatial/releases/tag/v0.2.3) contains the model (`model/`, with `tries.json`) and the results and evidence (`results/`, with `model.json` for the 3D view), as written by `python run.py` with the code at tag v0.2.2 (run 1 of the table; v0.2.3 changes only the README and the run fallbacks, not the pipeline).
- **Model:** `out/colmap/sparse/0/` in COLMAP binary format (cameras, images, points3D). It has 114–115 of 116 photos registered, ~5,400–5,700 sparse points, 1.2–1.6 px mean reprojection error and one shared OPENCV camera (ranges over three from-scratch runs).
  - Method: SIFT features (1600 px, 4096 per image), exhaustive matching, then GLOMAP global mapping via pycolmap.
  - GLOMAP is run with at least 3 seeds (~3 s each), and the model whose walls are most nearly perpendicular is kept (`out/colmap/tries.json`). A broken model has normal photo and point counts and normal reprojection error, which those numbers alone don't reveal, but no square room corner: sound models score 0.41–0.51 "squareness", broken ones at most 0.18. If none of the first 3 reaches 0.3, more seeds are tried, up to 30. How often a seed fails depends on the feature matches: about 1 in 10 on most runs, but 9 in 11 on one fresh run from a clean clone, where all 3 seeds of v0.2.1 failed and the scale came out 3× too large (0 of 5 checks right). The 30-seed limit keeps the odds of no sound model below 0.2% even at that rate; when it happens, a warning names `tries.json`.
  - Incremental mapping split this dataset into two models (99 + 23 photos), which is why GLOMAP was chosen. On the 99 shared photos the two agree to 0.04% of the scene span.
- **Units:** model units. `out/scale.json` gives **178.9–180.3 mm per unit (three runs) ± 1.7%**, plus the floor plane and up vector.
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
| 04 | Spread of the dispenser's lowest points (p0 to p5), at least the voxel size (5 mm) |
| 05 | Bar circle-fit rms ⊕ 5 mm for the lid (or seat) top |

- **pass** if `[v − k·u, v + k·u]` lies inside the limits; **fail** if it lies wholly outside. Otherwise the point estimate decides and `near_threshold: true` is set, shown as "needs human review". `k = 1` (`config/rules.toml`), kept deliberately: at `k = 2` check 05 (268 ± 8 against ≥ 280) would also be flagged for review instead of failing outright.
- **unable_to_assess** with a reason when an element or plane is not found (no WC, no side wall, no rear surface, no bar). The other checks still run.

### 7. Validation

No ground truth was available, so validation is layered.

- **Synthetic tests** (`test_geometry.py`): a room rotated 30° with known walls, a box WC, a cylinder bar and wall plates. All five checks are recovered within 6 mm, in the room and in its mirror image (WC and bar on the other hand). A plane through the grab bar is not taken for the side wall, and a plate on the rear wall is not dropped as a ghost of a tall ledge front. A boxed-in ledge becomes the rear surface, with the full-height wall value in the note. With `lid = "raised"` the seat top is found under a standing lid and 05 is recovered within 6 mm. For 05 only the tube's upper half has points: a plain mid-height read 10 mm high, the circle fit is within 1 mm, also with noise and stray points. Missing WC or walls give `unable_to_assess` with a reason.
- **Synthetic scale test** (`test_scale.py`): floor fit with a decoy tabletop and with stray points below the floor (over 5 RANSAC seeds), oblique board, raised board (checks the 40 mm bias is removed), and grid-residual rejection.
- **Decision-rule test** (`test_report.py`): pass, fail, near-threshold on both sides, one-sided limit, and unable_to_assess.
- **On the real data:**
  - Repeatability: three from-scratch runs from a fresh clone reach the same outcomes; 02 spreads 17 mm, the others within 5 mm (table at the top). Six earlier from-scratch runs (v0.2.0 code) agreed within 8 mm. A fresh clone of v0.2.1 failed outright (all 3 GLOMAP seeds broken, §4), which led to the adaptive seed count.
  - Photo subsets (`python study.py 5 0.8`): five from-scratch runs, each on a random 93 of the 116 photos (seeds 0–4). Before the two fixes in §3 (side wall, mirror filter), check 01 read ~385 mm in 4 of 5 subsets (side wall taken from a plane through the grab bar), and one subset lost the flush plate and soap dispenser (03 read 554 mm, 04 was unable to assess). After them:

    | Check | Subsets 0–4 (mm) | Spread | Full set | Outcomes |
    |---|---|---|---|---|
    | 01 | 460 / 451 / 462 / 460 / 462 | 11 | 463–464 | pass or fail, always **needs human review** |
    | 02 | 505 / 544 / 567 / 516 / 508 | 62 | 508–514 | fail |
    | 03 | 1043 / 1077 / 1072 / 990 / 1046 | 87 | 1044–1046 | pass (2 of 5 need review) |
    | 04 | 1056 / 1005 / 997 / 999 / 1002 | 59 | 998–1002 | pass |
    | 05 | 268 / 267 / 266 / 269 / 248 | 21 | 265–268 | fail |

    "Full set" includes a fresh full run with both fixes (464 / 508 / 1044 / 999 / 265 mm): the fixes change nothing there. Every subset reaches the same verdicts as the full set; 01 sits on the 460 mm limit either way. With a fifth of the photos gone, 02 and 04 spread more than their `u` (§9).
  - Scale is cross-checked by two independent methods (§5).
  - Camera heights (median 1.37 m) and ceiling height (~2.5 m) are plausible.
  - Every picked element was checked by projecting its 3D points back into a photo (`out/evidence/photo_*.jpg`). The WC hull outline was checked against photos 47, 61, 103 and 108.
- **Plausibility:** results do not depend on the BCA limits. Element rules use generic heights and distances, and the limits are only read in stage 5.

### 8. Assumptions

The assessor clarified four points; each is applied as stated and listed on the results page.

- **Rear surface for 02 (assessor):** measure to the face of the boxed-in ledge at the back of the WC, the obstruction the clear space ends at. Here the ledge is 177 mm in front of the tiled wall. The note in results.json still gives the full-height wall value (687 mm here), which also fails. With no ledge, 02 measures to the wall the WC is fixed to.
- **Seat height for 05 (assessor):** finished floor to the top of the closed lid. No lid thickness is subtracted, so 05 reads about 20 mm less than with the earlier assumption (seat = lid top − 20 mm), and fails. The lid top is the median of the upper half of the WC's sparse points, σ 5 mm. For photos with the lid raised, `lid = "raised"` measures the seat top instead (densest 10 mm height layer; synthetic tests only).
- **Flush control for 03 (assessor):** finished floor to the centre of the button. The button is taken to sit at the centre of the flush plate; the detector finds the plate, not the button.
- **Soap control for 04 (assessor):** finished floor to the lowest point of the dispenser, taken as the 5th percentile of its points' heights, so one stray point below it doesn't set the value. Sparse points can miss the very bottom edge, so this may read a few mm high.
- **Close to a limit (assessor):** when the value ± 1σ reaches a limit, the result keeps its pass or fail but is flagged "uncertain: needs human review".
- **Chessboard:** 19.6 ± 0.3 mm squares, lying on the floor.

### 9. Limitations

- **Scale rests on two near-identical photos** of one small board far from the WC. Their agreement (0.16%) understates the real error. Check 01 hinges on it.
- **The visual hull over-fills above the lid,** because every photo looks down on it. The lid top therefore comes from sparse points, and the hull is read only in a 120 mm band below.
- **Thresholds in mm interact with scale.** A 3.4% scale change once produced a spurious wall 9.2° off-axis, which deleted the basin. The wall filter is now tighter (5°), but after any scale change, rerun the whole pipeline rather than rescaling old results.
- **YOLOE labels are noisy:** it calls the hand dryer "soap" and the WC lid "bar". Multi-view voting and the 3D rules absorb this here, but a new room with unusual fittings may need different prompts in `config/dataset.toml`.
- **Untested on other real datasets.** The mirrored room, the no-ledge room and the raised lid are covered by synthetic tests only.
- **The side wall is the nearest perpendicular wall that bounds the room,** so a toilet centred between two walls can get the wrong one. (The rear surface is the wall the WC's points come closest to, so a deep pan whose centre is nearer the side wall still keeps the right rear surface; synthetic test.)
- **`u` does not cover photo coverage.** On 80% subsets 02 spreads 62 mm against ±10 mm, and single subsets put 04 54 mm high and 05 20 mm low (§7). The verdicts hold here because these checks are far from their limits; a sparser capture of a borderline room could flip one without a review flag.
- **Choosing among GLOMAP runs assumes a rectangular room** (as the wall filter already does). In a room with no square corner every run scores 0 and the first is kept, with a warning.

### 10. Improvements, in order of value

1. **Measure the chessboard with a calliper**, or get the full-resolution reference photo. That cuts the dominant error from ±1.7% to ~0.3% and would likely settle 01.
2. **Capture guidance:** two or more board placements, one near the WC, from views ≥ 10° apart, and a close-up of the flush plate so the button itself (not the plate centre) can be located.
3. **Add the subset spread to `u`:** run `study.py` on each new dataset and combine each check's subset standard deviation with its `u`, so the review flag also covers thin photo coverage.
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
