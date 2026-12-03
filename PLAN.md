# H3 Zoom assessment: approach (lazy senior version)

**One line:** reconstruct once → scale from the chessboard → find 3 planes + 5 objects → build a room frame → 5 subtractions → JSON + evidence.
The measurements are trivial **once the room frame exists**. Put the effort into the frame and the uncertainty, not into the checks.

## What the grading actually rewards

- Error in mm against **their** ground truth, on **unseen** datasets → generality beats polish.
- "Transparent partial > unsupported claims" → `unable_to_assess` with a reason is a feature, not a failure.
- UI is optional and not graded ("not on building a polished user interface", §6). The pipeline must run headless with no viewer; any viewer is a read-only layer over `out/`. AI at runtime must be called by the script; no chat sessions, no manual steps.
- Checks 01 and 05 have **20 mm wide** windows. Realistic photogrammetry error is ±5–15 mm, so uncertainty handling is mandatory.

## Pipeline: 5 stages, each caches to `out/<stage>/`, skipped if present

| # | Stage | How | Output |
|---|---|---|---|
| 1 | Reconstruct | see "Reconstruction choice" | cameras + sparse points (COLMAP format) + per-image depth for the WC |
| 2 | Scale | `cv2.findChessboardCornersSB` in every image → lift corners to 3D → median square size → `s = square_mm / size`; spread → scale uncertainty | `scale.json` |
| 3 | Segment | YOLOE-26-L text prompts → per-image masks as **candidates** (AGPL-3.0, declare it). Labels are decided by multi-view vote + 3D geometry rules (see "YOLOE test"), not by the model's class alone. SAM 3 only if a class still has no candidate → vote labels onto 3D points (points seen in ≥2 views, majority vote); small parts (flush, soap, bar) triangulated from mask centroids/axes across views | labelled PLY |
| 4 | Room frame | Open3D RANSAC planes. Up = mean camera up-vector (people hold phones upright); floor = horizontal plane under the toilet; rear wall = vertical plane nearest the toilet's back; side wall = vertical plane ⟂ to rear wall, nearest the toilet. Frame: z up from floor, y out of rear wall, x out of side wall | `frame.json` |
| 5 | Measure + judge | below, then rules from YAML | `results.json`, evidence PNGs |

### The five checks in the room frame (each is about one line of numpy)

| # | Clause | Value | Robust estimator |
|---|---|---|---|
| 01 | 5.8.6.1(a), 460–480 | WC centreline → side wall | midpoint of toilet **x** extent (p2–p98) in the bowl-height band. Use the midpoint, not the mean: the cistern and pipes are asymmetric |
| 02 | 5.8.6.1(b), ≥750 | front edge → rear wall | p99 of toilet **y** |
| 03 | 5.8.6.1(f)(ii), 800–1100 | flush height | z of the flush-mask centroid |
| 04 | 5.8.3.1(b)(ii), 900–1200 | soap control height | z of the "dispenser button/lever" centroid; fall back to the dispenser body with `approximate: true` |
| 05 | 5.8.2.1(b), 280–300 above seat | bar axis − seat top | bar axis z = midpoint of the bar points' z extent (it is a cylinder, so surface points sit a radius off the axis) − seat top z (p95 of the seat points) |

## Reconstruction choice: lightweight, runs on a 16 GB M-series Mac

Constraint: no CUDA, 16 GB unified memory. VGGT-1B (1.19B params, ~5 GB weights, non-commercial checkpoint) stalled the laptop, so it is dropped as the default.

| Job | Tool | Why |
|---|---|---|
| Camera poses + sparse points | **pycolmap 4.2.1** (run via `uv run --with pycolmap==4.2.1`). Built-in GLOMAP `global_mapping` (chosen in the spike, see below); incremental kept as a cross-check | Most accurate free option; native on Apple Silicon; CPU only; light |
| Floor and wall planes | RANSAC on sparse points | Tiled walls and floor give plenty of features; no dense step needed |
| Flush, soap, bar | 2D masks → multi-view triangulation with COLMAP poses | A few points per object is enough |
| WC body (white ceramic, few features) | **Depth Anything 3 Small/Base** depth per image, scale+shift aligned to COLMAP sparse points in the same image | 0.03B params, runs on CPU/MPS (its example code needs a small edit to use MPS). Check the Small/Base licence |
| Heavy models (VGGT, DA3-Giant) | Only if needed, on a free cloud GPU (Colab) | Keeps the laptop out of it |

Still score the result with the **chessboard residual** (square-size spread + planarity of the 3D corners).

### Result (COLMAP, `recon.py`, 1600 px / 4096 features / 4 threads, low priority)

- **81 s total** on the M4 (features 53 s, matching 15 s, mapping 13 s); the laptop stays usable. The first attempt (2400 px / 8192 features, running alongside the VGGT download) was still extracting after 20 min.
- **99 of 116 photos registered**, 5,807 points, reprojection error 1.04 px, one shared OPENCV camera (fx ≈ 2800 px). Dropped: WC close-ups 64–67, flush shots 105–106, and ceiling/door shots. Every element still has enough views.
- **Chessboard detection must be strict:** the full 3×7 pattern only, plus a homography regularity check (residual < 5% of a square). Loose settings accepted the floor drain (photo 107) and scattered corners.
- **Scale:** each corner's camera ray is intersected with the RANSAC floor plane (the floor normal is 10° from the average camera-up). Photo 11 gives 0.11937 units per square and photo 12 gives 0.11948 (0.1% apart; 0.3% spread within each view), so **scale = 167.5 mm/unit at 20 mm squares**. Both views are near-identical, so the true uncertainty is larger than 0.1%.
- **Sanity check:** median camera height 1.31 m, maximum 1.63 m, ceiling points up to about 2.3–2.5 m. All plausible; no gross scale error.

### Spike decision: GLOMAP (`pycolmap.global_mapping`) on the same matches

- **115 of 116 photos in one model**, 5,365 points, 1.25 px, **mapping 4 s**. Only photo 101 is dropped (0 verified pairs). Incremental split into 2 models (99 + 23 photos).
- **Agrees with incremental:** after a similarity alignment on the 99 shared cameras, the median camera-centre offset is 0.04% of the scene span (~1 mm over 3 m) and the worst is 0.71% (photo 96, door side, away from the WC).
- **Recovered:** WC close-ups 64–66 (75–116 points each, usable). **Weak poses:** 105 and 106 (flush plate) see only 6 points each, so don't measure from them. Add a config rule: ignore images with fewer than ~30 registered points in the lift stage.
- **Re-measure the scale.** The 167.5 mm/unit above is in the incremental model's units (and used the biased floor-plane lift). Done: see "Stage 2 result" under "Scale".
- Files: `out/colmap/sparse/0` = GLOMAP (canonical, used by `recon.py`'s cache); `out/colmap/sparse_incremental/` = old models, kept for cross-checks.

- **Skipped: commercial tools** (Metashape, RealityScan). Their licences stop H3 from running the pipeline independently, which is a hard requirement. RealityScan also targets Windows + NVIDIA.
- **Skipped: Apple Object Capture.** It is built for single objects, and developer forums report alignment failures and scene-size limits on room-scale captures.

## Scale: don't trust "approximately 20 mm"

The brief says *approximately*. Measure the real square size from the reference photo (rectify the board with a homography and read the tape), then put it in `config/dataset.toml`. Report the scale factor and its spread. A 0.5% scale error is 5 mm at 1 m, so this alone can decide a pass or fail on 01.

### Measured from the PDF reference photo (944×522 px, extracted with PyMuPDF)

| | Left (near hand) | Right |
|---|---|---|
| Board square | 95.0 px | 95.0 px |
| Tape, 1 cm (at a fixed row; cm lines are slanted) | 50.0 px | 48.6 px |
| Implied square | 19.0 mm | 19.55 mm |

- The squares are uniform, so the board is fronto-parallel. The tape's scale changes across the photo, so the tape is **not flat**: its left end is lifted toward the camera, and the tape is cupped.
- A raised tape always looks larger than the board under it, so every tape reading **under**-estimates the square. The flattest part (right side) gives a **lower bound of 19.55 mm**.
- **Use 19.6 mm ± 0.3 mm (±1.5%)** in `config/dataset.toml`. At 470 mm that is about ±7 mm, comparable to the 20 mm window of checks 01 and 05, so it must be carried into `u`.
- Automatic tick detection fails at this resolution (thin, slanted, blurred lines; an FFT of the mm ticks gave 49.9 px/cm, biased by the lift). The numbers above are read off 7× crops with a pixel ruler. Document this as a manual calibration step.
- **Ask H3 Zoom for the original full-resolution reference photo,** or a calliper measurement of the board. That alone would cut the dominant error term.
- ~~**Scale on the current GLOMAP model:** 0.11231 / 0.11243 units per square (photos 11 and 12) → 174.4 mm/unit at 19.6 mm (177.98 at 20 mm).~~ **Superseded: biased ~3.5% low.** That lifts corners onto the global floor plane, but the board is not on that plane (next section).

### Stage 2 result (`scale.py` → `out/scale.json`): **180.3 mm/unit ± 1.5%** at 19.6 mm squares

- **In the pipeline (scale.py):** rays are intersected with a plane parallel to the floor fit, at the median height of the sparse points seen on the board. In views 11 and 12 those points sit 41 and 39 mm above the global floor; the ring of floor points around the board sits 18–21 mm above it. Result: 180.3, against 174.4 when lifting onto the floor. `test_scale.py` checks that a board raised 40 mm comes back unbiased.
- **Cross-check:** the board-plane PnP method below (another session's `board_scale`, since removed from recon.py) gives 180.9. That is 0.3% from 180.3, with the difference explained by the 1–2° board tilt, which the offset plane ignores.
- **Fallback:** with no sparse points on the board, scale.py lifts onto the floor fit and writes a warning to `scale.json`.

Notes from the PnP cross-check:

- **Method:** per photo, PnP on the undistorted corners gives the board's own plane and the camera→board distance in squares. The sparse 3D points that fall on the board give the same distance in model units. The ratio gives units per square. No floor plane is involved.
- **Why not the floor plane:** the floor next to the board sits ~0.11 u (~20 mm) above the global RANSAC floor (the floor falls to the drain). The board is tilted 0.9–1.7° from the global floor normal, and the on-board sparse points sit another ~20 mm above the local floor (board thickness). Lifting onto the global floor gave 0.1126 u/square, which is 3.5% off.
- **Agreement:** photo 11 gives 184.4 and photo 12 gives 184.3 mm/unit at 20 mm squares (7 on-board points, 0.43% spread). The two-view triangulation of the board (independent of any plane, but only a 4.5° baseline) gives 182.9, within 0.8%.
- **Strict detection:** full 7×3 grid, sub-pixel refined at full resolution, homography residual < 5% of a square in undistorted coordinates. Photo 33 (tiles by the mirror) scores 39% and is rejected; 11 and 12 score 0.4% and 0.3%.
- **Uncertainty:** 1.6% = 0.43% board fit ⊕ 1.5% square-size tolerance (19.6 ± 0.3 mm). **The square size dominates:** a calliper measurement of the board would cut `u` to ~0.5%.
- **Sanity:** median camera height 1.37 m, max 1.76 m, p99 of points 2.58 m above the floor.
- **Weak spot for new datasets:** this needs at least ~3 sparse points on the board. If a dataset has none, `recon.py` stops with a message (the brief allows manual rescaling). Fallback when needed: triangulate the board from views ≥ 10° apart.

## Uncertainty and borderline policy

- `u = sqrt(scale_term² + plane_rms² + bootstrap_std)`, where the bootstrap resamples the element's points 50× and recomputes the percentile estimator.
- **pass** if `[v-u, v+u]` lies inside the range; **fail** if it lies entirely outside; otherwise the point estimate decides and `near_threshold: true` is set.
- **unable_to_assess** with a reason when a required element or plane is missing, or a mask has fewer than N views or points.
- Every result row includes: clause, elements, value, unit, limit, outcome, `u`, margin, evidence paths.

## Files (as few as possible)

```
config/rules.toml      # clauses + limits: the only place BCA numbers live   [done]
config/dataset.toml    # images dir, square_mm ± sigma, board pattern, prompts   [done]
run.py                 # stages 1→5, one process each (libomp), cache-skip   [done]
recon.py               # stage 1: COLMAP features + matching + GLOMAP               [done]
scale.py               # stage 2: strict chessboard → rays ∩ floor plane → mm/unit  [done]
test_scale.py          # synthetic floor/board/grid checks                         [done, passing]
segment.py             # stage 3: `detect` (YOLOE) then `lift` (votes onto 3D points)  [done]
geometry.py            # stage 4: walls, roles, element rules, WC visual hull, 5 measurements  [done]
test_geometry.py       # synthetic rotated room, bar, WC box: recovers each check (5–12 mm tol)  [done, passing]
report.py              # stage 5: judge vs rules.toml, results.json/csv, plan/elevation + photo evidence  [done]
test_report.py         # decision rule: pass / fail / near-threshold / one-sided / unable_to_assess  [done, passing]
requirements.txt       # pinned: pycolmap 4.2.1, ultralytics 8.4.226, torch 2.15.0, opencv 5.1, numpy 2.5  [done]
README.md              # setup, run, technical note, AI disclosure
```

- Config is TOML, read with stdlib `tomllib`, so there is no YAML dependency.
- No `Check` class hierarchy: rules are TOML rows and the measurements are a dict of functions.
- Stage 2 run: `python scale.py config/dataset.toml out/colmap/sparse/0 out/scale.json`. It scans all registered photos at half size (59 s), finds only 11 and 12, and gives **180.30 mm/unit ± 1.5%** (board-height plane; 174.43 before that fix). The output keeps the floor plane and up vector for stage 4.

## Validation without ground truth

1. **Synthetic room** (`test_geometry.py`): planes, a box toilet and a cylinder bar with known dimensions plus noise → each check within 1 mm. This proves the geometry logic separately from the reconstruction.
2. **Repeatability:** 5 runs on random 80% image subsets → report the std per check. This is the honest error bar.
3. **Chessboard self-check:** 3D corner planarity and square-size spread → local accuracy estimate.

## Skipped (add only if time remains)

- UI or viewer → evidence PNG overlays + a labelled PLY (opens in CloudCompare or MeshLab).
- Custom-trained detector → open-vocabulary prompts in config; train only if prompts miss on new data.
- Docker → pinned `requirements.txt`; add Docker if H3's setup hits issues.

## Order and time (~2 days)

1. Get the images and check coverage of all 5 elements + chessboard (30 min)
2. Reconstruction spike, pick the engine (2 h)
3. Scale + room frame + synthetic test (3 h)
4. Segmentation + 3D lift (3 h)
5. Measurements + rules + JSON (2 h)
6. Evidence images (2 h)
7. Technical note + short screen-recorded demo (2 h)

## Data survey (116 photos in data/raw)

- All photos come from one lens: 3072×4096, 8.72 mm (23 mm equivalent, wide). Use one shared camera model with lens distortion (`OPENCV`).
- Where each element appears (photo numbers):

| Element | Photos |
|---|---|
| WC (wall-hung, lid closed) | 47–48, 56–64, 66, 68, 70–72, 75–76, 102–110 |
| Seat edge visible under the lid | 61–62, 108–109 |
| Flush plate (stainless, button + sensor) | 40–41, 46–48, 54–55, 65, 71, 102–106 |
| Soap dispenser (beige, by mirror) | 17–20, 29–30, 33–39 |
| Horizontal grab bar (L-bar on side wall) | 54–61, 69–77, 102–103 |
| Chessboard (4×8 squares = 3×7 inner corners) | valid in 11, 12 only; 107 was a false hit on the floor drain; cut off in 21, 79 |

- **Chessboard is weak.** It is small, on the floor near the door, far from the WC, and only 2 photos give a valid grid (11 and 12, almost the same view). Report the scale uncertainty honestly; it is the largest error term.
- **Rear wall for check 02 is ambiguous.** The WC hangs on a boxed-in ledge in front of the tiled wall. Treat the ledge face the WC is fixed to as the "finished rear wall" and state this in the note.
- **Seat top is hidden by the closed lid.** Measure the seat rim from side views (61–62, 108–109), not the lid top. Lid thickness alone is about the size of the 20 mm window.
- **Decoy dispenser.** A white air-freshener unit sits high on the wall by the door (6–8, 15–16, 96–98). The soap rule must choose the dispenser nearest the basin.
- **Mirror** (18–20, 33–38; photographer visible in 45). Mask it before reconstruction.
- A fold-down bar (49–50, 103) is also present. Clause 05 means the fixed horizontal bar on the side wall.

## YOLOE test (photos 59, 105, 30, 108, 55)

- **Light enough:** after a one-off warm-up, YOLOE-26-L takes about 0.3 s per photo on the M4, the small model about 0.2–1 s.
- **Good outlines, unreliable labels.** The toilet's outline is clean, but it is labelled "sink" in 3 of 5 photos, and "wall-hung toilet" never fires. The floor drain is labelled "flush plate" (0.67) even with a "floor drain" decoy. The soap dispenser is found by the small model and missed by the large one.
- **Reliable:** grab bars, the basin, the flush plate in 105 (0.73), and the flush button in 55 (0.35).
- **Fix: labels come from geometry, not just the model.** Treat sink/toilet/lid as one "white ceramic" candidate class, then decide in 3D:

| Element | Rule |
|---|---|
| WC | ceramic, top 350–550 mm above the floor, touching the rear wall |
| Basin | ceramic, top 700–950 mm |
| Flush plate/button | on a wall (< 30 mm from a wall plane), 500–1500 mm high; anything on the floor plane is a drain |
| Soap dispenser | on a wall, nearest the basin; reject anything above 1500 mm (the air freshener) |
| Horizontal grab bar | its main axis is level (< 10° from horizontal), on the side wall next to the WC |

Every rule is a config value, not a hard-coded coordinate, so it carries over to new datasets. A label must also win a majority vote across the photos that see it.

## Stage 3 result (YOLOE-26-L, 116 photos)

```
python segment.py detect config/dataset.toml out/segment
python segment.py lift   config/dataset.toml out/colmap/sparse/0 out/scale.json out/segment
```

- **Two processes on purpose:** torch and pycolmap each bundle libomp and abort when loaded together. `KMP_DUPLICATE_LIB_OK` is the documented "unsafe" workaround, so it is not used.
- **Speed and coverage:** detection takes 32 s for 116 photos (391 masks). 889 of 5,365 sparse points are labelled (≥ 2 photos and ≥ 50% of the photos that see the point).
- **Rough clusters** (80 mm linking radius, heights above the floor; sanity only, not measurements):

| Group | Cluster (mm) | Reading |
|---|---|---|
| ceramic | 351–529, flat patch at 479 | WC lid top |
| ceramic | 649–864 | basin |
| ceramic | 943–1055 | basin again or a **mirror reflection**: check in stage 4 |
| flush | 916–1085 (median 982) | flush plate |
| flush | −31 to 3 | floor drain → rejected by the "not on floor" rule |
| soap | 961–1171 (median 1129) | soap dispenser |
| soap | 2028–2059 | air freshener → rejected by the > 1500 mm rule |
| bar | 740–770 (median 753) | horizontal grab bar |
| bar | 1138–1187, 253–408 | vertical/fold-down bar parts, ledge edges |

- **Early warning for check 05:** raw bar (753) − lid top (479) ≈ 274 mm, close to the 280 mm lower limit. This ignores the bar radius, lid-vs-seat thickness and uncertainty, but it means check 05 will be decided by careful seat and bar geometry.
- **Stage 4 needs:** clustering per group, the rule table from "YOLOE test", mirror handling (points triangulated behind a wall plane), and a seat surface below the lid.

## Stage 4 result (`python geometry.py config/dataset.toml out/colmap/sparse/0 out/scale.json out/segment out/geometry`, 11 s)

**Room frame**
- RANSAC vertical planes, kept only if parallel or perpendicular to the main wall. This drops two diagonal false fits.
- Normals point into the room, toward the cameras.
- 211 points behind full-height walls are removed as mirror ghosts.
- The room is about 1.7 × 1.8 m. The tile grout on the side wall looked about 300 mm apart, but that was eyeballed from a plot, not measured, so it cannot tell 174 from 180 mm/unit. It is not used as a scale check.

**Roles**
- Rear surface: the **ledge face** the WC hangs on, which is **168 mm** in front of the tiled wall and stands about 490 mm high.
- Side wall: the perpendicular wall nearest the WC, the one carrying the horizontal grab bar.

**WC: visual hull**
- The WC is white glossy ceramic and has almost no sparse points, so its shape comes from carving a 5 mm voxel grid with YOLOE's WC outlines from 18 photos.
- A photo's outline counts only if it contains at least 50% of the WC seed points.
- Only voxels connected to the seed are kept.
- Known blind spot: every photo looks down on the lid, so a wedge above it is never carved. The lid top therefore comes from the sparse points instead (a flat patch at **481 mm**), and the hull is read only in the 120 mm band below it.
- Over-projected outlines in the hull overlay were checked on photos 108, 61, 103 and 47.

**Element picks (generic rules, never the BCA limits)**
- Flush: wall-mounted, nearest the WC. It is one 20-point cluster after widening the linking radius to 120 mm; at 80 mm the plate split, and a mislabelled bar at 564 mm won.
- Soap: wall-mounted, nearest the basin, below 1.5 m.
- Bar: a RANSAC horizontal line (1,036 mm long) parallel to the side wall.

| Check | Value | ± u | Note |
|---|---|---|---|
| 01 WC centreline → side wall | **449 mm** | 8.5 | hull width 353 mm (272–626) |
| 02 WC front → rear | **492 mm** to the ledge face | 9 | **662 mm** to the tiled wall |
| 03 Flush control | **1011 mm** | 50 | plate centre; the u is the plate's half-span/2, probably pessimistic |
| 04 Soap control | **1016 mm** | 53 | bottom + 0.25 × height (assumed push-pad position) |
| 05 Bar above seat | **285 mm** | 12 | bar axis 746 − (lid 481 − 20 mm assumed lid thickness) |

**Open points for the note / stage 5**
- **02 fails whichever surface counts as the rear wall** (492 or 662 vs ≥ 750).
- **01 and 05 sit near thresholds.** 01 is 11 mm under 460; 05's interval 273–297 straddles 280.
- The lid-thickness assumption (20 ± 8 mm) and the 0.25 soap-control fraction are documented guesses. A photo-based lid-thickness measurement would tighten 05.

## Stage 5 result (`python run.py`, ~70 s with recon + detection cached)

Run with: `uv run --python 3.12 --with-requirements requirements.txt python run.py`. Outputs go to `out/results.json` (the viewer schema in `web/app.tsx`), `out/results.csv` and `out/evidence/`.

| Check | Value ± u | Limit | Outcome |
|---|---|---|---|
| 01 WC centreline to side wall | 464 ± 9 | 460–480 | **pass, near threshold** (+4; interval crosses 460) |
| 02 WC front to rear wall | 507 ± 9 | ≥ 750 | **fail** (−243; 698 to the tiled wall also fails) |
| 03 Flush control height | 1045 ± 51 | 800–1100 | **pass** (+55) |
| 04 Soap control height | 1051 ± 54 | 900–1200 | **pass** (+149) |
| 05 Bar above seat | 294 ± 12 | 280–300 | **pass, near threshold** (+6; interval crosses 300) |

At the old floor-lift scale (174.4), 01 read 449 and failed. The scale fix is the only reason 01 now passes, so 01 hinges on the 19.6 ± 0.3 mm square size: a calliper measurement of the board is the most valuable next measurement.

**Robustness finding:** the first rerun at 180.3 lost the basin and soap and picked the wrong bar.
- Cause: wall RANSAC uses a 10 mm tolerance, so a 3.4% scale change produced a spurious wall 9.2° off-axis. It passed the 10° Manhattan filter, and its mirror-ghost cut deleted 2916 points.
- Fix: Manhattan tolerance 5° (real walls agree to ~1°).
- Lesson: mm thresholds in geometry.py interact with the scale, so rerun the whole pipeline after any scale change, never rescale the old results.

**Evidence**
- `plan_view.png`: WC hull band, side wall, ledge face and tiled wall, with the 01 and 02 dimensions drawn.
- `elevation.png`: floor, lid and seat, bar axis, flush and soap points, with the 05 dimension drawn.
- One photo per element: projected 3D points drawn over the YOLOE mask that holds them.

**Photo choice:** the photo whose same-group mask contains the most projected points.
- This rejects occluded views. The first version, "nearest camera with the centroid in frame", picked a photo that sees the WC through a wall.
- Only masks that contain points are drawn. YOLOE also labels the hand dryer "soap" and the WC lid "bar".

**Cleanup:** removed `recon.py`'s dead `board_scale`. The scale code lives in scale.py, and recon.py is now TOML.

## Risks to name in the technical note

- Mirror or glossy surfaces → holes or ghost points. Mitigation: mask the mirror and require multi-view votes.
- Seat lid up → seat points become ambiguous. Mitigation: use only the horizontal component of the seat mask.
- Tiny flush button → detector misses it → `unable_to_assess`, not a guess.
- Toilet centred between two walls → side-wall choice is ambiguous. Mitigation: choose the wall on the grab-bar side.
- Tilted photos → camera-up average is wrong. Mitigation: check it against the floor-plane normal and fail loudly if they disagree by more than 10°.
