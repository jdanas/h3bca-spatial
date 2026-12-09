# BCA accessible-toilet checks from photos

Takes ordinary photos of an accessible toilet (with a chessboard on the floor for scale), builds a 3D model, and checks five BCA 2025 Chapter 5 dimensions. Each check gets a measured value ± uncertainty and a result: **pass**, **fail**, or **unable to assess**. It runs on a laptop with no GPU, cloud service or API key.

- **Download:** [latest release](https://github.com/jdanas/h3bca-spatial/releases/latest) (source code, prebuilt outputs `h3bca-outputs.zip`, 3-minute demo video `h3bca-demo.mp4`)
- **How it works in detail:** [technical note](docs/technical-note.md) (method, uncertainty, validation, assumptions, limitations)

## Results on the supplied dataset (116 photos)

| # | What is checked | BCA clause | Measured | Allowed | Result |
|---|---|---|---|---|---|
| 01 | WC centreline to side wall | 5.8.6.1(a) | 464 ± 10 mm | 460–480 | pass, **needs human review** |
| 02 | WC front edge to rear surface (ledge) | 5.8.6.1(b) | 508 ± 10 mm | ≥ 750 | **fail** |
| 03 | Flush button centre height | 5.8.6.1(f)(ii) | 1045 ± 52 mm | 800–1100 | pass |
| 04 | Soap dispenser lowest point height | 5.8.3.1(b)(ii) | 1002 ± 18 mm | 900–1200 | pass |
| 05 | Grab bar height above closed lid | 5.8.2.1(b) | 268 ± 8 mm | 280–300 | **fail** |

- **Repeatable:** three from-scratch runs from a fresh clone gave the same results; values agreed within 17 mm (02) and within 5 mm for the others.
- **Robust:** five runs on random 80% photo subsets gave the same results too ([§7](docs/technical-note.md#7-validation)).
- **"Needs human review"** means value ± uncertainty crosses a limit, so the pass or fail rests on the point estimate alone. Treat 01 as unresolved, not a clear pass. 03 is close too (its upper edge reaches 1099.9 mm in one run).

## What it looks like

Results page: each check with its clause, value, allowed range, result and evidence.

![Results page](docs/results.png)

3D model page: the detected room as labelled solids, with each check's dimension.

![3D model page](docs/model.png)

## Run

**You need:** Python 3.12, about 2 GB of free disk, and internet on the first run (it downloads ~320 MB of detector weights). Tested on macOS (Apple M4).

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

Next time, only activate the venv and run `python run.py`. If a package is missing, `run.py` stops at once and prints the install command.

### 3. Look at the results

Everything is in `out/`:

- `out/results.csv` and `out/results.json`: the five checks with clause, value, uncertainty, limit, result and margin.
- `out/evidence/`: plan and elevation drawings with the measured dimensions, plus one annotated photo per element.
- `out/colmap/sparse/0/` and `out/scale.json`: the 3D model and its scale.

To see the pages shown above, install [Bun](https://bun.sh), then run `bun install --cwd web` and `bun web/serve.ts out`, and open http://localhost:3000 . It has four pages:

- **Results** (`#results`)
- **3D model** (`#model`): drag to rotate; **Step through** shows one check at a time.
- **New check** (the home page): drop photos of another toilet and press **Check compliance**.
- **Photos & runs** (`#pick`): rerun the checks on a subset of the photos.

The browser runs the pipeline with uv if installed, else `.venv/bin/python`, else `python3`. Set `PIPELINE_PY` to use another command.

## How it works

1. **Photos → 3D model.** COLMAP finds and matches features and GLOMAP builds the model (via pycolmap). GLOMAP is randomised and sometimes builds a broken model, so it tries seeds until the room comes out square.
2. **Scale.** The chessboard's squares give millimetres per model unit (± 1.7%, the largest error).
3. **Find the fittings.** YOLOE outlines objects in each photo, and the outlines are voted onto the 3D points. Its labels are unreliable, so each fitting is picked by a 3D rule instead. Example: the WC is the ceramic object whose top is 350–550 mm above the floor.
4. **Room frame.** The floor and walls are fitted as planes. The white WC has few 3D points, so its shape comes from its outlines in 18 photos (a visual hull).
5. **Judge.** Each check is a distance ± uncertainty, compared with the limits in `config/rules.toml`. If a fitting isn't found, that check reports **unable to assess** with the reason.

Five scripts, one per step: `recon.py`, `scale.py`, `segment.py`, `geometry.py`, `report.py`. `run.py` runs them in order. Tests: `python test_scale.py`, `python test_geometry.py`, `python test_report.py`.

## Assessor's clarifications applied

- **02:** measured to the face of the boxed-in ledge behind the WC, not the tiled wall. The tiled wall gives 687 mm, which also fails.
- **03:** measured to the centre of the flush button, taken as the centre of the flush plate.
- **04:** measured to the lowest point of the soap dispenser.
- **05:** the seat height is the top of the closed lid.
- **Close to a limit:** the result keeps its pass or fail but is flagged "needs human review".

## Main limitations

- **Scale comes from one small chessboard** far from the WC. Its ± 1.7% (± 8 mm at 470 mm) is what leaves 01 unresolved. Measuring the board with a calliper would cut it to about 0.3%.
- **Tested on one real room only.** A mirrored room, a room with no ledge and a raised lid are covered by synthetic tests.
- **The uncertainty doesn't include photo coverage.** With fewer photos, 02 varies by up to 62 mm. The results here hold because those checks are far from their limits.

All limitations, and the improvements that would fix them, are in the [technical note](docs/technical-note.md#9-limitations).

## Dependencies and AI disclosure

pycolmap 4.2.1, OpenCV 5.1, NumPy 2.5, PyTorch 2.15 and Ultralytics 8.4.226 with YOLOE-26-L. Ultralytics is **AGPL-3.0**: anyone who distributes the pipeline or offers it as a service must release their source. YOLOE is the only AI model at runtime, and it runs locally. The code was written with an AI coding assistant (Claude Code). Versions and licences are in [§12 of the technical note](docs/technical-note.md#12-dependencies-models-and-ai-disclosure).
