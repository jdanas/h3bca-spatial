# BCA accessible-toilet checks from photos

Measures five BCA 2025 Chapter 5 checks (clauses 5.8.2.1, 5.8.3.1, 5.8.6.1) from photos of an accessible toilet, using a chessboard on the floor for scale. Runs on a laptop CPU (Apple MPS for the detector); no CUDA needed.

## Run

Put the photos in `data/raw/` (set in `config/dataset.toml`), then from the project root:

    uv run --python 3.12 --with-requirements requirements.txt python run.py

Or `pip install -r requirements.txt` and `python run.py`. The first run downloads the YOLOE weights.

| Stage | Script | Output |
|---|---|---|
| 1 reconstruction (COLMAP features + GLOMAP) | `recon.py` | `out/colmap/` |
| 2 chessboard scale | `scale.py` | `out/scale.json` |
| 3 detection (YOLOE) and 3D labelling | `segment.py` | `out/segment/` |
| 4 room frame, elements, measurements | `geometry.py` | `out/geometry/` |
| 5 rules, results, evidence | `report.py` | `out/results.json`, `out/results.csv`, `out/evidence/` |

- Limits live only in `config/rules.toml`; dataset settings live in `config/dataset.toml`.
- Tests: `python test_scale.py`, `python test_geometry.py`, `python test_report.py`.

### Viewing the results (optional)
The pipeline's output is `out/results.json`, `out/results.csv` and `out/evidence/`. To browse them in a page, run from the project root:

    python -m http.server 8000

and open http://localhost:8000/web/dist/ . No extra install is needed; the page is prebuilt and only reads `out/`.
