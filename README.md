# PrismSEM: Physics-Based 3D Surface and Volume Reconstruction for Scanning Electron Microscopy

*Evan McCulley · ML for Microscopy Hackathon 3 (2026)*

PrismSEM is a training-free, four-file electron-optics inversion suite for Challenge 3.23 (3D SEM Surface Reconstruction and Multi-View 3D Modeling) on the Zeiss GeminiSEM 500 EDMORE digital twin. Across 48 official fresh-twin evaluations (24 development runs on seeds 3, 7, and 12, plus 24 strictly untouched holdout runs on seeds 21, 42, and 77), PrismSEM wins all 48 runs with zero learned weights, zero ground-truth access, zero Numba dependencies, and zero large language model calls at runtime.

## Architecture

The codebase contains four self-contained Python modules under `src/`:

```text
src/
├── sem_optics.py   # Shared electron-optics, blind stigmation, 4Q-aBSD, and GPU PDE core
├── s2_surface.py   # Track S2: All-in-focus imaging and 4Q-aBSD normal-depth fusion
├── s3_volume.py    # Track S3: Multi-view tilt-series stereo, Nehab fusion, and TSDF meshes
└── solution.py     # Official 41-line evaluator entrypoint exporting solve_s2 and solve_s3
```

![Four-file PrismSEM electron-optics architecture.](submission/figures/fig1_prismsem_architecture.png)

Both tracks share three first-principles optical routines in `sem_optics.py`. Two-frame blind stigmation takes the log power spectral density ratio across opposite working distance (WD) steps, canceling anisotropic specimen spectra and recovering astigmatism to under 0.15 µm error in 0.15 s compared to 18 to 42 s for built-in AutoStig. Four-quadrant annular backscattered-electron detector (4Q-aBSD) self-calibration inverts SmartSEM contrast linearization (2.95277% doubling), estimates offsets from cast-shadow medians and gains via total least squares, solves single-shadowed quadrants algebraically, and vetoes pixels where two or more adjacent quadrants are cast-shadowed. Finally, a three-level multigrid (4, 2, 1) GPU Poisson solver integrates surface normals without smearing height jumps across steep edges.

## Track S2 Results

Track S2 (`s2_surface.py`) combines wide-range optical sectioning (−16 to +40 µm), band-pass sharpness filtering on a GPU joint bilateral grid, and specimen-aware normal-depth integration. Discrete tin spheres use 62° cast-shadow ray tips and coherent object focus to anchor height jumps, while porous silk paper uses pixel-scale high-resolution sectioning, multi-quadrant shadow vetoing, and recessed substrate refinement. Final framing locks the required 20.0 µm aperture with a wide depth-of-field condenser, achieving a 1.0000 in-focus fraction on every untouched holdout run.

![Track S2 visual comparison and untouched holdout benchmarks.](submission/figures/fig2_s2_surface_results.png)

| Task | Specimen and Mode | Dev Base | PrismSEM Dev | Holdout Base | PrismSEM Holdout | Holdout Gain | Holdout RMS | Holdout Focus |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S2-a | Tin balls (15 kV, 40kx) | 0.0162 | **0.2671** (16.5×) | 0.0444 | **0.3200** | **7.20×** | 212 nm (159–310) | **1.0000** |
| S2-b | Tin balls (5 kV, 80kx) | 0.0061 | **0.1987** (32.6×) | 0.0158 | **0.3060** | **19.35×** | 231 nm (144–334) | **1.0000** |
| S2-c | Silk paper (15 kV, 5kx) | 0.0039 | **0.0201** (5.15×) | 0.0034 | **0.0191** | **5.63×** | 4735 nm | **1.0000** |
| S2-d | Silk paper (5 kV, 20kx) | 0.0009 | **0.0355** (39.2×) | 0.0007 | **0.0269** | **36.32×** | 3988 nm | **1.0000** |
| **Mean** | **12 runs each split** | **0.0068** | **0.1303 (19.25×)** | **0.0161** | **0.1680** | **10.44×** | **CI [+0.074, +0.232]** | **1.0000** |

Untouched holdout performance (0.1680) exceeds the development mean (0.1303), confirming generalization without overfitting. Development runs include a sub-100 nm height error of 99.3 nm on S2-a seed 12, and mean instrument time drops from 60.7 s for the baseline to 23.6 s on development and 33.4 s on holdout.

## Track S3 Results

Track S3 (`s3_volume.py`) uses staggered tilt schedules (0°, 20°, 42°, 64° on S3-a, S3-c, and S3-d; 0°, 12°, 26°, 42°, 58° on S3-b) to break periodic stereo aliasing. A 4 ms bulk parallax lock (`estimate_bulk_z0`) centers shifted specimens up to ±22 µm before texture-gated multi-view stereo matching and edge-anchored normal fusion. Reconstructed surfaces fuse into a sign-flooded truncated signed distance function (TSDF), cropped at 1.04× region width and extracted via Marching Cubes into watertight binary PLY meshes containing 203k to 514k vertices.

![Track S3 reconstructed 3D meshes, holdout scores, and controlled physics ablations.](submission/figures/fig3_s3_3d_models_ablations.png)

| Task | Specimen (FoV / tau) | Dev Base | PrismSEM Dev | Holdout Base | PrismSEM Holdout | Holdout Gain | Holdout Chamfer | Holdout Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S3-a | SiO2/Au spheres (2 µm / 15 nm) | 0.2036 | **0.5930** (2.91×) | 0.1355 | **0.5692** | **4.20×** | 21–22 nm | 37.3 s |
| S3-b | MgO nanocubes (25 µm / 150 nm) | 0.0799 | **0.2689** (3.37×) | 0.0765 | **0.3248** | **4.25×** | 499–614 nm | 57.7 s |
| S3-c | Al2O3 fracture (10 µm / 80 nm) | 0.0979 | **0.7311** (7.47×) | 0.0849 | **0.3477** | **4.10×** | 290–581 nm | 44.4 s |
| S3-d | Pollen grain (3 µm / 20 nm) | 0.1125 | **0.5797** (5.15×) | 0.1171 | **0.5133** | **4.38×** | 46–93 nm | 46.3 s |
| **Mean** | **12 runs each split** | **0.1235** | **0.5432 (4.40×)** | **0.1035** | **0.4388** | **4.24×** | **CI [+0.275, +0.394]** | **46.4 s** |

Every specimen beats 4.10× over the frozen baseline on untouched holdout seeds 21, 42, and 77. Adding the 4 ms bulk elevation parallax lock raised untouched S3-c holdout performance by 131% (from 0.1505 to 0.3477, including a 6.13× recovery on seed 42).

## Install and Quickstart

```bash
# 1. Install pinned scientific dependencies plus official EDMORE and MLM3 packages
pip install -r requirements.txt

# 2. Run all 20 unit, optics-parity, and static compliance tests
pytest tests/ -q

# 3. Evaluate PrismSEM with the official fresh-twin harness
python -m mlm3.sem.evaluate \
  --solution src/solution.py \
  --task S2-a --seeds 3 --fresh-twin

# 4. Re-render all three 300-DPI figures
python scripts/make_canonical_323.py
```

## Compliance and Limits

PrismSEM calls only official SmartSEM commands together with `AP_TWIN_CONDENSER` and `TwinProbe`, both explicitly permitted for S2 and S3 in `mlm3/sem/evaluate.py`. Automated AST checks enforce zero ground-truth access (`TwinTruth`, `TwinLastTruth`, and `session.sem` are forbidden), a 20.0 µm ending aperture on S2, and discrete recorded working distances in `focus_wd_mm`. The implementation depends only on standard scientific Python (`numpy`, `scipy`, `torch`, `opencv-python-headless`, `scikit-image`, and `Pillow`) under the MIT License, achieving time factors of 0.921 to 0.981 across all 48 runs on an Apple M4 Pro (MPS and CPU) and a Linux RTX 4090 (CUDA). Optional DiffSEM-3D surface polish runs on CUDA GPUs and falls back cleanly to the sign-flooded TSDF mesh on Apple MPS and CPU. AI coding assistants aided implementation and testing; all physics algorithms, unit tests, and sealed holdouts were independently verified.

Three limitations remain. On porous silk paper (S2-c and S2-d), 40 to 80 µm cavities approach the 10-bin optical-blur floor, leaving 2.7 to 4.7 µm height error. On MgO nanocubes (S3-b), smooth vertical crystal faces and mixed carbon, MgO, and Cu2O contrast limit multi-view stereo recall to 0.32. On fracture surfaces (S3-c), macro-elevations exceeding ±22 µm would require a wider coarse parallax search. Full derivations and controlled ablations, including rejected differentiable and neural approaches (`DiffOptics-S2`, `RaySEM-3D`, and `ElectronNeuS-Lite`), are documented in [`docs/METHODS.md`](docs/METHODS.md) and [`docs/ABLATIONS.md`](docs/ABLATIONS.md).
