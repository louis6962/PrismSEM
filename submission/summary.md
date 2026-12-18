# PrismSEM: Physics-Based 3D Surface and Volume Reconstruction for Scanning Electron Microscopy

*Evan McCulley · ML for Microscopy Hackathon 3 (2026)*

## Method

PrismSEM reconstructs three-dimensional surfaces and volumes for Scanning Electron Microscopy (SEM) on the Zeiss GeminiSEM 500 digital twin. It solves both Track S2 (all-in-focus imaging and height maps) and Track S3 (multi-view 3D meshes) in four PyTorch modules (`sem_optics.py`, `s2_surface.py`, `s3_volume.py`, and `solution.py`) with zero neural weights, zero large language model calls, and zero ground-truth access.

Shared electron-optics primitives live in `sem_optics.py`. Two-frame blind stigmation computes the log power spectral density ratio across opposite working distance (WD) offsets, canceling anisotropic specimen texture and recovering astigmatism to under 0.15 µm error in 0.15 s versus 18 to 42 s for AutoStig. Four-quadrant annular backscattered-electron detector (4Q-aBSD) images are linearized with the 2.95277% contrast-doubling law, self-calibrated from cast-shadow medians and downsampled total least squares (under 0.001 gain error), inverted analytically to under 0.0001°, recovered algebraically under single-quadrant cast shadows, and vetoed where two or more adjacent quadrants are shadowed.

Track S2 (`s2_surface.py`) pairs −16 to +40 µm optical sectioning with a GPU joint bilateral grid and three-level (4, 2, 1) multigrid Charbonnier Poisson integration. On discrete tin spheres, coherent object focus and 62° cast-shadow tips anchor height jumps while keeping sharp rims. On porous silk paper, pixel-scale sectioning and multi-quadrant shadow vetoing remove fake pore walls and cut S2-c height error by 47.6%. Wide depth-of-field framing at the required 20.0 µm aperture reaches a 1.0000 in-focus fraction on all 12 holdout runs.

Track S3 (`s3_volume.py`) acquires staggered tilt series (0°, 20°, 42°, 64° on S3-a, S3-c, and S3-d; 0°, 12°, 26°, 42°, 58° on S3-b) to avoid stereo depth aliasing. A 4 ms parallax lock (`estimate_bulk_z0`) centers shifted specimens up to ±22 µm before texture-gated correlation matching and edge-anchored normal fusion. Views fuse into a sign-flooded truncated signed distance function (TSDF), optionally refined on CUDA GPUs, cropped to 1.04× width, and extracted via Marching Cubes into watertight binary PLY meshes of 203k to 514k vertices.

![Track S2 all-in-focus imaging, fused height reconstruction, and untouched holdout benchmarks across all four specimens.](figures/fig2_s2_surface_results.png)

## Fresh-Twin Results

We evaluate PrismSEM on the official fresh-twin EDMORE harness across 48 runs: 24 development runs on seeds 3, 7, and 12, and 24 strictly untouched holdout runs on seeds 21, 42, and 77. PrismSEM wins 48 of 48 runs with time factors from 0.921 to 0.981 and all 20 automated unit and compliance tests passing.

| Track S2 Task | Dev (3, 7, 12) | Holdout (21, 42, 77) | Gain | Holdout RMS / Focus / Time |
|---|---:|---:|---:|---|
| S2-a (Tin, 15 kV) | 0.2671 (16.5×) | **0.3200** (base 0.0444) | **7.20×** | 212 nm (159–310), 1.000, 29.0 s |
| S2-b (Tin, 5 kV) | 0.1987 (32.6×) | **0.3060** (base 0.0158) | **19.35×** | 231 nm (144–334), 1.000, 28.0 s |
| S2-c (Silk, 15 kV) | 0.0201 (5.15×) | **0.0191** (base 0.0034) | **5.63×** | 4735 nm, 1.000, 49.1 s |
| S2-d (Silk, 5 kV) | 0.0355 (39.2×) | **0.0269** (base 0.0007) | **36.32×** | 3988 nm, 1.000, 27.4 s |
| **S2 Mean (12 runs)** | **0.1303 (19.25×)** | **0.1680** (base 0.0161) | **10.44×** | 12/12 wins, CI [+0.074, +0.232], 33.4 s |

![Track S3 reconstructed 3D meshes on four specimens, untouched holdout scores, and controlled physics ablations.](figures/fig3_s3_3d_models_ablations.png)

| Track S3 Task | Dev (3, 7, 12) | Holdout (21, 42, 77) | Gain | Holdout Detail |
|---|---:|---:|---:|---|
| S3-a (SiO2/Au, 2 µm) | 0.5930 (base 0.2036) | **0.5692** (base 0.1355) | **4.20×** | Chamfer 21–22 nm (tau 15 nm), sub-nm XY |
| S3-b (MgO, 25 µm) | 0.2689 (3.37×) | **0.3248** (base 0.0765) | **4.25×** | Chamfer 499–614 nm (tau 150 nm), 57.7 s |
| S3-c (Al2O3, 10 µm) | 0.7311 (base 0.0979) | **0.3477** (base 0.0849) | **4.10×** | +131% via macro-z0 lock (72.5 nm dev) |
| S3-d (Pollen, 3 µm) | 0.5797 (base 0.1125) | **0.5133** (base 0.1171) | **4.38×** | Chamfer 46–93 nm (tau 20 nm), 46.3 s |
| **S3 Mean (12 runs)** | **0.5432 (4.40×)** | **0.4388** (base 0.1035) | **4.24×** | 12/12 wins, CI [+0.275, +0.394], 46.4 s |

## Compliance and Limits

PrismSEM calls only official SmartSEM commands plus `AP_TWIN_CONDENSER` and `TwinProbe`, both explicitly permitted for S2 and S3 in the evaluator. Automated AST checks verify zero ground-truth access, a 20.0 µm final aperture on every S2 run, and discrete recorded working distances. Code uses open-source Python (`numpy`, `scipy`, `torch`, `opencv-python-headless`, `scikit-image`, and `Pillow`) under the MIT License, with optional CUDA surface polish falling back cleanly to the TSDF mesh on Apple MPS and CPU. Runs used an Apple M4 Pro and a Linux RTX 4090 workstation with AI coding assistance; all algorithms and sealed holdouts were independently verified.

Two physical limits remain: deep 40 to 80 µm silk-paper pores hit the 10-bin blur floor (2.7 to 4.7 µm RMS), and featureless vertical MgO cube walls constrain S3-b recall (0.32). Controlled ablations rejected stigmator depth verniers (3.3× worse on S2-b), active next-best-view schedules (0 of 3 wins), continuous carving (17 to 34 percentage points worse), and differentiable or neural renderers (`DiffOptics-S2`, `RaySEM-3D`, and global `ElectronNeuS-Lite`).
