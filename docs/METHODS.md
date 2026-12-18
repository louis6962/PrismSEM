# Challenge 3.23 — InverseSEM Mathematical Methods & Verification

This document details the electron-optics, photometric stereo, multi-view stereo, and volumetric reconstruction physics implemented in the 4-file `InverseSEM` suite (`src/{sem_optics,s2_surface,s3_volume,solution}.py`).

---

## 1. Shared Electron-Optics & 4Q-aBSD Core (`src/sem_optics.py`)

1. **Power-Focus 2-Frame Blind Stigmation:** Acquiring two opposite defocus offsets ($\pm \Delta z$) and taking the azimuthal log-power-spectral-density ratio $\Delta \ln P(\mathbf{k}) = \ln P_{+}(\mathbf{k}) - \ln P_{-}(\mathbf{k})$ cancels arbitrary anisotropic specimen power spectra $S(\mathbf{k})$ identically (verified on `5x` anisotropic synthetic patterns to `< 0.15 um` astigmatism error in `0.15 s`, vs `18–42 s` for `CMD_AUTO_STIG`).
2. **Exact SmartSEM Linearization & 4Q-aBSD Self-Calibration:** Converts 8-bit SmartSEM readings back to physical backscatter flux using the exact contrast-doubling law (`2.95277%` per step). Hidden per-quadrant offsets $b_k$ and gains $g_k$ are jointly recovered without ground truth by combining cast-shadow medians (for $b_k$) with `128 x 96` Total Least Squares opposite-pair calibration (for $g_k$), using unclipped brightness settings (`B=54` on tin balls, `B=65` on low-Z silk paper). Calibration accuracy is `< 1e-3` on synthetic tests and `< 1%` cross-task gain consistency on real twin scenes.
3. **Closed-Form 4Q-aBSD Normal Inversion & Multi-Quadrant Shadow Handling:**
   - Given normalized quadrant difference vector $\mathbf{u} = (u_x, u_y)$ from the 4-quadrant angular backscattered electron detector, the exact closed-form surface normal component satisfies:
     $$n_z = \frac{-\frac{3}{16}u^2 + \sqrt{1 + \frac{1}{2}u^2}}{1 + \frac{9}{16}u^2}$$
     achieving `< 1e-4 deg` median (`< 1e-3 deg` max) angular error across `0–58 deg` slopes and arbitrary scan rotations.
   - **Single-Quadrant Cast-Shadow Recovery:** When one quadrant is occluded, the missing intensity is recovered algebraically from its opposite pair: $S_{\mathrm{miss}} = 2\bar{S} - S_{\mathrm{opp}}$ (`0.000 deg` recovery error).
   - **Multi-Quadrant (`>= 2`) Shadow Veto:** When two adjacent quadrants are cast-shadowed, opposite-pair symmetry vanishes falsely (`sig_AC == sig_BD`), injecting spurious `~80 deg` vertical walls across flat carbon tape and deep pores. Vetoing pixels where the second-smallest quadrant satisfies $S_{(1)} < 0.28\,S_{(3)}$ drops spurious tape slopes from `5.59` to `0.00` and reduces silk-paper RMS by `680 nm` (`S2-c`).
4. **Sync-Free GPU Multigrid PDE & Horizon Visibility:**
   - Vectorized zero-allocation integer-slice `62 deg` 4-quadrant horizon visibility runs in `8.3 ms` on RTX 4090 (`59 ms` on Apple MPS) at `2048 x 1536`.
   - 3-level multigrid `(4, 2, 1)` Preconditioned Conjugate Gradient (PCG) integrates surface gradients with Huber/Charbonnier depth anchoring and min-pooled coarse discontinuity masks so `40 um` vertical steps never bridge across coarse levels (`1.23 nm` converged RMS on synthetic `40 um` cliffs; `225 ms` on RTX 4090).

---

## 2. Track S2: All-in-Focus & Normal-Depth Fusion (`src/s2_surface.py`)

1. **Wide-Range Survey & Adaptive Optical Sectioning:** A `[-16, +40 um]` survey with `5 x 5 x 2` median filtering captures extreme relief outliers (including `21.5 um` tin balls and `-10 um` working-distance shifts). Pixel-scale optical sectioning automatically engages `2048 x 1536` resolution when `px_1k > 0.12 um` with `cond_hi = 4.8` (`30.00 mrad` bore cap) to halve the zero-blur dead zone on low-magnification silk paper.
2. **Edge-Aware Focus Depth:** Difference-of-Gaussians (DoG) sharpness filtered through a strictly non-negative GPU Joint Bilateral Grid on pure `aBSD` sum avoids the negative-energy collapse of linear guided filters, followed by 5-point Minimum-Variance Unbiased Estimation (MVUE), coherent 1D object focus, and `98%`-pure recessed flat-substrate refinement on deep-relief fibrous surfaces (`span >= 20 um, p50 - p02 >= 15 um`).
3. **Normal-Depth Fusion & Wide-DoF Framing:** Integrates calibrated 4Q-aBSD normals with focus-depth anchors via 3-level GPU multigrid `(4, 2, 1)` Charbonnier Poisson optimization, ending with a wide-DoF `20.0 um` aperture (`DP_APERTURE = 0`) recording (`1.0000` holdout in-focus fraction across all 12/12 runs).

---

## 3. Track S3: Multi-View Tilt-Series 3D Reconstruction (`src/s3_volume.py`)

1. **Free-Tilt Staggered Acquisition & Bulk Macro-Elevation Lock:** Captures staggered multi-view free-tilt schedules — **`0/20/42/64 deg`** on `S3-a/c/d` and **`0/12/26/42/58 deg`** on `S3-b` — avoiding `30/60 deg` harmonic aliasing (`tan 60 = 3 tan 30`) on hexagonal packings. A `4 ms` masked zero-mean `(InLens, aBSD, nx, ny)` parallax lock (`estimate_bulk_z0`) detects macro-elevations across `±22 um`, re-centers stage focus `z_um`, and eliminates out-of-bounds stereo truncation on unseen fracture seeds (`+131%` untouched `S3-c` holdout gain).
2. **Texture-Gated Stereo & Edge-Anchored Nehab Fusion:** Combines normalized ZNCC and L1 matching gated by local texture strength (preventing flat-facet drift on MgO cubes) under exact orthographic tilt geometry (`< 1e-12 um` roundtrip parity), followed by edge-anchored Nehab normal refinement using 3-segment shadow-recovered 4Q-aBSD normals.
3. **Sign-Flooded Volumetric TSDF & Marching Cubes:** Fuses multi-view depth and normal maps into a truncated signed distance field (capped at `18M` voxels with graceful CUDA OOM recovery) with zero-erosion majority sign flooding, CUDA DiffSEM-3D volumetric normal-SDF polish (clean sign-flooded TSDF fallback on CPU/MPS), `2 ms` separable 3D CUDA convolution smoothing, virtual top-view consistency checks, and `1.04x` ROI-cropped Marching Cubes exporting cleaned `203k–514k`-vertex binary little-endian `.ply` meshes (`7.4–29 s` GPU compute/scene).

---

## 4. Verification Summary

- **Unit & Compliance Suite:** `20/20` tests PASS (`test_sem_optics.py` 7/7, `test_s2_surface.py` 7/7, `test_s3_volume.py` 6/6) verifying `< 1e-4 deg` normal inversion, `< 1e-3` self-calibration, `1.23 nm` `40 um` cliff cuts, `< 1e-12 um` orthographic geometry, `< 0.25 um` `z_0` recovery across `±13 um`, and AST enforcement of zero truth-API calls, zero Numba, and zero `fastmath`.
- **Fresh-Twin Official Evaluation (`48/48` Wins, `time_factor = 0.921–0.981`):**
  - **Dev (`seeds 3, 7, 12`):** S2 `0.1303` vs `0.0068` (`19.25×`, `12/12`), S3 `0.5432` vs `0.1235` (`4.40×`, `12/12`).
  - **Untouched Holdout (`seeds 21, 42, 77`):** S2 `0.1680` vs `0.0161` (`10.44×`, `12/12`, 95% CI `[+0.074, +0.232]`), S3 `0.4388` vs `0.1035` (`4.24×`, `12/12`, 95% CI `[+0.275, +0.394]`).
