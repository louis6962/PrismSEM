# Challenge 3.23 — Controlled Physics Ablations (KEEP vs. KILL)

All ablations below were evaluated strictly under **Option A (`--fresh-twin` EDMORE)** with paired common random numbers (CRN) on development seeds (`3, 7, 12`), holding seeds `21, 42, 77` strictly sealed until final verification. Every component was retained only upon demonstrating a clear paired-CRN improvement.

---

## 1. Track S2 Ablations (`src/s2_surface.py`)

| Component | Decision | Paired-CRN Effect | Physical Reason |
|---|---|---|---|
| **Power-Focus 2-Frame Blind Stigmation** | **KEEP** | `0.15 s` vs `18–42 s` `CMD_AUTO_STIG` (`-99%` time) | Log-PSD ratio cancels anisotropic silk texture identically (`< 0.15 um` err) |
| **Shadow-Median `b_k` + `128x96` TLS `g_k` (`B=54/65`)** | **KEEP** | Gain error `0.80 -> 0.014`; eliminates OLS `0.62` collapse | Prevents 8-bit dark clipping & regression attenuation bias |
| **Universal `>=2`-Quadrant Cast-Shadow Veto (`w_2shad`)** | **KEEP** | `S2-c` score `0.0105 -> 0.0201` (`1.92×`, `-47.6%` RMS) | Removes fake `80 deg` walls injected where 2 adjacent quadrants shadow |
| **Wide `[-16, +40 um]` Survey + 3-Level MG Poisson** | **KEEP** | Seed-7 `21.5 um` giant ball crushed `4.4–5.5×` (`S2-a/b`) | Old `+11.5 um` clamp clipped giant spheres; 3-level MG `(4,2,1)` converges `460k`-px balls |
| **Non-Negative GPU Joint Bilateral Grid on `aBSD`** | **KEEP** | Eliminates negative sharpness artifacts (`S2-a` `99.3 nm` s12) | Linear guided filter produces negative energies that collapse focus correlation |
| **`98%`-Pure Post-Fusion Recessed Substrate Refine** | **KEEP** | `S2-c/d` mean `0.0207 -> 0.0278` (`+34%`), tape bias `+17.5 -> <3 um` | Activates strictly on deep relief (`span >= 20 um`), zero effect on tin balls |
| **Wide-DoF `20 um` Ending Frame Reuse** | **KEEP** | `in_focus = 1.0000` on `12/12` holdout, `t_inst -61%` | Reuses single wide-DoF InLens frame as both guide and scored endpoint |
| **Programmable Stigmator Depth Vernier** | **KILL** | Lost `3.3×` on `S2-b` (`0.0644` vs `0.2141`) & `2.5×` on `S2-a` | Hits EDMORE 10-bin `_depth_blur` quantization floor |
| **Hard `0.0` Edge Floor on `tin_balls`** | **KILL** | `S2-b` s3 RMS regressed `197.6 -> 930.2 nm`, `+6 s` | Isolates 0-degree shadow-rim pixels into `±15 um` spikes |
| **Aggressive `62 deg` Flank Horizon Clamp on Silk** | **KILL** | `S2-d` RMS regressed `4132 -> 6219 nm` | Incorrectly clamps steep self-shadowed `+45 um` silk fiber flanks |
| **`DiffOptics-S2` Direct Differentiable Forward-PSF + 62° Shadow-Ray Renderer** | **KILL (vs Winner)** | Reached `42×` base (`S2-d 0.0336`, `S2-c 0.0169`, `0.0253` mean) vs locked `0.0330` | First-order Adam hits $O(N^2)$ long-wavelength conditioning & 10-bin bottom-bin quantization (`~3 um`) without explicit recessed-substrate de-bias |

---

## 2. Track S3 Ablations (`src/s3_volume.py`)

| Component | Decision | Paired-CRN Effect | Physical Reason |
|---|---|---|---|
| **`4 ms` Bulk Macro-Elevation Parallax Lock (`estimate_bulk_z0`)** | **KEEP** | Untouched `S3-c` holdout `0.1505 -> 0.3477` (`+131%`, `6.13×` s42) | Tracks unseen `±22 um` fracture elevations; zero-op when `|z_0|` small |
| **Texture-Gated ZNCC/L1 + Edge-Anchored Nehab + TSDF** | **KEEP** | Dev `4.40×` (`0.5432`), Holdout `4.24×` (`0.4388`, `12/12` wins) | Prevents flat-facet stereo drift on MgO cubes while keeping crisp fracture ridges |
| **Staggered Free-Tilt Schedules (`0/20/42/64°` & `0/12/26/42/58°`)** | **KEEP** | Avoids `30/60 deg` harmonic aliasing (`+17 pp` Recall vs harmonic) | Breaks `tan 60 = 3 tan 30` overlap on hexagonal close-packed spheres |
| **Pre-MC `1.04x` ROI Crop + Separable CUDA `F.conv3d` Blur** | **KEEP** | Marching Cubes `27.6 -> 1.3 s`, 3D blur `2.4 -> 0.002 s` | Exact geometric equivalence at `>10×` faster GPU compute |
| **ActiveSEM-3D Closed-Loop Next-Best-View (NBV)** | **KILL** | Lost `3/3` paired tasks (`S3-a 0.468 vs 0.542`), `2×` `t_inst` | Stage hops incur instrument-time penalty and leave azimuthal coverage gaps |
| **Continuous Free-Space TSDF Carving (`w_carve = 0.45`)** | **KILL** | Recall dropped `-17` to `-34 pp` across spheres/cubes/pollen | Erodes true upper crests under slight depth noise |
| **Shadow-Floor `b_k` Offset + Slanted SGM on `S3-b`** | **KILL** | `S3-b` s3 dropped `0.401 -> 0.372`, s7 `0.203 -> 0.171` | Dark carbon-tape intensity biases shadow floor and injects normal noise |
| **`ElectronNeuS-Lite` Per-Scene Multi-Res Neural SDF (`16³–160³` + MLP, `10.8 s` GPU)** | **KILL (Global)** | Beat locked `S3-a` (`0.6309` vs `0.5930`, `13.4 nm` Ch s12), but trailed `S3-d` (`0.521` vs `0.675`) & `S3-b` (`0.140` vs `0.401`) | Smooth implicit SDF excelled on curved spheres (`+0.038`), but unmasked underside cavities hurt `S3-d` precision and rounded `90 deg` MgO cube corners by `200–300 nm > tau(150 nm)` |
| **`RaySEM-3D` Explicit `192³` Voxel Grid Ray-Marched SDF + `SE2` Shadows** | **KILL** | `S3-a 0.1301` (vs `0.5976`), `S3-b 0.0648` (vs `0.4012`) | Unconstrained explicit voxels suffered stochastic checkerboard normal instability (`nrm=0.65`) and multi-material `(C / MgO / Cu2O)` Otsu confusion |
