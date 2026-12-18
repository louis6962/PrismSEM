"""Physics, algebraic accuracy, zero-cliff-bridge, and CPU/MPS/CUDA parity tests for sem_optics.py."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

# Pin thread pools before numpy/torch imports
for _k, _v in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
):
    os.environ.setdefault(_k, _v)

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import sem_optics as opt  # noqa: E402


def _forward_absd(
    normals: np.ndarray,
    albedo: np.ndarray,
    angle_deg: float = 0.0,
    vis: np.ndarray | None = None,
    gains: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    offsets: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    elev_deg: float = opt.BSD_ELEV_DEG,
) -> np.ndarray:
    """Exact EDMORE scene3d.py:1558 4Q-aBSD forward model with hidden gains & offsets."""
    dirs = opt._bsd_image_dirs(angle_deg)
    ce, se = math.cos(math.radians(elev_deg)), math.sin(math.radians(elev_deg))
    out = np.zeros((4, normals.shape[0], normals.shape[1]), dtype=np.float64)
    for k in range(4):
        s_dir = np.array([dirs[k, 0] * ce, dirs[k, 1] * ce, se], dtype=np.float64)
        lam = normals[..., 0] * s_dir[0] + normals[..., 1] * s_dir[1] + normals[..., 2] * s_dir[2]
        sig = np.clip(albedo * (0.25 + 0.75 * np.clip(lam, 0.0, 1.0) / se), 0.0, None)
        if vis is not None:
            sig = sig * vis[k].astype(np.float64)
        out[k] = gains[k] * sig + offsets[k]
    return out


def test_linearize_smartsem_exact_and_unclipped_bright():
    """Exact inverse of EDMORE _to8 at B=50/62, C=50; verifies silk shadow avoids 0-clip at B=62."""
    raw_true = np.linspace(-0.02, 0.58, 256, dtype=np.float32).reshape(16, 16)
    for B in (50.0, 62.0):
        out = 0.5 + (raw_true - 0.4) * 1.2 + (B - 50.0) * 0.02
        u8 = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        rec = opt.linearize_smartsem_u8(u8, brightness_pct=B, contrast_pct=50.0)
        unclipped = (u8 > 0) & (u8 < 255)
        assert np.max(np.abs(rec[unclipped] - raw_true[unclipped])) < 0.002
        if B == 62.0:
            # Entire [-0.02, +0.58] range stays strictly unclipped in uint8!
            assert int(u8.min()) > 30
            assert int(u8.max()) < 255


def test_calibrate_absd_self_recovers_gains_and_offsets_sub_1e3():
    """Verify opposite-pair IRLS + cast-shadow floor recovers BOTH g_k and b_k to < 1e-3."""
    rng = np.random.default_rng(7)
    H, W = 128, 128
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # Multi-material bumpy 3D field with slopes up to ~40 deg (all 4 lam_i > 0) + explicit cast shadows
    z = 0.35 * np.sin(2.0 * np.pi * xx / 48.0) * np.cos(2.0 * np.pi * yy / 40.0)
    gy, gx = np.gradient(z, 0.1)
    # image coords: x right, y up = -row
    nx, ny, nz = -gx, gy, np.ones_like(gx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    normals = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)

    albedo = np.where((xx - 64) ** 2 + (yy - 64) ** 2 < 35 ** 2, 0.42, 0.14)
    vis = np.ones((4, H, W), dtype=bool)
    # Cast shadows for each of the 4 segments in distinct patches (~3% pixels each)
    vis[0, 5:25, 5:25] = False
    vis[1, 5:25, 100:120] = False
    vis[2, 100:120, 5:25] = False
    vis[3, 100:120, 100:120] = False

    g_true = np.array([1.22, 0.84, 1.08, 0.86], dtype=np.float64)
    g_true /= g_true.mean()
    b_true = np.array([0.018, -0.014, 0.011, -0.019], dtype=np.float64)

    raw = _forward_absd(normals, albedo, angle_deg=-170.716, vis=vis, gains=tuple(g_true), offsets=tuple(b_true))
    raw += rng.normal(0.0, 2e-4, raw.shape)

    cal = opt.calibrate_absd_self(raw)
    g_err = float(np.max(np.abs(cal.gains - g_true)))
    b_err = float(np.max(np.abs(cal.offsets - b_true)))
    assert g_err < 1e-3, f"Gain calibration error too large: {g_err} ({cal.gains} vs {g_true})"
    assert b_err < 1e-3, f"Offset calibration error too large: {b_err} ({cal.offsets} vs {b_true})"
    assert cal.residual < 2e-3


def test_invert_absd_normals_exact_4seg_and_3seg_shadow():
    """Verify exact 0.0000 deg normal recovery on 4-seg tilts AND algebraic 3-seg cast-shadow flanks."""
    H, W = 64, 64
    rng = np.random.default_rng(13)
    # Random tilts from 0 to 58 deg (ensures lam_i > 0 on all 4 unshadowed segments at elev=62 deg)
    tilt = rng.uniform(0.0, math.radians(58.0), (H, W))
    az = rng.uniform(0.0, 2.0 * math.pi, (H, W))
    normals_true = np.stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)], axis=-1)
    albedo = rng.uniform(0.08, 0.55, (H, W))

    # Test both canonical (0 deg) and rotated (-170.716 deg) frames
    for angle in (0.0, -170.716):
        # 1) Pure 4-segment unshadowed
        S4 = _forward_absd(normals_true, albedo, angle_deg=angle)
        res4 = opt.invert_absd_normals(S4, angle_deg=angle, use_3seg_shadow=True)
        ang_err4 = np.degrees(2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(res4["normals"].astype(np.float64) - normals_true, axis=-1), 0.0, 1.0)))
        assert float(np.max(ang_err4)) < 1e-3, f"4-seg normal error: max={ang_err4.max():.6f} deg"

        # 2) Cast-shadow 1 segment out of 4 across 4 quadrants
        vis = np.ones((4, H, W), dtype=bool)
        vis[0, :32, :32] = False
        vis[1, :32, 32:] = False
        vis[2, 32:, :32] = False
        vis[3, 32:, 32:] = False
        S3 = _forward_absd(normals_true, albedo, angle_deg=angle, vis=vis)
        res3 = opt.invert_absd_normals(S3, angle_deg=angle, use_3seg_shadow=True, horizon_vis=vis)
        ang_err3 = np.degrees(2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(res3["normals"].astype(np.float64) - normals_true, axis=-1), 0.0, 1.0)))
        assert float(np.median(ang_err3)) < 1e-4, f"3-seg shadow median error: {np.median(ang_err3):.6f} deg"
        assert float(np.max(ang_err3)) < 1e-3, f"3-seg shadow max error: {ang_err3.max():.6f} deg"
        assert np.all(res3["recovered_3seg"])


def test_zero_cliff_bridge_40um_silk_step_and_device_parity():
    """Verify ZERO cliff-bridge across a 40 um silk step AND CPU vs MPS/CUDA parity."""
    H, W = 128, 128
    px_um = 0.1  # 100 nm/px (like S2-c silk paper)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Synthetic 40 um silk fiber terrace on left (cols < 64) dropping sharply to 0 um carbon floor on right
    left = xx < 64
    # Smooth curved fiber top on left (+40 um) and gentle slope on right (0 um)
    h_true = np.where(left, 40.0 + 1.5 * np.sin(yy * px_um * 0.4) + 0.5 * (xx * px_um), 0.2 * (xx - 64) * px_um).astype(np.float32)

    # Exact interior gradients (p = dh/dx, q = dh/drow)
    p = np.where(left, 0.5, 0.2).astype(np.float32)
    q = np.where(left, 1.5 * 0.4 * np.cos(yy * px_um * 0.4), 0.0).astype(np.float32)
    # Build normals from (p, q) and pass noisy focus anchor
    nx, ny, nz = -p, q, np.ones_like(p)
    nm = np.sqrt(nx * nx + ny * ny + nz * nz)
    normals = np.stack([nx / nm, ny / nm, nz / nm], axis=-1)

    rng = np.random.default_rng(42)
    h_anchor = (h_true + rng.normal(0.0, 0.15, (H, W))).astype(np.float32)
    w_anchor = np.full((H, W), 0.02, dtype=np.float32)  # weak anchor (strong lam_grad = 40 -> would smear if +0.05 bridge existed!)

    wx, wy = opt.compute_physical_edge_weights(normals, h_anchor=h_anchor, tau_h=2.0)
    # Verify exact 0.0000 cut across the 40 um cliff at column 63 -> 64!
    assert float(np.max(wx[:, 63])) == 0.0, f"Cliff edge weight leaked: {wx[:, 63].max()}"
    assert float(np.min(wx[:, :60])) > 0.8

    # Edge-stopped diffusion must NOT bleed across the 40 um cliff
    diff_cpu = opt.edge_stopped_diffusion_gpu(h_anchor, wx, wy, n_iters=30, dt=0.2, device=torch.device("cpu"))
    step_after_diff = float(np.mean(diff_cpu[:, 63] - diff_cpu[:, 64]))
    assert abs(step_after_diff - float(np.mean(h_true[:, 63] - h_true[:, 64]))) < 0.35

    # Full 3-level multigrid anchored integration with lam_grad=40.0
    h_cpu = opt.integrate_anchored_surface(
        p, q, h_anchor, w_anchor, wx, wy, pixel_um=px_um, lam_grad=40.0,
        n_levels=3, iters_per_level=(160, 120, 100), device=torch.device("cpu"),
    )
    err_cpu = h_cpu - h_true
    err_cpu -= float(np.mean(err_cpu))
    rms_nm = float(np.sqrt(np.mean(err_cpu ** 2)) * 1e3)
    assert rms_nm < 40.0, f"40 um silk cliff RMS too large (cliff bridging?): {rms_nm:.1f} nm"

    # Cross-device parity (MPS on macOS or CUDA on Linux vs CPU)
    accel = opt.get_torch_device()
    if accel.type != "cpu":
        diff_acc = opt.edge_stopped_diffusion_gpu(h_anchor, wx, wy, n_iters=30, dt=0.2, device=accel)
        h_acc = opt.integrate_anchored_surface(
            p, q, h_anchor, w_anchor, wx, wy, pixel_um=px_um, lam_grad=40.0,
            n_levels=3, iters_per_level=(160, 120, 100), device=accel,
        )
        assert float(np.max(np.abs(diff_acc - diff_cpu))) < 5e-3
        # Note MPS uses float32 vs CPU float64, so allow small ~5 nm parity margin on a 40,000 nm cliff
        assert float(np.sqrt(np.mean((h_acc - h_cpu) ** 2)) * 1e3) < 15.0


def test_horizon_visibility_gpu_and_device_parity():
    """Verify 62 deg cast-shadow raymarch matches analytical step shadow length & GPU/CPU parity."""
    H, W = 96, 96
    px_um = 0.2
    h = np.zeros((H, W), dtype=np.float32)
    # 10 um tall plateau on upper-right (segment A points at +45 deg: +x, +y_up = -row)
    h[:48, 48:] = 10.0
    vis_cpu = opt.compute_horizon_visibility_gpu(h, px_um, angle_deg=0.0, elev_deg=62.0, n_steps=20, max_px=60, device=torch.device("cpu"))
    # Shadow length = 10 / tan(62 deg) = 5.317 um => ~26.5 px diagonally (18.8 px in x and y)
    # Just below-left of plateau corner (row=52, col=44) must be shadowed for segment A (+45 deg)
    assert not bool(vis_cpu[0, 52, 44])
    # Segment C (-135 deg, looking away from plateau) must be unshadowed there
    assert bool(vis_cpu[2, 52, 44])
    # Far outside shadow (row=85, col=10) must be unshadowed for all 4 segments
    assert bool(np.all(vis_cpu[:, 85, 10]))

    accel = opt.get_torch_device()
    if accel.type != "cpu":
        vis_acc = opt.compute_horizon_visibility_gpu(h, px_um, angle_deg=0.0, elev_deg=62.0, n_steps=20, max_px=60, device=accel)
        assert np.array_equal(vis_cpu, vis_acc)


def test_grad_phase_corr_and_noise_mad():
    """Verify |grad S| phase correlation recovers sub-pixel shift under shading sign inversion + MAD noise."""
    rng = np.random.default_rng(19)
    H, W = 128, 128
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Multi-frequency circles
    base = np.zeros((H, W), dtype=np.float32)
    for cx, cy, r in [(36, 40, 14), (82, 55, 18), (58, 92, 12), (96, 96, 10)]:
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        base += np.exp(-d2 / (2.0 * (r * 0.45) ** 2))
    # Opposite-quadrant shading flips sign of gradient contrast!
    ref = 0.4 + 0.35 * np.gradient(base, axis=1)
    shifted_raw = 0.4 - 0.35 * np.gradient(base, axis=1)
    M = np.float32([[1.0, 0.0, 2.35], [0.0, 1.0, -1.70]])
    import cv2

    moved = cv2.warpAffine(shifted_raw, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    _warped, dx, dy = opt.register_grad_phase_corr(moved, ref, max_shift_px=12.0, reg_width=128)
    # Warp to align `moved` back to `ref` should be ~(-2.35, +1.70)
    assert abs(dx - (-2.35)) < 0.25, f"dx={dx}"
    assert abs(dy - 1.70) < 0.25, f"dy={dy}"

    # Noise MAD estimator accuracy
    noisy = rng.normal(0.0, 0.035, (256, 256))
    sig_est = opt.estimate_noise_sigma_mad(noisy)
    assert abs(sig_est - 0.035) / 0.035 < 0.05


def test_power_focus_aberrations_cancels_anisotropic_texture():
    """Verify 2-frame Power-Focus recovers exact (dz_0, Ax, Ay) even on strongly anisotropic fiber texture."""
    rng = np.random.default_rng(23)
    H, W = 256, 256
    px = 20e-9
    alpha = 0.015
    dz_step = 4.0e-6
    dz0_true, ax_true, ay_true = 1.8e-6, -0.9e-6, 1.2e-6

    # Strongly anisotropic synthetic silk-fiber-like texture (10x stronger along x than y!)
    noise = rng.normal(0.0, 1.0, (H, W))
    F_tex = np.fft.rfft2(noise)
    fy = np.fft.fftfreq(H, d=px)[:, None]
    fx = np.fft.rfftfreq(W, d=px)[None, :]
    k2 = fx * fx + fy * fy
    phi = np.arctan2(fy * np.ones_like(fx), fx * np.ones_like(fy))
    aniso_spec = F_tex * (1.0 + 4.0 * np.cos(phi) ** 2) / (1.0 + (k2 / (0.12 / px) ** 2))

    A_true = math.hypot(ax_true, ay_true)
    ang_true = 0.5 * math.atan2(ay_true, ax_true)
    sig_p = 4e-9

    def _blur_with_dz(dfoc: float) -> np.ndarray:
        su2 = sig_p ** 2 + (0.5 * alpha * (dfoc + A_true)) ** 2
        sv2 = sig_p ** 2 + (0.5 * alpha * (dfoc - A_true)) ** 2
        ku = fx * math.cos(ang_true) + fy * math.sin(ang_true)
        kv = -fx * math.sin(ang_true) + fy * math.cos(ang_true)
        otf = np.exp(-2.0 * (math.pi ** 2) * (su2 * ku * ku + sv2 * kv * kv))
        return np.fft.irfft2(aniso_spec * otf, s=(H, W)) + rng.normal(0.0, 1e-4, (H, W))

    im_p = _blur_with_dz(dz0_true + dz_step)
    im_m = _blur_with_dz(dz0_true - dz_step)
    dz0_est, ax_est, ay_est = opt.estimate_power_focus_aberrations(im_p, im_m, px, alpha, dz_step)

    assert abs(dz0_est - dz0_true) < 0.15e-6, f"dz0: {dz0_est*1e6:.3f} vs {dz0_true*1e6:.3f} um"
    assert abs(ax_est - ax_true) < 0.15e-6, f"ax: {ax_est*1e6:.3f} vs {ax_true*1e6:.3f} um"
    assert abs(ay_est - ay_true) < 0.15e-6, f"ay: {ay_est*1e6:.3f} vs {ay_true*1e6:.3f} um"


if __name__ == "__main__":
    import time

    tests = [
        test_linearize_smartsem_exact_and_unclipped_bright,
        test_calibrate_absd_self_recovers_gains_and_offsets_sub_1e3,
        test_invert_absd_normals_exact_4seg_and_3seg_shadow,
        test_zero_cliff_bridge_40um_silk_step_and_device_parity,
        test_horizon_visibility_gpu_and_device_parity,
        test_grad_phase_corr_and_noise_mad,
        test_power_focus_aberrations_cancels_anisotropic_texture,
    ]
    t_all = time.time()
    for fn in tests:
        t0 = time.time()
        fn()
        print(f"PASS {fn.__name__} ({time.time() - t0:.3f}s)")
    print(f"ALL {len(tests)}/{len(tests)} PASSED in {time.time() - t_all:.3f}s (device={opt.get_torch_device()})")
