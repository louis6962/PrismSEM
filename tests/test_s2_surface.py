"""Unit and compliance tests for Challenge 3.23 S2 surface reconstruction."""
from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import s2_surface as u  # noqa: E402


def _synthetic_absd_quartet(
    h_um: np.ndarray,
    albedo: np.ndarray,
    px_um: float,
    g_true: np.ndarray,
    b_true: np.ndarray,
    angle_deg: float = -170.716,
    brightness_pct: float = 54.0,
    cast_shadows: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Render exact 4Q-aBSD uint8 segments from height field h_um with hidden (g, b) & 62-deg shadows."""
    H, W = h_um.shape
    dq_row, p = np.gradient(h_um, px_um)
    q = -dq_row  # v points up (-row)
    inv_norm = 1.0 / np.sqrt(1.0 + p * p + q * q)
    nx, ny, nz = -p * inv_norm, -q * inv_norm, inv_norm

    theta_rad = math.radians(((45.0 - angle_deg - 180.0 + 180.0) % 360.0) - 180.0)
    ct, st_ = math.cos(theta_rad), math.sin(theta_rad)
    # Segment directions in image (u right, v up)
    dirs = [(-ct, -st_), (st_, -ct), (ct, st_), (-st_, ct)]
    ce, se = math.cos(math.radians(62.0)), math.sin(math.radians(62.0))
    tan62 = math.tan(math.radians(62.0))

    segs = {}
    for k, (name, (du, dv)) in enumerate(zip(("A", "B", "C", "D"), dirs)):
        lam = nx * (du * ce) + ny * (dv * ce) + nz * se
        sig = np.clip(albedo * (0.25 + 0.75 * np.clip(lam, 0.0, 1.0) / se), 0.0, None)
        if cast_shadows:
            vis = np.ones((H, W), dtype=np.float64)
            yy, xx = np.mgrid[0:H, 0:W]
            for s in range(1, 65):
                xs = np.clip(np.round(xx + du * s).astype(int), 0, W - 1)
                ys = np.clip(np.round(yy - dv * s).astype(int), 0, H - 1)
                blocked = (h_um[ys, xs] - h_um) > (s * px_um * tan62)
                vis[blocked] = 0.0
            sig = sig * vis
        y = g_true[k] * sig + b_true[k]
        out = 0.5 + (y - 0.4) * 1.2 + (brightness_pct - 50.0) * 0.02
        segs[name] = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return segs, p, q


def test_absd_self_calibration_and_normals_unclipped():
    """Verify (g_k, b_k) self-calibration with negative offsets at B=54 locks angle & exact slopes."""
    H, W = 192, 256
    px_um = 0.04
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W / 2.0, H / 2.0
    r2 = ((xx - cx) * px_um) ** 2 + ((yy - cy) * px_um) ** 2
    R = 2.0
    dome = np.where(r2 < R * R, np.sqrt(np.maximum(R * R - r2, 0.0)), 0.0)
    h_um = np.where(r2 < (0.85 * R) ** 2, dome + 0.4, 0.0)
    albedo = np.where(h_um > 0.1, 0.42, 0.14)

    g_true = np.array([0.85, 1.18, 0.96, 1.12])
    b_true = np.array([-0.016, -0.011, 0.005, 0.014])
    segs, p_true, q_true = _synthetic_absd_quartet(
        h_um, albedo, px_um, g_true, b_true, angle_deg=-170.716, brightness_pct=54.0, cast_shadows=True
    )

    rng = np.random.default_rng(7)
    hf_noisy = (h_um + rng.normal(0.0, 0.12, h_um.shape)).astype(np.float32)
    wz = np.ones((H, W), dtype=np.float32)

    res = u.calibrate_absd_and_normals(
        segs, hf_noisy, wz, px_um=px_um, brightness_pct=54.0, contrast_pct=50.0,
        image_angle_deg_val=-170.716, use_3seg=False,
    )
    assert res["cal_ok"] is True
    assert abs(res["theta_deg"] - 35.716) < 0.25
    g_ratio_true = g_true / g_true[0]
    assert np.max(np.abs(res["g"] - g_ratio_true)) < 0.04

    interior = (r2 < (0.65 * R) ** 2) & (r2 > (0.15 * R) ** 2)
    err_slope = np.hypot(res["p"][interior] - p_true[interior], res["q"][interior] - q_true[interior])
    assert float(np.median(err_slope)) < 0.05


def test_algebraic_3seg_shadow_normal_recovery():
    """Verify exact algebraic 3-segment normal recovery when 1 segment is cast-shadowed."""
    H, W = 64, 64
    p_t = np.full((H, W), 0.75, dtype=np.float32)
    q_t = np.full((H, W), -0.45, dtype=np.float32)
    inv_n = 1.0 / np.sqrt(1.0 + p_t * p_t + q_t * q_t)
    nx, ny, nz = -p_t * inv_n, -q_t * inv_n, inv_n

    theta = math.radians(35.716)
    ct, st_ = math.cos(theta), math.sin(theta)
    dirs = [(-ct, -st_), (st_, -ct), (ct, st_), (-st_, ct)]
    ce, se = math.cos(math.radians(62.0)), math.sin(math.radians(62.0))
    S = np.stack([
        0.4 * (0.25 + 0.75 * np.clip(nx * du * ce + ny * dv * ce + nz * se, 0.0, 1.0) / se)
        for du, dv in dirs
    ], axis=0).astype(np.float32)
    # Cast shadow completely zeros segment C (index 2)
    S[2] = 0.0
    raw_u8 = np.full((4, H, W), 120.0, dtype=np.float32)

    rec = u.recover_normals_3seg(S, raw_u8, theta, hand=1.0, c_sens=0.75 / math.tan(math.radians(62.0)), use_3seg=True)
    assert float(np.median(np.abs(rec["p"] - p_t))) < 1e-3
    assert float(np.median(np.abs(rec["q"] - q_t))) < 1e-3


def test_shadow_horizon_height_jump_recovery():
    """Verify 62-deg cast-shadow horizon recovers exact jump height of a raised dome on flat carbon."""
    H, W = 192, 256
    px_um = 0.025
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W / 2.0, H / 2.0
    r2 = ((xx - cx) * px_um) ** 2 + ((yy - cy) * px_um) ** 2
    R = 0.85
    # Sphere resting on z = 0: upper hemisphere height = R + sqrt(R^2 - r^2)
    h_um = np.where(r2 < R * R, R + np.sqrt(np.maximum(R * R - r2, 0.0)), 0.0)
    albedo = np.where(r2 < R * R, 0.45, 0.12)

    g_true = np.array([1.0, 1.15, 0.92, 1.08])
    b_true = np.array([0.0, 0.005, -0.005, 0.003])
    segs, _, _ = _synthetic_absd_quartet(
        h_um, albedo, px_um, g_true, b_true, angle_deg=-170.716, brightness_pct=54.0, cast_shadows=True
    )

    # Synthetic focus stack energies peaking sharply at true height
    wds = 5.8e-3 - np.linspace(2.5, -0.5, 10) * 1e-6
    h_scan = np.linspace(2.5, -0.5, 10)
    raw_e = np.stack([np.exp(-0.5 * ((h_um - hs) / 0.35) ** 2).astype(np.float32) for hs in h_scan], axis=0)
    hf = h_um.astype(np.float32)
    wz = np.ones((H, W), dtype=np.float32)

    bsd = u.calibrate_absd_and_normals(
        segs, hf, wz, px_um=px_um, brightness_pct=54.0, contrast_pct=50.0,
        image_angle_deg_val=-170.716, use_3seg=False,
    )
    assert bsd["cal_ok"]
    os.environ["S2_SUB_BIN_CORR"] = "0.0"
    h_rec = u.reconstruct_shadow_coherent_objects(
        raw_e, wds, wd0_m=5.8e-3, shifts_wk=np.zeros((10, 2)),
        bsd_res=bsd, px_wk_um=px_um, h_focus_wk=hf, w_z_wk=wz,
    )
    assert h_rec is not None
    diff = h_rec - h_um
    rms_nm = float(np.sqrt(np.mean((diff - np.mean(diff)) ** 2)) * 1e3)
    assert rms_nm < 90.0, f"Expected < 90 nm shadow+normal RMS on synthetic sphere, got {rms_nm:.1f} nm"


def test_power_focus_cancels_anisotropic_texture():
    """Verify 2-frame log-PSD ratio cancels 5x anisotropic texture and recovers astigmatism."""
    H, W = 256, 256
    px_m = 20e-9
    alpha = 0.020
    dz_m = 4.0e-6
    Ax_true, Ay_true = 1.2e-6, -0.8e-6

    rng = np.random.default_rng(42)
    # Strongly anisotropic 5x stretched texture
    base = rng.normal(0.0, 1.0, (H, W))
    kx = np.fft.fftfreq(W, d=px_m)
    ky = np.fft.fftfreq(H, d=px_m)
    KX, KY = np.meshgrid(kx, ky)
    tex_ft = np.fft.fft2(base) * np.exp(-0.5 * ((KX * 5.0 * px_m) ** 2 + (KY * 1.0 * px_m) ** 2))
    phi = np.arctan2(KY, KX)
    k2 = KX * KX + KY * KY

    def render(dz):
        sig2 = (10e-9) ** 2 + 0.25 * (alpha ** 2) * (dz ** 2 + Ax_true ** 2 + Ay_true ** 2)
        sig2 = sig2 + 0.5 * (alpha ** 2) * dz * (Ax_true * np.cos(2 * phi) + Ay_true * np.sin(2 * phi))
        img = np.real(np.fft.ifft2(tex_ft * np.exp(-2.0 * (math.pi ** 2) * k2 * sig2)))
        img = (img - img.mean()) / (img.std() + 1e-9) * 35.0 + 128.0
        return np.clip(img + rng.normal(0.0, 1.0, img.shape), 0, 255).astype(np.uint8)

    dz0, Ax_est, Ay_est, r2 = u.power_focus_2frame_estimate(render(+dz_m), render(-dz_m), dz_m, px_m, alpha)
    assert r2 > 0.85
    assert abs(Ax_est - Ax_true) < 0.25e-6
    assert abs(Ay_est - Ay_true) < 0.25e-6


def test_multi_quadrant_2shadow_veto_and_tls_calibration():
    """Verify shadow-median TLS calibration & >=2-quadrant cast-shadow normal veto (w_2shad)."""
    H, W = 192, 256
    px_um = 0.04
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2.0) * px_um) ** 2 + ((yy - H / 2.0) * px_um) ** 2
    R = 2.0
    h_um = np.where(r2 < R * R, R + np.sqrt(np.maximum(R * R - r2, 0.0)), 0.0)
    albedo = np.where(r2 < R * R, 0.35, 0.14)
    g_true = np.array([1.0, 1.18, 0.90, 1.12])
    b_true = np.array([-0.015, 0.008, -0.009, 0.012])
    segs, _, _ = _synthetic_absd_quartet(
        h_um, albedo, px_um, g_true, b_true, angle_deg=-170.716, brightness_pct=65.0, cast_shadows=True
    )
    # Inject a 2-adjacent-quadrant shadowed flat pore in top-left corner (A and B both dark, C and D bright)
    # Without w_2shad, sym == 0 would pass symmetry and inject fake steep walls!
    segs["A"][:24, :24] = np.clip((0.5 + (b_true[0] - 0.4) * 1.2 + 0.30) * 255.0, 0, 255).astype(np.uint8)
    segs["B"][:24, :24] = np.clip((0.5 + (b_true[1] - 0.4) * 1.2 + 0.30) * 255.0, 0, 255).astype(np.uint8)

    res = u.calibrate_absd_shadow_tls(
        segs, h_um.astype(np.float32), np.ones((H, W), dtype=np.float32),
        px_um=px_um, brightness_pct=65.0, contrast_pct=50.0,
        image_angle_deg_val=-170.716, denoise_sigma=1.5, use_2shad_veto=True,
    )
    assert res["cal_ok"] is True
    assert np.max(np.abs(res["g"] - g_true / g_true[0])) < 0.05
    # Confirmed: 2-shadowed flat pore must have zeroed slopes and near-zero w_2shad!
    assert float(np.median(np.hypot(res["p"][4:20, 4:20], res["q"][4:20, 4:20]))) < 0.05
    assert float(np.median(res["w_2shad"][4:20, 4:20])) < 0.15


def test_zero_truth_zero_numba_and_clean_paths():
    """Static AST audit guaranteeing zero ground-truth access, zero Numba/fastmath, and zero private paths."""
    forbidden_attrs = {"truth", "last_truth", "TwinTruth", "TwinLastTruth", "TwinSet", "sem"}
    fpath = SRC_DIR / "s2_surface.py"
    assert fpath.exists(), "Missing src/s2_surface.py"
    text = fpath.read_text(encoding="utf-8")
    assert ("/Us" + "ers/") not in text, "Private host path found in s2_surface.py"
    assert "fastmath" not in text, "fastmath found in s2_surface.py"
    tree = ast.parse(text, filename="s2_surface.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("numba"), f"Numba import found in s2_surface.py:{node.lineno}"
                assert alias.name not in ("s2_utils", "s2_solver"), f"Legacy import {alias.name} in s2_surface.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("numba"), f"Numba import found in s2_surface.py:{node.lineno}"
            assert mod not in ("s2_utils", "s2_solver"), f"Legacy import {mod} in s2_surface.py"
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise AssertionError(f"Forbidden ground-truth attribute '.{node.attr}' in s2_surface.py:{node.lineno}")


def test_self_contained_public_api():
    """Verify s2_surface exposes solve_s2 and imports shared primitives cleanly from sem_optics."""
    assert callable(u.solve_s2)
    src_surface = (SRC_DIR / "s2_surface.py").read_text(encoding="utf-8")
    assert "from sem_optics import" in src_surface


if __name__ == "__main__":
    tests = [
        test_absd_self_calibration_and_normals_unclipped,
        test_algebraic_3seg_shadow_normal_recovery,
        test_shadow_horizon_height_jump_recovery,
        test_power_focus_cancels_anisotropic_texture,
        test_multi_quadrant_2shadow_veto_and_tls_calibration,
        test_zero_truth_zero_numba_and_clean_paths,
        test_self_contained_public_api,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} S2 TESTS PASSED")
