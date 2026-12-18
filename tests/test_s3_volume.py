"""Unit, parity, and zero-truth hygiene tests for unified InverseSEM Track S3 (src/s3_volume.py)."""
from __future__ import annotations

import math
import re
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import s3_volume as vol


def test_orthographic_roundtrip():
    rng = np.random.default_rng(42)
    pts = rng.uniform([-5.0, -5.0, -2.0], [5.0, 5.0, 8.0], size=(500, 3))
    for tilt_deg in (0.0, 12.0, 20.0, 42.0, 64.0):
        for rot_deg in (0.0, 90.0, 180.0, 270.0):
            A, B, _ = vol.region_to_chamber_rel(pts, tilt_deg, rot_deg)
            rec = vol.chamber_rel_to_region(A, B, pts[:, 2], tilt_deg, rot_deg)
            assert float(np.max(np.abs(rec - pts))) < 1e-11


def test_3seg_cast_shadow_recovery():
    rng = np.random.default_rng(123)
    ce, se = math.cos(math.radians(62.0)), math.sin(math.radians(62.0))
    s_dirs = np.array(
        [[math.cos(math.radians(az)) * ce, math.sin(math.radians(az)) * ce, se] for az in (45.0, 135.0, 225.0, 315.0)]
    )
    th = rng.uniform(0.15, 0.95, size=500)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=500)
    n_true = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
    segs = np.zeros((4, 500), dtype=np.float64)
    for k in range(4):
        lam = np.maximum(0.0, n_true @ s_dirs[k])
        segs[k] = 0.25 + 0.75 * lam / se
    dim = np.argmin(segs, axis=0)
    segs_sh = segs.copy()
    segs_sh[dim, np.arange(500)] *= 0.25
    n_rec, _, _ = vol.invert_absd_normals(
        segs_sh[0], segs_sh[1], segs_sh[2], segs_sh[3],
        rot_bsd_deg=0.0, k_eff=vol.K_BSD_NOMINAL, use_3seg_shadow=True,
    )
    ang = np.degrees(np.arccos(np.clip(np.sum(n_rec * n_true, axis=-1), -1.0, 1.0)))
    assert float(np.median(ang)) < 0.01


def test_sign_flooded_tsdf_and_consistency():
    roi_um = 2.0
    px_um = 0.05
    H = W = 64
    A0 = -0.5 * (W - 1) * px_um
    B0 = +0.5 * (H - 1) * px_um
    n_up = np.zeros((H, W, 3), dtype=np.float32)
    n_up[..., 2] = 1.0

    views, z_maps, confs = [], [], []
    for tilt_deg, rot_deg in ((0.0, 0.0), (20.0, 0.0), (42.0, 0.0), (42.0, 180.0)):
        v = vol.RectifiedView(
            tilt_deg=tilt_deg, rot_deg=rot_deg,
            albedo=np.ones((H, W), dtype=np.float32),
            n_view=n_up.copy(), n_world=n_up.copy(),
            shadow_err=np.zeros((H, W), dtype=np.float32),
            valid=np.ones((H, W), dtype=bool),
            px_um=px_um, A0=A0, B0=B0, stage_mm=(0.0, 0.0),
        )
        views.append(v)
        z_maps.append(np.zeros((H, W), dtype=np.float32))
        confs.append(np.ones((H, W), dtype=np.float32))

    fz, fc = vol.filter_views_geometric_consistency(views, z_maps, confs, tol_um=0.08, min_support=1, prefer_cuda=False)
    assert all(np.isfinite(z).mean() > 0.7 for z in fz)

    verts, faces, normals = vol.fuse_tsdf_to_mesh(
        views, fz, fc, roi_um=roi_um, voxel_um=0.05, z_bounds=(-0.3, 0.4),
        use_3d_sdf_opt=False, filter_backshell=True, filter_cc=True, min_cc_verts=20, prefer_cuda=False,
    )
    assert len(verts) > 50 and len(faces) > 50
    assert float(np.max(np.abs(verts[:, 2]))) < 1e-4
    # Verify single consistent sheet (zero inverted backshell, which would cancel mean normal to ~0!)
    tri_n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=-1, keepdims=True), 1e-12)
    assert abs(float(np.mean(tri_n[:, 2]))) > 0.95
    assert float(np.mean(np.abs(normals[:, 2]))) > 0.99

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.ply"
        vol.save_ply_binary(str(p), verts, faces=faces, normals=normals)
        assert p.exists() and p.stat().st_size > 200


def test_parity_with_sem_optics_and_reference():
    """Verify exact numerical parity with shared sem_optics (and legacy reference when present)."""
    import sem_optics as opt

    # 1. Exact uint8 linearization parity with sem_optics.linearize_smartsem_u8
    u8 = np.arange(256, dtype=np.uint8)
    expected = np.clip(opt.linearize_smartsem_u8(u8, 50.0, 50.0), 0.005, 2.5).astype(np.float32)
    assert float(np.max(np.abs(vol.decode_smartsem_linear(u8) - expected))) < 1e-6

    # 2. Exact surface-pure kV selection parity with sem_optics.select_surface_kv
    for task, expected_kv in (("S3-a", 1.0), ("S3-b", 2.5), ("S3-c", 2.5), ("S3-d", 1.0)):
        cfg = vol.default_config_for_task(task)
        assert cfg.kv == expected_kv

    # 3. Optional legacy regression parity when legacy modules are still present
    try:
        import s3_geometry as g_ref
    except ImportError:
        g_ref = None
    if g_ref is not None:
        assert float(np.max(np.abs(vol.decode_smartsem_linear(u8) - g_ref.decode_smartsem_linear(u8)))) < 1e-6
        H, W = 32, 32
        px = 0.05
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        z0 = 0.2 * np.exp(-(((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / 36.0)).astype(np.float32)
        rng = np.random.default_rng(9)
        z_noisy = z0 + rng.normal(0.0, 0.015, size=(H, W)).astype(np.float32)
        gx = np.gradient(z0, px, axis=1)
        gy = -np.gradient(z0, px, axis=0)
        nv = np.stack([-gx, -gy, np.ones_like(z0)], axis=-1)
        nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
        v_new = vol.RectifiedView(
            tilt_deg=20.0, rot_deg=0.0, albedo=np.ones((H, W), dtype=np.float32),
            n_view=nv.astype(np.float32), n_world=nv.astype(np.float32),
            shadow_err=np.zeros((H, W), dtype=np.float32), valid=np.ones((H, W), dtype=bool),
            px_um=px, A0=-0.8, B0=0.8, stage_mm=(0.0, 0.0),
        )
        v_old = g_ref.RectifiedView(
            tilt_deg=20.0, rot_deg=0.0, albedo=np.ones((H, W), dtype=np.float32),
            n_view=nv.astype(np.float32), n_world=nv.astype(np.float32),
            shadow_err=np.zeros((H, W), dtype=np.float32), valid=np.ones((H, W), dtype=bool),
            px_um=px, A0=-0.8, B0=0.8, stage_mm=(0.0, 0.0),
        )
        conf = np.ones((H, W), dtype=np.float32)
        zn_new = vol.nehab_refine_view_height(v_new, z_noisy, conf, lam_grad=12.0, jump_um=0.15, n_iter=60, prefer_cuda=False)
        zn_old = g_ref.nehab_refine_view_height(v_old, z_noisy, conf, lam_grad=12.0, jump_um=0.15, n_iter=60, prefer_cuda=False)
        assert float(np.nanmax(np.abs(zn_new - zn_old))) < 1e-5


def test_zero_numba_zero_fastmath_zero_truth_hygiene():
    src = (SRC_DIR / "s3_volume.py").read_text(encoding="utf-8")
    assert "numba" not in src.lower(), "s3_volume.py must have zero Numba dependencies"
    assert "fastmath" not in src.lower(), "s3_volume.py must have zero fastmath"
    assert "/Users/" not in src, "Hardcoded /Users/ path found in s3_volume.py"
    assert "sem_optics" in src, "s3_volume.py must import shared primitives from sem_optics"
    code = re.sub(r'"""[\s\S]*?"""', "", src)
    code = re.sub(r"#.*", "", code)
    for pat in (r"TwinTruth\s*\(", r"TwinLastTruth\s*\(", r"TwinSet\s*\(", r"TwinRandomize\s*\(", r"session\.sem", r"\.truth\b", r"last_truth"):
        assert not re.search(pat, code), f"Forbidden truth pattern {pat} in s3_volume.py"


def test_estimate_bulk_z0_large_macro_elevation():
    """Verify estimate_bulk_z0 recovers large fracture macro-elevations z0 in [-15, +15] um (<0.25 um)."""
    roi_um = 10.0
    px_um = 0.032
    H, W = 384, 512
    A0 = -0.5 * (W - 1) * px_um
    B0 = +0.5 * (H - 1) * px_um
    A_vals = A0 + np.arange(W, dtype=np.float64) * px_um
    B_vals = B0 - np.arange(H, dtype=np.float64) * px_um
    AA, BB = np.meshgrid(A_vals, B_vals)

    # Synthetic multi-frequency fracture texture (albedo + normals) as a function of (x, y)
    def _synth_tex(x, y):
        f = (
            0.30 * np.sin(1.7 * x + 0.8 * y)
            + 0.25 * np.cos(2.3 * y - 1.1 * x)
            + 0.20 * np.sin(4.1 * x - 3.7 * y)
            + 0.15 * np.cos(0.9 * x * y * 0.2)
        )
        alb = (0.50 + 0.25 * f).astype(np.float32)
        gx = 0.20 * np.cos(1.7 * x + 0.8 * y)
        gy = -0.20 * np.sin(2.3 * y - 1.1 * x)
        nrm = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        return alb, nrm.astype(np.float32)

    t_deg = 20.0
    ct, st = math.cos(math.radians(t_deg)), math.sin(math.radians(t_deg))
    alb0, n0 = _synth_tex(AA, BB)
    valid0 = (np.abs(AA) <= 0.78 * roi_um) & (np.abs(BB) <= 0.58 * roi_um)
    v0 = vol.RectifiedView(
        tilt_deg=0.0, rot_deg=0.0, albedo=alb0, n_view=n0, n_world=n0,
        shadow_err=np.zeros((H, W), dtype=np.float32), valid=valid0,
        px_um=px_um, A0=A0, B0=B0, stage_mm=(0.0, 0.0), inlens=alb0.copy(),
    )

    for z_true in (-11.4, -3.5, 0.0, +3.7, +13.2):
        # At tilt T, chamber B = y * cos(T) - z_true * sin(T) => y = (B + z_true * sin(T)) / cos(T)
        y1 = (BB + z_true * st) / ct
        alb1, n1 = _synth_tex(AA, y1)
        valid1 = (np.abs(AA) <= 0.78 * roi_um) & (np.abs(BB) <= 0.58 * roi_um)
        v1 = vol.RectifiedView(
            tilt_deg=t_deg, rot_deg=0.0, albedo=alb1, n_view=n1, n_world=n1,
            shadow_err=np.zeros((H, W), dtype=np.float32), valid=valid1,
            px_um=px_um, A0=A0, B0=B0, stage_mm=(0.0, 0.0), inlens=alb1.copy(),
        )
        z_est, sc, sc0 = vol.estimate_bulk_z0(v0, v1, roi_um)
        assert abs(z_est - z_true) < 0.25, f"z_true={z_true}, z_est={z_est}, sc={sc}, sc0={sc0}"
        if abs(z_true) >= 3.0:
            assert sc > 0.85 and (sc - sc0) > 0.65, f"Peak not sharp enough: sc={sc}, sc0={sc0}"


if __name__ == "__main__":
    test_orthographic_roundtrip()
    test_3seg_cast_shadow_recovery()
    test_sign_flooded_tsdf_and_consistency()
    test_parity_with_sem_optics_and_reference()
    test_zero_numba_zero_fastmath_zero_truth_hygiene()
    test_estimate_bulk_z0_large_macro_elevation()
    print("ALL 6 UNIFIED S3_VOLUME UNIT, PARITY & HYGIENE TESTS PASSED!")
