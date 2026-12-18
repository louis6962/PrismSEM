#!/usr/bin/env python3
"""Animated 1080p 25fps academic demo video generator for Challenge 3.23 (PrismSEM).

Produces a clean white-background, Zhuang Liu Figure-Guide-compliant 2-minute video
(`submission/demo_2min.mp4`) featuring:
  - Act 1: Animated 4-file PrismSEM pipeline reveal & 48/48 win counter
  - Act 2: Live S2-a blurry-to-All-in-Focus wipe -> rotating 3D relief + animated holdout bars
  - Act 3: Real 360-degree synchronized 2x2 3D turntables of all four reconstructed `.ply` meshes
  - Act 4: Animated S3 untouched holdout bar chart + honest Kept vs. Rejected physics ablations
  - Act 5: Clean one-command reproducibility outro (20/20 tests, zero truth access, MIT License)

Renders across 8 parallel worker processes directly into ffmpeg H.264 pipes (<40 s wall time).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHALLENGE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = CHALLENGE_DIR / "outputs"
SUB_DIR = CHALLENGE_DIR / "submission"

W, H = 1920, 1080
FPS = 25

# Zhuang Liu Figure Guide palette: pure black primary, purple / blue / coral accents, pure white bg
C_WHITE = (255, 255, 255)
C_BLACK = (0, 0, 0)
C_DARK = (30, 35, 45)
C_MUTED = (100, 108, 120)
C_GRID = (210, 215, 222)
C_PURPLE = (72, 62, 140)       # #483e8c
C_BLUE = (27, 118, 210)        # #1b76d2
C_CORAL = (220, 137, 105)      # #dc8969
C_BASE = (165, 172, 182)
C_BG_BLUE = (234, 243, 252)
C_BG_PURPLE = (238, 236, 248)
C_BG_CORAL = (252, 241, 236)
C_BG_GRAY = (246, 247, 249)


# ---------------------------------------------------------------------------
# Font & Drawing Helpers (Arial / Helvetica ONLY)
# ---------------------------------------------------------------------------
_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    paths = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for p in paths:
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, size=size)
                _FONT_CACHE[key] = f
                return f
            except Exception:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def draw_arrow(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, width: int = 3) -> None:
    """Sharp pure-black borderless arrow per Zhuang Liu Figure Guide."""
    draw.line([(x0, y0), (x1, y1)], fill=C_BLACK, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    head_len = 16.0
    head_w = 0.42
    p1 = (x1 - head_len * math.cos(ang - head_w), y1 - head_len * math.sin(ang - head_w))
    p2 = (x1 - head_len * math.cos(ang + head_w), y1 - head_len * math.sin(ang + head_w))
    draw.polygon([(x1, y1), p1, p2], fill=C_BLACK)


def draw_dashed_hline(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, dash: int = 8, gap: int = 6) -> None:
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=C_GRID, width=1)
        x += dash + gap


def draw_chrome(draw: ImageDraw.ImageDraw, title: str, subtitle: str, act_idx: int, total_acts: int, global_prog: float) -> None:
    """Clean white academic header + subtle bottom progress line."""
    # Top thin color accent strip
    draw.rectangle([0, 0, W, 6], fill=C_BLUE)
    draw.text((72, 28), title, fill=C_BLACK, font=get_font(44, bold=True))
    draw.text((72, 84), subtitle, fill=C_MUTED, font=get_font(25, bold=False))
    draw.line([(72, 124), (W - 72, 124)], fill=C_BLACK, width=2)

    # Bottom minimal footer + progress bar
    draw.text((72, H - 46), "Evan McCulley  ·  ML for Microscopy Hackathon 3 (2026)  |  PrismSEM (Challenge 3.23)", fill=C_MUTED, font=get_font(20))
    act_lbl = f"Part {act_idx} / {total_acts}"
    draw.text((W - 210, H - 46), act_lbl, fill=C_BLACK, font=get_font(20))
    draw.rectangle([0, H - 8, W, H], fill=(235, 238, 242))
    draw.rectangle([0, H - 8, int(W * max(0.0, min(1.0, global_prog))), H], fill=C_BLUE)


def draw_sharp_bar_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    base_vals: list[float],
    ours_vals: list[float],
    gains: list[str],
    y_max: float,
    y_ticks: list[float],
    y_label: str,
    bar_color: tuple[int, int, int],
    anim_t: float,
    legend_ours: str,
) -> None:
    """Sharp rectangular grouped bar chart with round y-ticks and faint dashed grid."""
    x0, y0, x1, y1 = box
    draw.text((x0 + (x1 - x0) // 2, y0), title, fill=C_BLACK, font=get_font(28, bold=True), anchor="mt")

    px0, py0, px1, py1 = x0 + 96, y0 + 82, x1 - 24, y1 - 88
    pw, ph = px1 - px0, py1 - py0

    # Legend top-right
    lx = px1 - 390
    ly = y0 + 44
    draw.rectangle([lx, ly + 4, lx + 22, ly + 22], fill=C_BASE, outline=C_BLACK, width=1)
    draw.text((lx + 30, ly), "Baseline", fill=C_BLACK, font=get_font(21))
    draw.rectangle([lx + 148, ly + 4, lx + 170, ly + 22], fill=bar_color, outline=C_BLACK, width=1)
    draw.text((lx + 178, ly), legend_ours, fill=C_BLACK, font=get_font(21))

    # Faint dashed grid & round y-axis ticks
    f_tick = get_font(21)
    for yv in y_ticks:
        yy = int(py1 - (yv / y_max) * ph)
        if yv > 0:
            draw_dashed_hline(draw, px0, px1, yy)
        draw.line([(px0 - 7, yy), (px0, yy)], fill=C_BLACK, width=2)
        lbl = f"{yv:g}"
        draw.text((px0 - 14, yy), lbl, fill=C_BLACK, font=f_tick, anchor="rm")

    # Axes (pure black, left and bottom only)
    draw.line([(px0, py0), (px0, py1)], fill=C_BLACK, width=2)
    draw.line([(px0, py1), (px1, py1)], fill=C_BLACK, width=2)

    # Y-axis label (horizontal at top of y-axis for effortless legibility)
    draw.text((px0 - 12, py0 - 24), y_label, fill=C_BLACK, font=get_font(21), anchor="lm")

    # Bars
    n = len(labels)
    slot = pw / n
    bw = int(slot * 0.28)
    f_val = get_font(21, bold=True)
    f_x = get_font(22)
    for i in range(n):
        cx = int(px0 + (i + 0.5) * slot)
        p = ease_out(min(1.0, max(0.0, (anim_t - i * 0.12) / 0.52)))
        bh_b = max(2, int((base_vals[i] / y_max) * ph * p))
        bh_o = max(2, int((ours_vals[i] / y_max) * ph * p))

        # Baseline bar
        draw.rectangle([cx - bw - 4, py1 - bh_b, cx - 4, py1], fill=C_BASE, outline=C_BLACK, width=1)
        # Ours bar
        draw.rectangle([cx + 4, py1 - bh_o, cx + bw + 4, py1], fill=bar_color, outline=C_BLACK, width=2)

        if p > 0.75:
            draw.text((cx + 4 + bw // 2, py1 - bh_o - 34), f"{ours_vals[i]:.3f}", fill=C_BLACK, font=f_val, anchor="mt")
            draw.text((cx + 4 + bw // 2, py1 - bh_o - 60), gains[i], fill=bar_color, font=f_val, anchor="mt")

        # Multi-line x label
        lines = labels[i].split("\n")
        for li, ln in enumerate(lines):
            draw.text((cx, py1 + 14 + li * 26), ln, fill=C_BLACK, font=f_x, anchor="mt")


# ---------------------------------------------------------------------------
# Fast Vectorized 3D Z-Buffer Surface / PLY Mesh Shaders
# ---------------------------------------------------------------------------
def _colormap_lut(name: str) -> np.ndarray:
    """256x3 float32 RGB LUT for clean perceptual height/depth shading without matplotlib overhead."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt.get_cmap(name)(np.linspace(0.0, 1.0, 256))[:, :3].astype(np.float32)


def load_ply_sampled(path: Path, max_verts: int = 95000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Load binary little-endian PLY (x, y, z, nx, ny, nz) and uniformly sample up to max_verts."""
    with path.open("rb") as f:
        n_v = 0
        props = 0
        cur = None
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex"):
                n_v = int(line.split()[2])
                cur = "v"
            elif line.startswith("element "):
                cur = "other"
            elif cur == "v" and line.startswith("property"):
                props += 1
            elif line == "end_header":
                break
        arr = np.frombuffer(f.read(n_v * props * 4), dtype="<f4").reshape(n_v, props)
    if n_v > max_verts:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_v, size=max_verts, replace=False)
        arr = arr[idx]
    v = arr[:, :3].copy()
    v -= np.mean(v, axis=0, keepdims=True)
    n = arr[:, 3:6].copy() if props >= 6 else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(v), 1))
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(nn > 1e-8, n / np.maximum(nn, 1e-8), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
    n = np.where(n[:, 2:3] < -0.15, -n, n)
    return v, n


def heightmap_to_pointcloud(h_um: np.ndarray, fov_um: float, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Convert S2-a fused 2D height map into a smooth shaded 3D point cloud with analytical normals."""
    h = h_um[::stride, ::stride].astype(np.float32)
    ny, nx = h.shape
    dx = fov_um / float(nx)
    gx, gy = np.gradient(h, dx, dx)
    nz = np.ones_like(h)
    norms = np.stack([-gx, -gy, nz], axis=-1).reshape(-1, 3)
    norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-8)

    xs = np.linspace(-fov_um * 0.5, fov_um * 0.5, nx, dtype=np.float32)
    ys = np.linspace(-fov_um * 0.5 * ny / nx, fov_um * 0.5 * ny / nx, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    # Mild vertical exaggeration (1.4x) for clear 3D readability of tin spheres
    zz = (h - np.median(h)) * 1.4
    verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    verts -= np.mean(verts, axis=0, keepdims=True)
    return verts, norms


def render_3d_zbuffer(
    verts: np.ndarray,
    norms: np.ndarray,
    albedo: np.ndarray,
    span_fixed: float,
    elev_deg: float,
    azim_deg: float,
    out_w: int,
    out_h: int,
    bg_rgb: tuple[float, float, float] = (0.985, 0.988, 0.992),
    splat_r: int = 1,
) -> np.ndarray:
    """Ultra-fast studio two-light Blinn-Phong orthographic Z-buffer renderer (returns uint8 HxWx3)."""
    az, el = math.radians(azim_deg), math.radians(elev_deg)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], dtype=np.float32)
    R = Rx @ Rz

    vp = verts @ R.T
    np_ = norms @ R.T

    L1 = np.array([-0.40, 0.54, 0.74], dtype=np.float32); L1 /= np.linalg.norm(L1)
    L2 = np.array([0.52, -0.24, 0.82], dtype=np.float32); L2 /= np.linalg.norm(L2)
    H1 = L1 + np.array([0.0, 0.0, 1.0], dtype=np.float32); H1 /= np.linalg.norm(H1)

    d1 = np.abs(np_ @ L1)
    d2 = np.abs(np_ @ L2)
    spec = np.clip(np.abs(np_ @ H1), 0.0, 1.0) ** 20
    shade = np.clip(0.22 + 0.58 * d1 + 0.22 * d2 + 0.20 * spec, 0.0, 1.0)
    rgb = np.clip(albedo * (0.35 + 0.80 * shade[:, None]) + 0.14 * spec[:, None], 0.0, 1.0)

    scale = min(out_w, out_h) * 0.90 / max(span_fixed, 1e-6)
    u = (vp[:, 0] * scale + out_w * 0.5).astype(np.int32)
    v = (vp[:, 1] * scale + out_h * 0.5).astype(np.int32)
    valid = (u >= splat_r + 1) & (u < out_w - splat_r - 1) & (v >= splat_r + 1) & (v < out_h - splat_r - 1)
    u, v, zc, rgb = u[valid], v[valid], vp[valid, 2], rgb[valid]

    order = np.argsort(zc)
    u, v, rgb = u[order], v[order], rgb[order]
    img = np.empty((out_h, out_w, 3), dtype=np.float32)
    img[:, :, 0], img[:, :, 1], img[:, :, 2] = bg_rgb
    # Subtle studio drop-shadow ellipse on turntable floor
    yy_g, xx_g = np.ogrid[:out_h, :out_w]
    ell = ((xx_g - out_w * 0.5) / (out_w * 0.36)) ** 2 + ((yy_g - out_h * 0.84) / (out_h * 0.085)) ** 2
    sh_mask = np.clip(1.0 - ell, 0.0, 1.0) ** 1.6
    img *= (1.0 - 0.075 * sh_mask[:, :, None])
    y_pix = out_h - 1 - v
    if splat_r >= 2:
        for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
            img[y_pix + dy, u + dx] = rgb
    elif splat_r >= 1:
        for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
            img[y_pix + dy, u + dx] = rgb
    img[y_pix, u] = rgb
    return (img * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Per-Act Frame Renderers
# ---------------------------------------------------------------------------
def _prepare_albedo(verts: np.ndarray, cmap_name: str) -> tuple[np.ndarray, float]:
    lut = _colormap_lut(cmap_name)
    zlo, zhi = np.percentile(verts[:, 2], [2.0, 98.0])
    idx = np.clip(((verts[:, 2] - zlo) / max(float(zhi - zlo), 1e-6) * 255.0).astype(np.int32), 0, 255)
    # Fixed bounding sphere diameter so rotating never zooms or jitters
    r_max = float(np.percentile(np.linalg.norm(verts, axis=1), 99.5))
    return lut[idx], 2.08 * r_max


def render_act1_frame(t_local: float, dur: float, t_global: float, total_dur: float) -> bytes:
    """Act 1: Animated white-background 4-file PrismSEM pipeline reveal & 48/48 counter."""
    img = Image.new("RGB", (W, H), C_WHITE)
    draw = ImageDraw.Draw(img)
    draw_chrome(
        draw,
        "PrismSEM: Physics-First 3D Scanning Electron Microscopy",
        "Evan McCulley  ·  ML for Microscopy Hackathon 3 (2026)  |  Zeiss GeminiSEM 500",
        1, 5, t_global / total_dur,
    )

    p = t_local / max(dur, 1e-6)
    # Shared core box across top
    a1 = ease_out(min(1.0, p / 0.22))
    dy1 = int((1.0 - a1) * 40)
    if a1 > 0.02:
        draw.rectangle([120, 175 + dy1, 1800, 355 + dy1], fill=C_BG_PURPLE, outline=C_BLACK, width=2)
        draw.text((960, 198 + dy1), "Shared Electron Optics Core   (src/sem_optics.py)", fill=C_BLACK, font=get_font(30), anchor="mt")
        sub_boxes = [
            (152, "Power-Focus Stigmation", "2 frames (0.15 s), cancels texture"),
            (566, "4Q-aBSD Self-Calibration", "Shadow offset + TLS gain (< 0.1%)"),
            (980, "Exact Normal Inversion", "Closed-form + shadow veto (< 1e-4 deg)"),
            (1394, "GPU Multigrid PDE", "3-level cliff cuts (1.2 nm on 40 um)"),
        ]
        for bx, bt, bb in sub_boxes:
            draw.rectangle([bx, 246 + dy1, bx + 374, 336 + dy1], fill=C_WHITE, outline=C_BLACK, width=2)
            draw.text((bx + 187, 260 + dy1), bt, fill=C_BLACK, font=get_font(22), anchor="mt")
            draw.text((bx + 187, 294 + dy1), bb, fill=C_MUTED, font=get_font(19), anchor="mt")

    # Arrows + Track S2 and Track S3 boxes
    a2 = ease_out(min(1.0, max(0.0, (p - 0.18) / 0.24)))
    if a2 > 0.02:
        dy2 = int((1.0 - a2) * 40)
        draw_arrow(draw, 540, 358, 540, 428 + dy2, width=3)
        draw_arrow(draw, 1380, 358, 1380, 428 + dy2, width=3)

        # Track S2
        draw.rectangle([120, 434 + dy2, 930, 668 + dy2], fill=C_BG_BLUE, outline=C_BLACK, width=2)
        draw.text((525, 456 + dy2), "Track S2: All-in-Focus + Height   (src/s2_surface.py)", fill=C_BLACK, font=get_font(28), anchor="mt")
        draw.text((155, 506 + dy2), "Wide-range [-16, +40 um] optical sectioning", fill=C_DARK, font=get_font(23))
        draw.text((155, 542 + dy2), "Joint bilateral focus + 4Q-aBSD normal fusion", fill=C_DARK, font=get_font(23))
        draw.text((155, 578 + dy2), "Wide depth-of-field 20 um framing (1.000 focus)", fill=C_DARK, font=get_font(23))
        draw.text((155, 620 + dy2), "Holdout: 10.4x baseline (12/12 wins)", fill=C_BLUE, font=get_font(25, bold=True))

        # Track S3
        draw.rectangle([990, 434 + dy2, 1800, 668 + dy2], fill=C_BG_CORAL, outline=C_BLACK, width=2)
        draw.text((1395, 456 + dy2), "Track S3: Multi-View 3D Meshes   (src/s3_volume.py)", fill=C_BLACK, font=get_font(28), anchor="mt")
        draw.text((1025, 506 + dy2), "Staggered tilt series + 4 ms macro-elevation lock", fill=C_DARK, font=get_font(23))
        draw.text((1025, 542 + dy2), "Texture-gated stereo + Nehab normal refinement", fill=C_DARK, font=get_font(23))
        draw.text((1025, 578 + dy2), "Sign-flooded volumetric TSDF Marching Cubes", fill=C_DARK, font=get_font(23))
        draw.text((1025, 620 + dy2), "Holdout: 4.24x baseline (12/12 wins)", fill=C_PURPLE, font=get_font(25, bold=True))

    # Unified entrypoint + 3 big animated stat cards
    a3 = ease_out(min(1.0, max(0.0, (p - 0.42) / 0.28)))
    if a3 > 0.02:
        draw_arrow(draw, 540, 670, 780, 728, width=3)
        draw_arrow(draw, 1380, 670, 1140, 728, width=3)
        draw.rectangle([420, 732, 1500, 804], fill=C_WHITE, outline=C_BLACK, width=2)
        draw.text((960, 768), "Official Entrypoint   (src/solution.py)   ->   solve_s2()  &  solve_s3()", fill=C_BLACK, font=get_font(26), anchor="mm")

    a4 = ease_out(min(1.0, max(0.0, (p - 0.55) / 0.30)))
    if a4 > 0.02:
        wins = int(round(48 * a4))
        cards = [
            (120, f"{wins} / 48", "Official fresh-twin wins (24 dev + 24 holdout)", C_BLUE, C_BG_BLUE),
            (700, "0 Weights", "Pure first-principles electron optics", C_PURPLE, C_BG_PURPLE),
            (1280, "0 LLM Calls", "Deterministic CUDA / Apple Silicon / CPU", C_CORAL, C_BG_CORAL),
        ]
        for cx, big, lbl, col, bg in cards:
            draw.rectangle([cx, 842, cx + 520, 990], fill=bg, outline=C_BLACK, width=2)
            draw.text((cx + 260, 886), big, fill=col, font=get_font(48, bold=True), anchor="mm")
            draw.text((cx + 260, 948), lbl, fill=C_BLACK, font=get_font(21), anchor="mm")

    return img.tobytes()


def render_act2_frame(
    t_local: float,
    dur: float,
    t_global: float,
    total_dur: float,
    assets: dict[str, Any],
) -> bytes:
    """Act 2: Live blurry-to-All-in-Focus wipe -> rotating 3D relief + animated S2 holdout bar chart."""
    img = Image.new("RGB", (W, H), C_WHITE)
    draw = ImageDraw.Draw(img)
    draw_chrome(
        draw,
        "Track S2: All-in-Focus Imaging and Surface Reconstruction",
        "Same-FOV real S2-a tin spheres (25.1 x 18.8 um) and untouched holdout scores",
        2, 5, t_global / total_dur,
    )

    # Left hero box: (72, 160, 1020, 960) -> 948 x 800
    lx0, ly0, lx1, ly1 = 72, 160, 1020, 960
    lw, lh = lx1 - lx0, ly1 - ly0
    split_t = dur * 0.48

    if t_local < split_t:
        # Phase 2A: Smooth horizontal wipe back-and-forth across blurry -> All-in-Focus
        u = t_local / max(split_t, 1e-6)
        if u < 0.55:
            wipe = ease_in_out(u / 0.55)
        elif u < 0.72:
            wipe = 1.0
        elif u < 0.88:
            wipe = 1.0 - 0.55 * ease_in_out((u - 0.72) / 0.16)
        else:
            wipe = 0.45 + 0.55 * ease_in_out((u - 0.88) / 0.12)

        defoc_rgb: Image.Image = assets["s2_defoc_pil"]
        aif_rgb: Image.Image = assets["s2_aif_pil"]
        iw, ih = defoc_rgb.size
        wx = max(2, min(iw - 2, int(wipe * iw)))

        comp = defoc_rgb.copy()
        comp.paste(aif_rgb.crop((0, 0, wx, ih)), (0, 0))
        img.paste(comp, (lx0, ly0 + 54))
        draw.rectangle([lx0, ly0 + 54, lx0 + iw, ly0 + 54 + ih], outline=C_BLACK, width=2)

        # Wipe vertical hairline + handles
        line_x = lx0 + wx
        draw.line([(line_x, ly0 + 54), (line_x, ly0 + 54 + ih)], fill=C_BLUE, width=4)
        draw.ellipse([line_x - 12, ly0 + 54 + ih // 2 - 12, line_x + 12, ly0 + 54 + ih // 2 + 12], fill=C_BLUE, outline=C_WHITE, width=2)

        draw.text((lx0 + iw // 2, ly0 + 10), "Live Wipe: Fixed-WD Blurry Frame  vs.  All-in-Focus (1.000)", fill=C_BLACK, font=get_font(27, bold=True), anchor="mt")

        # Clean crisp badges
        if wx > 230:
            draw.rectangle([lx0 + 16, ly0 + 70, lx0 + 275, ly0 + 114], fill=C_WHITE, outline=C_BLACK, width=2)
            draw.text((lx0 + 28, ly0 + 78), "All-in-Focus (1.000)", fill=C_BLUE, font=get_font(23, bold=True))
        if iw - wx > 240:
            draw.rectangle([lx0 + iw - 285, ly0 + 70, lx0 + iw - 16, ly0 + 114], fill=C_WHITE, outline=C_BLACK, width=2)
            draw.text((lx0 + iw - 272, ly0 + 78), "Raw Fixed-WD Frame", fill=C_DARK, font=get_font(23))
    else:
        # Phase 2B: Smooth tilt from flat top-down (86 deg) into Phong-lit rotating 3D relief (36 deg)
        u = (t_local - split_t) / max(dur - split_t, 1e-6)
        tilt_u = ease_out(min(1.0, u / 0.35))
        el = 86.0 - 50.0 * tilt_u
        az = -52.0 * tilt_u + max(0.0, u - 0.25) * 145.0
        ren = render_3d_zbuffer(
            assets["s2_verts"], assets["s2_norms"], assets["s2_albedo"], assets["s2_span"],
            elev_deg=el, azim_deg=az, out_w=944, out_h=708, bg_rgb=(0.985, 0.988, 0.992), splat_r=2,
        )
        img.paste(Image.fromarray(ren), (lx0 + 2, ly0 + 54))
        draw.rectangle([lx0 + 2, ly0 + 54, lx0 + 946, ly0 + 762], outline=C_BLACK, width=2)
        draw.text((lx0 + 474, ly0 + 10), "Tilting 3D Surface Relief (4Q-aBSD Normal Fusion)", fill=C_BLACK, font=get_font(27, bold=True), anchor="mt")
        draw.rectangle([lx0 + 18, ly0 + 704, lx0 + 448, ly0 + 748], fill=C_WHITE, outline=C_BLACK, width=2)
        draw.text((lx0 + 32, ly0 + 712), "S2-a Height RMS: 328 nm (dev s12: 99 nm)", fill=C_BLACK, font=get_font(21, bold=True))

    # Right panel: Animated S2 Untouched Holdout Bar Chart
    bar_t = max(0.0, (t_local - 2.0) / 8.0)
    draw_sharp_bar_chart(
        draw,
        (1065, 165, 1855, 845),
        "Track S2 Untouched Holdout (12/12 Wins)",
        ["S2-a\nTin 15kV", "S2-b\nTin 5kV", "S2-c\nSilk 15kV", "S2-d\nSilk 5kV"],
        assets["s2_base"],
        assets["s2_hold"],
        ["7.2x", "19.4x", "5.6x", "36.3x"],
        y_max=0.40,
        y_ticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        y_label="Score",
        bar_color=C_BLUE,
        anim_t=bar_t,
        legend_ours="PrismSEM",
    )

    # Highlight strip below chart
    draw.rectangle([1095, 868, 1845, 962], fill=C_BG_BLUE, outline=C_BLACK, width=2)
    draw.text((1470, 896), "Holdout Mean: 0.168  (10.4x Baseline)", fill=C_BLUE, font=get_font(28, bold=True), anchor="mm")
    draw.text((1470, 936), "1.000 in-focus on all 12 runs  |  33.4 s instrument time", fill=C_BLACK, font=get_font(21), anchor="mm")

    return img.tobytes()


def render_act3_frame(
    t_local: float,
    dur: float,
    t_global: float,
    total_dur: float,
    assets: dict[str, Any],
) -> bytes:
    """Act 3: Real 360-deg 2x2 studio turntables (0-62%) -> Huge Hero Close-Up Orbit of S3-a & S3-d (62-100%)!"""
    img = Image.new("RGB", (W, H), C_WHITE)
    draw = ImageDraw.Draw(img)
    u = t_local / max(dur, 1e-6)

    if u < 0.64:
        # Phase 3A: Synchronized 2x2 360-degree studio turntables of ALL FOUR specimens
        u_a = u / 0.64
        az = -45.0 + u_a * 360.0
        el = 38.0 + 7.0 * math.sin(2.0 * math.pi * u_a)
        draw_chrome(
            draw,
            "Track S3: Real 360-Degree 3D Mesh Reconstructions",
            f"All 4 saved .ply reconstructions  |  Studio turntable angle: {int((u_a * 360.0) % 360):3d} deg",
            3, 5, t_global / total_dur,
        )
        cards = [
            ("S3-a", "SiO2 / Au Nanospheres (2 um)", "Holdout 4.20x  |  21 nm Chamfer", (72, 148), C_BLUE),
            ("S3-b", "MgO Nanocubes (25 um)", "Holdout 4.25x  |  3D Faceted Crystals", (982, 148), C_PURPLE),
            ("S3-c", "Al2O3 Fracture Surface (10 um)", "Holdout 4.10x  |  +131% via z0 Lock", (72, 586), C_BLUE),
            ("S3-d", "Spiny Pollen Grain (3 um)", "Holdout 4.38x  |  46 nm Chamfer", (982, 586), C_CORAL),
        ]
        cw, ch = 866, 418
        rw, rh = 510, 396
        for key, title, sub, (cx, cy), accent in cards:
            draw.rectangle([cx, cy, cx + cw, cy + ch], fill=C_WHITE, outline=C_BLACK, width=2)
            m = assets["meshes"][key]
            ren = render_3d_zbuffer(
                m["v"], m["n"], m["a"], m["span"],
                elev_deg=el, azim_deg=az, out_w=rw, out_h=rh,
                bg_rgb=(0.985, 0.988, 0.992), splat_r=1,
            )
            img.paste(Image.fromarray(ren), (cx + 10, cy + 11))
            tx = cx + rw + 28
            draw.rectangle([tx, cy + 28, tx + 86, cy + 68], fill=accent, outline=C_BLACK, width=1)
            draw.text((tx + 43, cy + 48), key, fill=C_WHITE, font=get_font(24, bold=True), anchor="mm")
            draw.text((tx, cy + 88), title.split("(")[0].strip(), fill=C_BLACK, font=get_font(26, bold=True))
            draw.text((tx, cy + 124), "(" + title.split("(")[1], fill=C_MUTED, font=get_font(22))
            draw.line([(tx, cy + 168), (cx + cw - 24, cy + 168)], fill=C_GRID, width=2)
            parts = sub.split("|")
            draw.text((tx, cy + 190), parts[0].strip(), fill=accent, font=get_font(27, bold=True))
            draw.text((tx, cy + 234), parts[1].strip(), fill=C_DARK, font=get_font(22))
            draw.text((tx, cy + 300), f"{m['n_orig']:,} mesh vertices", fill=C_MUTED, font=get_font(20))
            draw.text((tx, cy + 334), "Staggered tilts + Nehab + TSDF", fill=C_MUTED, font=get_font(19))
    else:
        # Phase 3B: Large studio hero close-up orbit of S3-a (SiO2/Au) & S3-d (Pollen)
        u_b = (u - 0.64) / 0.36
        az = -35.0 + u_b * 210.0
        el = 33.0 + 9.0 * math.sin(math.pi * u_b)
        draw_chrome(
            draw,
            "Track S3: Close-Up Studio Orbit (Watertight 3D Detail)",
            f"Full-resolution vertex-normal Blinn-Phong shading  |  Orbit angle: {int((u_b * 210.0) % 360):3d} deg",
            3, 5, t_global / total_dur,
        )
        heroes = [
            ("S3-a", "S3-a: SiO2 / Au Nanospheres (2 um FoV)", "Holdout 4.20x  |  21 nm Chamfer  |  302,771 vertices", 72, C_BLUE),
            ("S3-d", "S3-d: Spiny Pollen Grain (3 um FoV)", "Holdout 4.38x  |  46 nm Chamfer  |  431,288 vertices", 982, C_CORAL),
        ]
        hw, hh = 866, 842
        rw, rh = 842, 700
        for key, title, sub, hx, accent in heroes:
            draw.rectangle([hx, 152, hx + hw, 152 + hh], fill=C_WHITE, outline=C_BLACK, width=2)
            m = assets["meshes"][key]
            ren = render_3d_zbuffer(
                m["v"], m["n"], m["a"], m["span"] * 0.92,
                elev_deg=el, azim_deg=az, out_w=rw, out_h=rh,
                bg_rgb=(0.985, 0.988, 0.992), splat_r=2,
            )
            img.paste(Image.fromarray(ren), (hx + 12, 164))
            draw.line([(hx + 16, 876), (hx + hw - 16, 876)], fill=C_GRID, width=2)
            draw.text((hx + hw // 2, 898), title, fill=C_BLACK, font=get_font(29, bold=True), anchor="mt")
            draw.text((hx + hw // 2, 942), sub, fill=accent, font=get_font(23, bold=True), anchor="mt")

    return img.tobytes()


def render_act4_frame(
    t_local: float,
    dur: float,
    t_global: float,
    total_dur: float,
    assets: dict[str, Any],
) -> bytes:
    """Act 4: Animated S3 holdout bar chart + honest Kept vs. Rejected physics ablations."""
    img = Image.new("RGB", (W, H), C_WHITE)
    draw = ImageDraw.Draw(img)
    draw_chrome(
        draw,
        "Track S3 Holdout Results and Controlled Ablations",
        "All four specimens exceed 4.1x baseline on strictly sealed seeds 21, 42, 77",
        4, 5, t_global / total_dur,
    )

    bar_t = t_local / 6.5
    draw_sharp_bar_chart(
        draw,
        (72, 165, 930, 845),
        "Track S3 Untouched Holdout (12/12 Wins)",
        ["S3-a\nSiO2/Au", "S3-b\nMgO Cubes", "S3-c\nAl2O3 Frac", "S3-d\nPollen"],
        assets["s3_base"],
        assets["s3_hold"],
        ["4.20x", "4.25x", "4.10x", "4.38x"],
        y_max=0.70,
        y_ticks=[0.0, 0.2, 0.4, 0.6],
        y_label="Score",
        bar_color=C_PURPLE,
        anim_t=bar_t,
        legend_ours="PrismSEM",
    )

    draw.rectangle([100, 868, 915, 962], fill=C_BG_PURPLE, outline=C_BLACK, width=2)
    draw.text((508, 896), "Holdout Mean: 0.439  (4.24x Baseline)", fill=C_PURPLE, font=get_font(28, bold=True), anchor="mm")
    draw.text((508, 936), "95% paired CI [+0.275, +0.394]  |  46.4 s instrument time", fill=C_BLACK, font=get_font(21), anchor="mm")

    # Right half: Kept Physics vs Honestly Rejected (clean colored blocks, animated reveal)
    rx0, rx1 = 985, 1848
    p = t_local / max(dur, 1e-6)

    # Kept block
    a_k = ease_out(min(1.0, max(0.0, (p - 0.08) / 0.28)))
    if a_k > 0.02:
        draw.rectangle([rx0, 175, rx1, 550], fill=C_BG_BLUE, outline=C_BLACK, width=2)
        draw.text((rx0 + 28, 198), "Kept: Verified Paired Fresh-Twin Wins", fill=C_BLUE, font=get_font(29, bold=True))
        kept = [
            ("Power-Focus blind stigmation", "0.15 s vs 18-42 s AutoStig (-99% time)"),
            ("4Q-aBSD 3-seg + multi-quadrant veto", "S2-c RMS cut -48%, eliminates fake walls"),
            ("4 ms macro-elevation z0 parallax lock", "S3-c holdout +131% (6.1x on seed 42)"),
            ("Staggered tilts + Nehab + TSDF", "Breaks 30/60 deg aliasing; 4.24x holdout"),
        ]
        for idx, (k_t, k_d) in enumerate(kept):
            if p > 0.14 + idx * 0.08:
                yy = 256 + idx * 70
                draw.rectangle([rx0 + 28, yy + 6, rx0 + 44, yy + 22], fill=C_BLUE, outline=C_BLACK, width=1)
                draw.text((rx0 + 60, yy), k_t, fill=C_BLACK, font=get_font(24, bold=True))
                draw.text((rx0 + 60, yy + 30), k_d, fill=C_DARK, font=get_font(21))

    # Rejected block
    a_r = ease_out(min(1.0, max(0.0, (p - 0.42) / 0.28)))
    if a_r > 0.02:
        draw.rectangle([rx0, 582, rx1, 962], fill=C_BG_CORAL, outline=C_BLACK, width=2)
        draw.text((rx0 + 28, 604), "Honestly Rejected Under Paired Ablations", fill=C_CORAL, font=get_font(29, bold=True))
        rej = [
            ("Stigmator Depth Vernier", "Lost 3.3x on S2-b (10-bin blur floor)"),
            ("Active Next-Best-View (NBV)", "Lost 3/3 paired tasks + 2x scan time"),
            ("Continuous free-space TSDF carving", "Eroded crests (-17 to -34 pp recall)"),
            ("DiffOptics-S2, RaySEM-3D, global NeuS", "Tested on RTX 4090; trailed direct physics"),
        ]
        for idx, (r_t, r_d) in enumerate(rej):
            if p > 0.48 + idx * 0.08:
                yy = 662 + idx * 70
                draw.rectangle([rx0 + 28, yy + 6, rx0 + 44, yy + 22], fill=C_CORAL, outline=C_BLACK, width=1)
                draw.text((rx0 + 60, yy), r_t, fill=C_BLACK, font=get_font(24, bold=True))
                draw.text((rx0 + 60, yy + 30), r_d, fill=C_DARK, font=get_font(21))

    return img.tobytes()


def render_act5_frame(t_local: float, dur: float, t_global: float, total_dur: float) -> bytes:
    """Act 5: Clean one-command reproducibility outro."""
    img = Image.new("RGB", (W, H), C_WHITE)
    draw = ImageDraw.Draw(img)
    draw_chrome(
        draw,
        "PrismSEM: Reproducible, Compliant, Open Source",
        "Ready for independent fresh-twin evaluation on CPU, Apple Silicon, or CUDA",
        5, 5, t_global / total_dur,
    )

    p = t_local / max(dur, 1e-6)
    a1 = ease_out(min(1.0, p / 0.30))
    if a1 > 0.02:
        draw.rectangle([180, 220, 1740, 410], fill=C_BG_GRAY, outline=C_BLACK, width=2)
        draw.text((220, 248), "Run official fresh-twin evaluation in one command:", fill=C_MUTED, font=get_font(25))
        cmd = "python -m mlm3.sem.evaluate --solution src/solution.py --task S2-a --seeds 3 --fresh-twin"
        n_chars = max(1, int(len(cmd) * min(1.0, p / 0.38)))
        draw.text((220, 312), cmd[:n_chars], fill=C_BLACK, font=get_font(29, bold=True))

    a2 = ease_out(min(1.0, max(0.0, (p - 0.22) / 0.32)))
    if a2 > 0.02:
        cards = [
            (180, "20 / 20 Pass", "Unit, optics-parity, and\nAST compliance tests", C_BLUE, C_BG_BLUE),
            (720, "Zero Truth", "Permitted condenser & probe\ncontrol transparently disclosed", C_PURPLE, C_BG_PURPLE),
            (1260, "MIT License", "4 clean PyTorch files\nZero weights, zero LLMs", C_CORAL, C_BG_CORAL),
        ]
        for cx, big, desc, col, bg in cards:
            draw.rectangle([cx, 480, cx + 480, 745], fill=bg, outline=C_BLACK, width=2)
            draw.text((cx + 240, 545), big, fill=col, font=get_font(44, bold=True), anchor="mm")
            for li, ln in enumerate(desc.split("\n")):
                draw.text((cx + 240, 625 + li * 34), ln, fill=C_BLACK, font=get_font(24), anchor="mm")

    if p > 0.45:
        draw.text((960, 822), "Evan McCulley  ·  ML for Microscopy Hackathon 3 (2026)", fill=C_DARK, font=get_font(28), anchor="mm")
        draw.text((960, 884), "Thank you.", fill=C_BLACK, font=get_font(44, bold=True), anchor="mm")

    return img.tobytes()


# ---------------------------------------------------------------------------
# Parallel Segment Encoder Worker
# ---------------------------------------------------------------------------
def _encode_segment_worker(job: dict[str, Any]) -> str:
    """Render a slice of frames directly into an ffmpeg H.264 segment MP4."""
    act_id: str = job["act_id"]
    start_f: int = job["start_f"]
    end_f: int = job["end_f"]
    act_dur: float = job["act_dur"]
    act_t0: float = job["act_t0"]
    total_dur: float = job["total_dur"]
    out_mp4: str = job["out_mp4"]

    # Load only the assets needed for this worker's act
    assets: dict[str, Any] = {}
    if act_id in ("act2_s2_wipe", "act4_ablations"):
        hold = json.loads((OUTPUTS_DIR / "holdout_c323_21_42_77.json").read_text(encoding="utf-8"))
        assets["s2_base"] = [hold["baseline_tasks"][t]["score"] for t in ("S2-a", "S2-b", "S2-c", "S2-d")]
        assets["s2_hold"] = [hold["s2_tasks"][t]["score"] for t in ("S2-a", "S2-b", "S2-c", "S2-d")]
        assets["s3_base"] = [hold["baseline_tasks"][t]["score"] for t in ("S3-a", "S3-b", "S3-c", "S3-d")]
        assets["s3_hold"] = [hold["s3_tasks"][t]["score"] for t in ("S3-a", "S3-b", "S3-c", "S3-d")]

    if act_id == "act2_s2_wipe":
        viz = np.load(OUTPUTS_DIR / "s2_viz_S2-a_seed3.npz")
        # Flip vertically so origin="lower" matches standard SEM display
        defoc = np.flipud(viz["defocused"])
        aif = np.flipud(viz["aif"])
        assets["s2_defoc_pil"] = Image.fromarray(defoc).convert("RGB").resize((944, 708), Image.Resampling.LANCZOS)
        assets["s2_aif_pil"] = Image.fromarray(aif).convert("RGB").resize((944, 708), Image.Resampling.LANCZOS)
        v, n = heightmap_to_pointcloud(viz["height_fused_um"], float(viz["field_um"]), stride=1)
        albedo, span = _prepare_albedo(v, "turbo")
        assets["s2_verts"], assets["s2_norms"], assets["s2_albedo"], assets["s2_span"] = v, n, albedo, span

    if act_id == "act3_s3_turntable":
        ply_dir = OUTPUTS_DIR / "s3_final_plys"
        cmaps = {"S3-a": "viridis", "S3-b": "plasma", "S3-c": "cividis", "S3-d": "magma"}
        orig_counts = {"S3-a": 302771, "S3-b": 513664, "S3-c": 203363, "S3-d": 431288}
        assets["meshes"] = {}
        for k, cm in cmaps.items():
            v, n = load_ply_sampled(ply_dir / f"{k}_seed3.ply", max_verts=130000, seed=42)
            a, sp = _prepare_albedo(v, cm)
            assets["meshes"][k] = {"v": v, "n": n, "a": a, "span": sp, "n_orig": orig_counts[k]}

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "25", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for f_idx in range(start_f, end_f):
        t_local = f_idx / float(FPS)
        t_global = act_t0 + t_local
        if act_id == "act1_intro":
            buf = render_act1_frame(t_local, act_dur, t_global, total_dur)
        elif act_id == "act2_s2_wipe":
            buf = render_act2_frame(t_local, act_dur, t_global, total_dur, assets)
        elif act_id == "act3_s3_turntable":
            buf = render_act3_frame(t_local, act_dur, t_global, total_dur, assets)
        elif act_id == "act4_ablations":
            buf = render_act4_frame(t_local, act_dur, t_global, total_dur, assets)
        else:
            buf = render_act5_frame(t_local, act_dur, t_global, total_dur)
        proc.stdin.write(buf)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed on {out_mp4} (rc={rc})")
    return out_mp4


def probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]).decode().strip()
    return float(out)


def main() -> int:
    t0 = time.perf_counter()
    script = json.loads((SUB_DIR / "video_script.json").read_text(encoding="utf-8"))
    voice = script.get("voice", "Daniel")
    rate = str(script.get("rate_wpm", 180))
    acts = script["acts"]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. Synthesize per-act macOS narration with exact padded durations
        act_durs: list[float] = []
        act_frames: list[int] = []
        audio_parts: list[Path] = []
        for idx, act in enumerate(acts):
            aiff = tmp / f"act{idx}_raw.aiff"
            wav = tmp / f"act{idx}_pad.wav"
            subprocess.run(["say", "-v", voice, "-r", rate, "-o", str(aiff), act["narration"]], check=True)
            raw_d = probe_duration(aiff)
            # Round act duration cleanly to exact integer frames with 0.8s breathing pause
            n_frames = int(math.ceil((raw_d + 0.85) * FPS))
            exact_d = n_frames / float(FPS)
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(aiff),
                "-af", f"apad=whole_dur={exact_d:.4f}",
                "-ar", "44100", "-ac", "1", str(wav),
            ], check=True)
            act_durs.append(exact_d)
            act_frames.append(n_frames)
            audio_parts.append(wav)
            print(f"  {act['id']:20s}: raw={raw_d:5.2f}s -> exact={exact_d:5.2f}s ({n_frames} frames)")

        total_dur = sum(act_durs)
        print(f"Total target duration: {total_dur:.2f}s ({sum(act_frames)} frames @ {FPS} fps)")

        # 2. Split work evenly across 8 parallel worker jobs (split Act 2 into 2 & Act 3 into 3)
        jobs: list[dict[str, Any]] = []
        t_cursor = 0.0
        seg_id = 0
        for act, dur, nf in zip(acts, act_durs, act_frames):
            n_chunks = 3 if act["id"] == "act3_s3_turntable" else (2 if act["id"] == "act2_s2_wipe" else 1)
            chunk = int(math.ceil(nf / n_chunks))
            for c in range(n_chunks):
                sf = c * chunk
                ef = min(nf, (c + 1) * chunk)
                if sf >= ef:
                    continue
                jobs.append({
                    "act_id": act["id"],
                    "start_f": sf,
                    "end_f": ef,
                    "act_dur": dur,
                    "act_t0": t_cursor,
                    "total_dur": total_dur,
                    "out_mp4": str(tmp / f"seg_{seg_id:02d}.mp4"),
                })
                seg_id += 1
            t_cursor += dur

        with mp.Pool(processes=min(8, len(jobs))) as pool:
            seg_files = pool.map(_encode_segment_worker, jobs)

        # 3. Concatenate video segments & audio parts cleanly into final 1080p MP4
        v_list = tmp / "vlist.txt"
        v_list.write_text("\n".join(f"file '{p}'" for p in seg_files) + "\n", encoding="utf-8")
        a_list = tmp / "alist.txt"
        a_list.write_text("\n".join(f"file '{p}'" for p in audio_parts) + "\n", encoding="utf-8")

        merged_v = tmp / "video_only.mp4"
        merged_a = tmp / "audio_only.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(v_list), "-c", "copy", str(merged_v)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(a_list), "-c", "copy", str(merged_a)], check=True)

        out_mp4 = SUB_DIR / "demo_2min.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(merged_v), "-i", str(merged_a),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(out_mp4),
        ], check=True)

    final_d = probe_duration(out_mp4)
    print(f"Generated {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB, {final_d:.2f}s) in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
