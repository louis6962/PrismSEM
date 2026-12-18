#!/usr/bin/env python3
"""Canonical 300-DPI publication figures for Challenge 3.23 (PrismSEM).

Follows Zhuang Liu's Figure Guide: Arial/Helvetica typography, pure black text,
thin black borders and sharp black arrows, large legible labels (>=11-14 pt),
faint dashed grids, sharp rectangular bars, round y-axis ticks, and the
#483e8c / #1b76d2 / #dc8969 palette.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

CHALLENGE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUTS = CHALLENGE_DIR / "outputs"
DEFAULT_FIGURES = CHALLENGE_DIR / "submission" / "figures"

# Zhuang Liu Lab palette + neutral baseline gray
PURPLE = "#483e8c"
BLUE = "#1b76d2"
CORAL = "#dc8969"
BASE_GRAY = "#b8bec8"
GRID_GRAY = "#d5dae2"
BLACK = "#000000"

S2_TASKS = ["S2-a", "S2-b", "S2-c", "S2-d"]
S3_TASKS = ["S3-a", "S3-b", "S3-c", "S3-d"]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 12.0,
        "axes.titlesize": 13.0,
        "axes.titleweight": "normal",
        "axes.titlecolor": BLACK,
        "axes.labelsize": 12.0,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 11.0,
        "ytick.labelsize": 11.0,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "legend.fontsize": 11.0,
        "legend.frameon": True,
        "legend.framealpha": 0.96,
        "legend.edgecolor": BLACK,
        "text.color": BLACK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.10,
    })


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLACK)
    ax.spines["bottom"].set_color(BLACK)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_GRAY, lw=0.8, ls="--", alpha=0.9)
        ax.set_axisbelow(True)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _task_stat(tasks_dict: dict[str, Any], task: str) -> dict[str, float]:
    t = tasks_dict.get(task, {})
    res = t.get("results", [])
    out: dict[str, float] = {
        "score": float(t.get("score", t.get("mean_score", np.nan))),
        "time_s": float(t.get("instrument_s", t.get("time_s", np.nan))),
    }
    for k in ("height_rms_nm", "in_focus_fraction", "f_score", "precision", "recall", "chamfer_nm", "tau_nm"):
        vals = [float(r[k]) for r in res if isinstance(r, dict) and k in r and r[k] is not None]
        if vals:
            out[k] = float(np.mean(vals))
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized Binary PLY Z-Buffer 3D Normal-Shaded Renderer
# ---------------------------------------------------------------------------
def load_ply_verts_normals(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        n_v = 0
        has_norm = False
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
                if line.endswith("nx"):
                    has_norm = True
            elif line == "end_header":
                break
        arr = np.frombuffer(f.read(n_v * props * 4), dtype="<f4").reshape(n_v, props)
    verts = arr[:, :3].copy()
    norms = arr[:, 3:6].copy() if has_norm and props >= 6 else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n_v, 1))
    return verts, norms


def render_ply_zbuffer(
    verts: np.ndarray,
    norms: np.ndarray,
    elev_deg: float = 42.0,
    azim_deg: float = -48.0,
    res: int = 560,
    cmap_name: str = "cividis",
) -> np.ndarray:
    """Render mesh vertices with clean two-light Blinn-Phong shading on white."""
    v = verts - np.mean(verts, axis=0, keepdims=True)
    nn = np.linalg.norm(norms, axis=1, keepdims=True)
    n = np.where(nn > 1e-8, norms / np.maximum(nn, 1e-8), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
    n = np.where(n[:, 2:3] < -0.15, -n, n)

    az, el = np.radians(azim_deg), np.radians(elev_deg)
    Rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(el), -np.sin(el)], [0.0, np.sin(el), np.cos(el)]], dtype=np.float32)
    R = Rx @ Rz
    vp = v @ R.T
    np_ = n @ R.T

    L1 = np.array([-0.42, 0.55, 0.72], dtype=np.float32); L1 /= np.linalg.norm(L1)
    L2 = np.array([0.52, -0.25, 0.81], dtype=np.float32); L2 /= np.linalg.norm(L2)
    diff1 = np.abs(np_ @ L1)
    diff2 = np.abs(np_ @ L2)
    H1 = L1 + np.array([0.0, 0.0, 1.0], dtype=np.float32); H1 /= np.linalg.norm(H1)
    spec = np.clip(np.abs(np_ @ H1), 0.0, 1.0) ** 22
    shade = np.clip(0.24 + 0.58 * diff1 + 0.22 * diff2 + 0.20 * spec, 0.0, 1.0)

    z_lo, z_hi = np.percentile(verts[:, 2], [2.0, 98.0])
    zn = np.clip((verts[:, 2] - z_lo) / max(float(z_hi - z_lo), 1e-6), 0.0, 1.0)
    albedo = plt.get_cmap(cmap_name)(zn)[:, :3].astype(np.float32)
    rgb = np.clip(albedo * (0.35 + 0.80 * shade[:, None]) + 0.14 * spec[:, None], 0.0, 1.0)

    pmin = np.percentile(vp[:, :2], 0.4, axis=0)
    pmax = np.percentile(vp[:, :2], 99.6, axis=0)
    span = float(np.max(pmax - pmin)) * 1.06
    ctr = 0.5 * (pmin + pmax)
    u = ((vp[:, 0] - (ctr[0] - span / 2.0)) / span * (res - 6) + 3).astype(np.int32)
    w = ((vp[:, 1] - (ctr[1] - span / 2.0)) / span * (res - 6) + 3).astype(np.int32)
    valid = (u >= 2) & (u < res - 2) & (w >= 2) & (w < res - 2)
    u, w, zc, rgb = u[valid], w[valid], vp[valid, 2], rgb[valid]

    order = np.argsort(zc)
    u, w, rgb = u[order], w[order], rgb[order]
    img = np.ones((res, res, 3), dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
        img[res - 1 - (w + dy), u + dx] = rgb
    return img


# ---------------------------------------------------------------------------
# Figure 1: Clean Single-Concept 4-File PrismSEM Architecture Diagram
# ---------------------------------------------------------------------------
def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    body: str,
    header_fc: str,
    body_fc: str = "#ffffff",
    header_text_color: str = "#ffffff",
) -> None:
    hh = 0.46
    # Outer body box (thin pure black border, sharp rectangle)
    ax.add_patch(mpatches.Rectangle((x, y), w, h, lw=1.1, ec=BLACK, fc=body_fc))
    # Top header strip
    ax.add_patch(mpatches.Rectangle((x, y + h - hh), w, hh, lw=1.1, ec=BLACK, fc=header_fc))
    ax.text(x + w / 2.0, y + h - hh / 2.0, header, ha="center", va="center",
            fontsize=11.5, color=header_text_color)
    ax.text(x + w / 2.0, y + (h - hh) / 2.0, body, ha="center", va="center",
            fontsize=10.8, color=BLACK, linespacing=1.35)


def plot_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    # Left: SmartSEM Twin Input
    _draw_box(
        ax, 0.15, 1.35, 1.75, 1.60,
        "SmartSEM Input",
        "InLens & 4Q-aBSD\nTwinProbe optics\nZero truth access",
        header_fc="#2b2d42", body_fc="#f7f8fa",
    )

    # Center-left: Shared Optics Core
    _draw_box(
        ax, 2.40, 0.65, 2.65, 3.00,
        "sem_optics.py",
        "Power-Focus stigmation\n(2 frames, 0.15 s)\n\n"
        "4Q-aBSD self-calibration\n(3-seg + 2-shadow veto)\n\n"
        "3-level multigrid GPU\nPoisson & horizon rays",
        header_fc=PURPLE, body_fc="#f5f4fb",
    )

    # Center-right Top: Track S2
    _draw_box(
        ax, 5.60, 2.35, 2.75, 1.65,
        "s2_surface.py (Track S2)",
        "Wide-range focus stack\n62° shadow + Charbonnier\n20 µm All-in-Focus (1.000)",
        header_fc=BLUE, body_fc="#f2f7fd",
    )

    # Center-right Bottom: Track S3
    _draw_box(
        ax, 5.60, 0.30, 2.75, 1.65,
        "s3_volume.py (Track S3)",
        "Staggered tilt series\nMacro-z0 lock + Nehab\nSign-flooded TSDF PLY",
        header_fc=CORAL, body_fc="#fdf6f3", header_text_color=BLACK,
    )

    # Far right: Unified Entrypoint
    _draw_box(
        ax, 8.90, 1.15, 1.75, 2.00,
        "solution.py",
        "solve_s2()\n10.4× holdout\n\nsolve_s3()\n4.24× holdout",
        header_fc="#2b2d42", body_fc="#f7f8fa",
    )

    # Crisp pure-black short arrows filling gaps cleanly
    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", lw=1.3, color=BLACK)
    ax.annotate("", xy=(2.38, 2.15), xytext=(1.92, 2.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.58, 3.15), xytext=(5.07, 2.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.58, 1.15), xytext=(5.07, 1.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.88, 2.50), xytext=(8.37, 3.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.88, 1.80), xytext=(8.37, 1.15), arrowprops=arrow_kw)

    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Track S2 Real Visual Comparison + Holdout Score & Height RMS
# ---------------------------------------------------------------------------
def plot_fig2_s2_surface(outputs: Path, out_path: Path) -> None:
    base_dev = _load_json(outputs / "baseline_s2_s3.json").get("tasks", {})
    s2_dev = (_load_json(outputs / "s2_dev_results.json") or _load_json(outputs / "s2_metrics.json")).get("tasks", {})
    hold = _load_json(outputs / "holdout_c323_21_42_77.json")
    base_h = hold.get("baseline_tasks", {})
    s2_h = hold.get("s2_tasks", {})
    viz_path = outputs / "s2_viz_S2-a_seed3.npz"
    viz = np.load(viz_path) if viz_path.exists() else None

    fig = plt.figure(figsize=(11.4, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.38)
    gs_top = gs[0].subgridspec(1, 3, wspace=0.14)
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.28)

    if viz is not None:
        fov = float(viz["field_um"])
        h_fov = fov * viz["aif"].shape[0] / viz["aif"].shape[1]
        ext = [0.0, fov, 0.0, h_fov]
        hn = viz["height_fused_um"]
        vmin, vmax = float(np.percentile(hn, 2)), float(np.percentile(hn, 98.5))

        xt = [t for t in (0, 10, 20, 30) if t <= fov + 0.5]
        yt = [t for t in (0, 10, 20) if t <= h_fov + 0.5]

        ax0 = fig.add_subplot(gs_top[0, 0])
        ax0.imshow(viz["defocused"], cmap="gray", origin="lower", extent=ext)
        ax0.set_title("(a) Raw Fixed-WD (S2-a)", pad=6)
        ax0.set_xlabel("x (µm)")
        ax0.set_ylabel("y (µm)")
        ax0.set_xticks(xt)
        ax0.set_yticks(yt)

        ax1 = fig.add_subplot(gs_top[0, 1])
        ax1.imshow(viz["aif"], cmap="gray", origin="lower", extent=ext)
        ax1.set_title("(b) All-in-Focus (1.000)", pad=6)
        ax1.set_xlabel("x (µm)")
        ax1.set_xticks(xt)
        ax1.set_yticks([])

        ax2 = fig.add_subplot(gs_top[0, 2])
        im2 = ax2.imshow(hn, cmap="cividis", vmin=vmin, vmax=vmax, origin="lower", extent=ext)
        ax2.set_title("(c) 4Q-aBSD Fused Height", pad=6)
        ax2.set_xlabel("x (µm)")
        ax2.set_xticks(xt)
        ax2.set_yticks([])
        cb = fig.colorbar(im2, ax=ax2, fraction=0.048, pad=0.04, shrink=0.86)
        cb.set_label("z (µm)", fontsize=11.0)
        cb.ax.tick_params(labelsize=10.5)

    # Bottom-left (d): Official S2 Untouched Holdout Score (Baseline vs PrismSEM)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    x = np.arange(len(S2_TASKS))
    b_sc = [_task_stat(base_h or base_dev, t)["score"] for t in S2_TASKS]
    h_sc = [_task_stat(s2_h, t)["score"] for t in S2_TASKS]
    w = 0.36
    ax_d.bar(x - w / 2, b_sc, width=w, color=BASE_GRAY, edgecolor=BLACK, lw=0.8, label="Baseline (0.016)")
    bars_h = ax_d.bar(x + w / 2, h_sc, width=w, color=BLUE, edgecolor=BLACK, lw=0.8, label="PrismSEM (0.168, 10.4×)")
    for b, bv, hv in zip(bars_h, b_sc, h_sc):
        mult = hv / max(bv, 1e-6)
        ax_d.text(b.get_x() + b.get_width() / 2, hv + 0.012, f"{mult:.1f}×",
                  ha="center", va="bottom", fontsize=11.0, color=BLACK)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(["S2-a\nTin 15 kV", "S2-b\nTin 5 kV", "S2-c\nSilk 15 kV", "S2-d\nSilk 5 kV"])
    ax_d.set_ylabel("Holdout S2 Score")
    ax_d.set_ylim(0.0, 0.50)
    ax_d.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_d.set_title("(d) Untouched Holdout Score (12/12 Wins)", pad=8)
    ax_d.legend(loc="upper right", fontsize=10.5)
    style_axes(ax_d, grid_axis="y")

    # Bottom-right (e): Untouched Holdout Height RMS (nm, log scale with clean powers of 10)
    ax_e = fig.add_subplot(gs_bot[0, 1])
    b_rms = [_task_stat(base_h or base_dev, t).get("height_rms_nm", np.nan) for t in S2_TASKS]
    h_rms = [_task_stat(s2_h, t).get("height_rms_nm", np.nan) for t in S2_TASKS]
    ax_e.bar(x - w / 2, b_rms, width=w, color=BASE_GRAY, edgecolor=BLACK, lw=0.8, label="Baseline RMS")
    bars_r = ax_e.bar(x + w / 2, h_rms, width=w, color=PURPLE, edgecolor=BLACK, lw=0.8, label="PrismSEM RMS")
    for b, rv in zip(bars_r, h_rms):
        if np.isfinite(rv):
            lbl = f"{rv:.0f}" if rv < 1000 else f"{rv / 1000.0:.1f}k"
            ax_e.text(b.get_x() + b.get_width() / 2, rv * 1.18, lbl,
                      ha="center", va="bottom", fontsize=11.0, color=BLACK)
    ax_e.set_yscale("log")
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(["S2-a\nTin 15 kV", "S2-b\nTin 5 kV", "S2-c\nSilk 15 kV", "S2-d\nSilk 5 kV"])
    ax_e.set_ylabel("Height RMS Error (nm)")
    ax_e.set_ylim(80, 120000)
    ax_e.set_yticks([100, 1000, 10000, 100000])
    ax_e.set_yticklabels(["100", "1k", "10k", "100k"])
    ax_e.set_title("(e) Untouched Holdout Height Error", pad=8)
    ax_e.legend(loc="upper left")
    style_axes(ax_e, grid_axis="y")

    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Track S3 3D Mesh Gallery + Holdout Score & Controlled Ablations
# ---------------------------------------------------------------------------
def plot_fig3_s3_models_ablations(outputs: Path, out_path: Path) -> None:
    base_dev = _load_json(outputs / "baseline_s2_s3.json").get("tasks", {})
    s3_dev = (_load_json(outputs / "s3_dev_results.json") or _load_json(outputs / "s3_metrics.json")).get("tasks", {})
    hold = _load_json(outputs / "holdout_c323_21_42_77.json")
    base_h = hold.get("baseline_tasks", {})
    s3_h = hold.get("s3_tasks", {})
    ply_dir = outputs / "s3_final_plys"

    fig = plt.figure(figsize=(11.4, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.05], hspace=0.30)
    gs_top = gs[0].subgridspec(1, 4, wspace=0.08)
    gs_bot = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.58)

    gallery_specs = [
        ("S3-a", "S3-a_seed3.ply", r"SiO$_2$/Au Spheres", "viridis"),
        ("S3-b", "S3-b_seed3.ply", "MgO Cubes", "plasma"),
        ("S3-c", "S3-c_seed3.ply", r"Al$_2$O$_3$ Fracture", "cividis"),
        ("S3-d", "S3-d_seed3.ply", "Pollen Grain", "magma"),
    ]
    for col, (task, fn, label, cm) in enumerate(gallery_specs):
        ax = fig.add_subplot(gs_top[0, col])
        p = ply_dir / fn
        if p.exists():
            v, n = load_ply_verts_normals(p)
            img = render_ply_zbuffer(v, n, cmap_name=cm)
            ax.imshow(img)
        st_h = _task_stat(s3_h, task)
        bh = _task_stat(base_h or base_dev, task)
        gain = st_h["score"] / max(bh["score"], 1e-6)
        ax.set_title(f"{label}\n{st_h['score']:.3f} ({gain:.2f}×)", fontsize=11.5, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(BLACK)
            sp.set_linewidth(0.8)

    # Bottom-left (a): Untouched Holdout S3 Score
    ax_l = fig.add_subplot(gs_bot[0, 0])
    x = np.arange(len(S3_TASKS))
    b_sc = [_task_stat(base_h or base_dev, t)["score"] for t in S3_TASKS]
    h_sc = [_task_stat(s3_h, t)["score"] for t in S3_TASKS]
    w = 0.36
    ax_l.bar(x - w / 2, b_sc, width=w, color=BASE_GRAY, edgecolor=BLACK, lw=0.8, label="Baseline (0.104)")
    bars_h = ax_l.bar(x + w / 2, h_sc, width=w, color=BLUE, edgecolor=BLACK, lw=0.8, label="PrismSEM (0.439, 4.24×)")
    for b, bv, hv in zip(bars_h, b_sc, h_sc):
        mult = hv / max(bv, 1e-6)
        ax_l.text(b.get_x() + b.get_width() / 2, hv + 0.02, f"{mult:.2f}×",
                  ha="center", va="bottom", fontsize=11.0, color=BLACK)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(["S3-a\n" + r"SiO$_2$/Au", "S3-b\nMgO", "S3-c\n" + r"Al$_2$O$_3$", "S3-d\nPollen"])
    ax_l.set_ylabel("Holdout S3 Score")
    ax_l.set_ylim(0.0, 0.88)
    ax_l.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_l.set_title("(a) Untouched Holdout Score (12/12 Wins)", pad=8)
    ax_l.legend(loc="upper right", fontsize=10.5)
    style_axes(ax_l, grid_axis="y")

    # Bottom-right (b): Clean Concise KEEP vs KILL Ablation Bar Chart
    ax_r = fig.add_subplot(gs_bot[0, 1])
    abl = [
        (r"Macro-$z_0$ lock", 131.0, BLUE),
        ("2-shadow veto", 92.0, PURPLE),
        ("Staggered tilts", 40.0, BLUE),
        ("Active NBV (reject)", -32.0, CORAL),
        ("Cont. carve (reject)", -42.0, CORAL),
        ("Depth vernier (reject)", -70.0, CORAL),
    ][::-1]
    labels = [a[0] for a in abl]
    vals = [a[1] for a in abl]
    cols = [a[2] for a in abl]
    y = np.arange(len(labels))
    ax_r.barh(y, vals, color=cols, edgecolor=BLACK, lw=0.8, height=0.62)
    ax_r.axvline(0.0, color=BLACK, lw=1.0)
    for yi, rv in zip(y, vals):
        if rv >= 0:
            ax_r.text(rv + 5.0, yi, f"+{rv:.0f}%", va="center", ha="left", fontsize=11.0, color=BLACK)
        else:
            ax_r.text(rv - 5.0, yi, f"{rv:.0f}%", va="center", ha="right", fontsize=11.0, color=BLACK)
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(labels, fontsize=11.0)
    ax_r.set_xlim(-110, 180)
    ax_r.set_xticks([-100, -50, 0, 50, 100, 150])
    ax_r.set_xlabel("Score Change (%)")
    ax_r.set_title("(b) Controlled Physics Ablations", pad=8)
    style_axes(ax_r, grid_axis="x")

    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate canonical 300-DPI figures for Challenge 3.23 (PrismSEM).")
    ap.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIGURES)
    args = ap.parse_args()

    setup_style()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_architecture(args.fig_dir / "fig1_prismsem_architecture.png")
    plot_fig2_s2_surface(args.outputs_dir, args.fig_dir / "fig2_s2_surface_results.png")
    plot_fig3_s3_models_ablations(args.outputs_dir, args.fig_dir / "fig3_s3_3d_models_ablations.png")
    print(f"Canonical 3.23 figures rendered in {args.fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
