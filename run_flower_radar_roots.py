#!/usr/bin/env python3
"""
TSCS GAF - Flower-Montage Root Recruitment Radar Plots
=======================================================
Generates polar radar plots arranged in the 7-electrode flower montage:
  - One figure per (subject, polarity) -> Cathodic (-) and Anodic (+) for every subject.
  - Each electrode circle has spinal roots arranged symmetrically around the perimeter:
      Top = rostral (C3 -> C8/T1 toward bottom), Right half = Right roots (R), Left half = Left roots (L).
  - Radial axis = fraction of fibres recruited in each root (0% at center -> 100% at outer dashed ring),
    with concentric guide rings at 10%, 50%, 80%, and 100%.
  - Overlapping polygons show the recruitment envelope at discrete current steps.

VERSIONS (all generated in one run; v1-v3 are unchanged from before)
  v1 : original radar, root labels (C3_D, C3_V, ...), one crimson polygon per current step.
  v2 : same radar, but dorsal (D) and ventral (V) roots are coloured differently (crimson vs hue-shifted).
  v3 : v2 colouring, with root labels replaced by arm-muscle labels (BB, TBlg, FCR, ED, FD, The).
  v4 : muscle labels (BB..The), single coral-to-blush palette (no D/V colour split), fixed at
       60, 70, 80, 90, 100 mA matching the reference figure.
"""
import argparse
import colorsys
import glob
import os
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

# ============================================================ CONFIG
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()

OUT_DIR = HERE / "gaf_analysis_output"
FRAMES_DIR = OUT_DIR / "radar_frames"


def static_dir(version, dark):
    """v1 keeps its historical folder names; v2/v3/v4 get a version suffix."""
    base = "radar_plots" if version == "v1" else f"radar_plots_{version}"
    return OUT_DIR / (base + ("_dark" if dark else ""))


CATH, ANO = "Cathode (-)", "Anode (+)"

ELEC_POS = {
    "E1": (0.0,  1.05),
    "E2": (0.0,  0.00),
    "E3": (0.0, -1.05),
    "E4": (-1.18,  0.52),
    "E5": (-1.18, -0.52),
    "E6": ( 1.18,  0.52),
    "E7": ( 1.18, -0.52),
}

MA_PER_THR_PROXY = None
CALIBRATION_LEVEL = 80
CALIBRATION_ANCHORS_MA = {
    ("01", "E1", CATH): 49.5,
    ("01", "E1", ANO): 34.0,
    ("01", "E2", CATH): 117.0,
}

ROOT_DV_MODE = "both"
V_HUE_SHIFT_DEG = -30.0

MUSCLE_ORDER = ["BB", "TBlg", "FCR", "ED", "FD", "The"]
MUSCLE_FULLNAMES = {
    "BB": "biceps brachii", "TBlg": "triceps brachii (long head)", "FCR": "flexor carpi radialis",
    "ED": "extensor digitorum", "FD": "flexor digitorum", "The": "thenar (hand)",
}
SEG_TO_MUSCLE = {}

# Fixed 60..100 mA steps and exact coral-to-blush colors sampled from the v4 reference image
V4_MA_STEPS = np.array([60.0, 70.0, 80.0, 90.0, 100.0])
V4_HEX_PALETTE = [
    "#d45d66",  # 60 mA (deep coral-rose)
    "#e07b82",  # 70 mA
    "#eb999f",  # 80 mA
    "#f3b7bc",  # 90 mA
    "#f9d5d8",  # 100 mA (pale blush pink)
]

# version -> configuration
VERSIONS = {
    "v1": dict(dv_colors=False, label_mode="root",   palette_mode="crimson", ma_steps=None),
    "v2": dict(dv_colors=True,  label_mode="root",   palette_mode="crimson", ma_steps=None),
    "v3": dict(dv_colors=True,  label_mode="muscle", palette_mode="crimson", ma_steps=None),
    "v4": dict(dv_colors=False, label_mode="muscle", palette_mode="v4_coral", ma_steps=V4_MA_STEPS),
}

AXON_RE = r"^(?P<root>[A-Z]+\d+_[DV][LR])(?:_rlet_(?P<rlet>\d+))?(?:_fibers_(?P<fid>\d+))?"
KEEP_COLS = {"Axon", "AF", "Diameter"}
BR = str.maketrans("[]", "  ")


# ============================================================ PARSING / LOADING
def read_gaf_csv(path):
    for sep in (",", "\t"):
        d = pd.read_csv(path, sep=sep, usecols=lambda c: c in KEEP_COLS)
        if "Axon" in d.columns and "AF" in d.columns:
            return d
    raise ValueError(f"Could not find 'Axon' and 'AF' columns in {path}")


def parse_af_minmax(s):
    if not isinstance(s, str):
        return np.nan, np.nan
    arr = np.fromstring(s.translate(BR), sep=" ")
    if arr.size == 0:
        return np.nan, np.nan
    return float(arr.max()), float(arr.min())


def parse_one(job):
    path, sub, elec = job
    d = read_gaf_csv(path)
    ext = d["Axon"].str.extract(AXON_RE)
    res = np.array([parse_af_minmax(s) for s in d["AF"].values], dtype=float)
    out = pd.DataFrame({
        "sub": sub,
        "elec": elec,
        "root": ext["root"].values,
        "af_max": res[:, 0],
        "af_min": res[:, 1],
    }).dropna(subset=["root", "af_max", "af_min"]).copy()
    out["seg"] = out["root"].str.split("_").str[0]
    dvlr = out["root"].str.split("_").str[1]
    out["DV"], out["side"] = dvlr.str[0], dvlr.str[1]
    return out


def discover(base):
    jobs = []
    for sd in sorted(glob.glob(str(Path(base) / "TSCS_sub*"))):
        sub = Path(sd).name.replace("TSCS_sub", "")
        for p in sorted(glob.glob(os.path.join(sd, "Results", "GAF", "GAF_E*_typical_test_pulse.csv"))):
            jobs.append((p, sub, Path(p).name.split("_")[1]))
    return jobs


def load_fibers(base, workers=4):
    cache = OUT_DIR / "cache_fibers.pkl"
    if cache.exists():
        print(f"Loading cached fibre table from {cache} ...", flush=True)
        return pickle.load(open(cache, "rb"))
    jobs = discover(base)
    if not jobs:
        raise FileNotFoundError(f"No GAF_E*_typical_test_pulse.csv found under {base}/TSCS_sub*/Results/GAF/")
    print(f"Parsing {len(jobs)} GAF files from {base} ...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(parse_one, jobs))
    else:
        parts = [parse_one(j) for j in jobs]
    fib = pd.concat(parts, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pickle.dump(fib, open(cache, "wb"))
    return fib


def calibrate_ma_scale(fib):
    if MA_PER_THR_PROXY is not None:
        return float(MA_PER_THR_PROXY)
    if not CALIBRATION_ANCHORS_MA:
        return 1.0

    ratios = []
    for (sub_a, elec_a, pol_a), ma_val in CALIBRATION_ANCHORS_MA.items():
        sub_norm = str(sub_a).lstrip("0") or "0"
        sub_mask = fib["sub"].astype(str).str.lstrip("0").replace("", "0") == sub_norm
        g = fib[sub_mask & (fib["elec"] == elec_a)]
        if g.empty:
            continue
        peak = np.clip(g["af_max"].values, 0, None) if pol_a == CATH else np.clip(-g["af_min"].values, 0, None)
        thr = np.where(peak > 0, 1.0 / np.where(peak > 0, peak, 1.0), np.inf)
        g_thr = pd.DataFrame({"root": g["root"].values, "thr": thr})
        root_q = []
        for _, rg in g_thr.groupby("root"):
            t = np.sort(rg["thr"].values)
            n = len(t)
            idx = min(max(int(np.ceil(CALIBRATION_LEVEL / 100.0 * n)) - 1, 0), n - 1)
            root_q.append(t[idx])
        min_thr = float(np.min(root_q))
        if np.isfinite(min_thr) and min_thr > 0:
            ratios.append(float(ma_val) / min_thr)

    scale = float(np.median(ratios)) if ratios else 1.0
    print(f"Calibrated scale: {scale:.4f} mA / (1/AF)", flush=True)
    return scale


# ============================================================ RADAR GEOMETRY & PLOTTING
def seg_sort_key(seg):
    order = {"C": 0, "T": 1, "L": 2, "S": 3}
    m = re.match(r"^([A-Z]+)(\d+)$", str(seg))
    if not m:
        return (9, 99, str(seg))
    return (order.get(m[1], 8), int(m[2]), str(seg))


def build_ordered_roots(fib, dv_mode="both"):
    sub_fib = fib.copy()
    if dv_mode in ("D", "V"):
        sub_fib = sub_fib[sub_fib["DV"] == dv_mode]

    dv_order = {"D": 0, "V": 1}
    seg_dvs = sorted(
        {(r["seg"], r["DV"]) for _, r in sub_fib[["seg", "DV"]].drop_duplicates().iterrows()},
        key=lambda x: (seg_sort_key(x[0]), dv_order.get(x[1], 2)),
    )

    right_roots = [f"{seg}_{dv}R" for seg, dv in seg_dvs]
    left_roots_rev = [f"{seg}_{dv}L" for seg, dv in reversed(seg_dvs)]

    existing = set(sub_fib["root"].unique())
    right_roots = [r for r in right_roots if r in existing]
    left_roots_rev = [r for r in left_roots_rev if r in existing]

    ordered = right_roots + left_roots_rev
    n = len(ordered)
    if n == 0:
        raise ValueError("No roots found matching ROOT_DV_MODE.")

    step = 2.0 * np.pi / n
    angles = np.array([0.5 * step + i * step for i in range(n)])
    return ordered, angles


def compute_recruitment_curves(fib, ma_scale, ma_steps):
    pc = np.clip(fib["af_max"].values, 0, None)
    pa = np.clip(-fib["af_min"].values, 0, None)
    thr_c = np.where(pc > 0, (1.0 / np.where(pc > 0, pc, 1.0)) * ma_scale, np.inf)
    thr_a = np.where(pa > 0, (1.0 / np.where(pa > 0, pa, 1.0)) * ma_scale, np.inf)

    df = pd.DataFrame({
        "sub": fib["sub"].values,
        "elec": fib["elec"].values,
        "root": fib["root"].values,
        "thr_C": thr_c,
        "thr_A": thr_a,
    })

    rec_map = {}
    has_data = set()
    for (sub, elec, root), g in df.groupby(["sub", "elec", "root"], sort=False):
        tc = g["thr_C"].values
        ta = g["thr_A"].values
        has_data.add((sub, elec, CATH, root))
        has_data.add((sub, elec, ANO, root))
        rec_map[(sub, elec, CATH, root)] = np.array([(tc <= I).mean() for I in ma_steps], dtype=float)
        rec_map[(sub, elec, ANO, root)] = np.array([(ta <= I).mean() for I in ma_steps], dtype=float)
    return rec_map, has_data


def make_crimson_palette(n_steps, dark_mode=True, alpha=0.42, hue_shift_deg=0.0):
    c_start = np.array([225, 29, 45]) / 255.0 if dark_mode else np.array([220, 38, 38]) / 255.0
    c_end = np.array([72, 14, 22]) / 255.0 if dark_mode else np.array([105, 16, 26]) / 255.0
    cols = []
    for i in range(n_steps):
        t = i / max(n_steps - 1, 1)
        rgb = (1.0 - t) * c_start + t * c_end
        if hue_shift_deg:
            h, s, v = colorsys.rgb_to_hsv(*[float(c) for c in rgb])
            rgb = np.array(colorsys.hsv_to_rgb((h + hue_shift_deg / 360.0) % 1.0, s, v))
        cols.append((*rgb, alpha))
    return cols


def make_v4_palette(n_steps, alpha=1.0):
    """Coral-to-blush gradient matching the v4 reference legend (60 mA -> 100 mA)."""
    anchors = np.array([matplotlib.colors.to_rgb(hx) for hx in V4_HEX_PALETTE])
    if n_steps == len(anchors):
        rgbs = anchors
    else:
        src_t = np.linspace(0.0, 1.0, len(anchors))
        dst_t = np.linspace(0.0, 1.0, n_steps)
        rgbs = np.column_stack([np.interp(dst_t, src_t, anchors[:, c]) for c in range(3)])
    return [(*rgb, alpha) for rgb in rgbs]


# ---------------------------------------------------------------- v2 helpers: per-root colouring
def root_dv(root_name):
    return root_name.split("_")[1][0]


def root_kites(angles, radii):
    n = len(radii)
    x, y = radii * np.cos(angles), radii * np.sin(angles)
    kites = []
    for i in range(n):
        ip, inx = (i - 1) % n, (i + 1) % n
        vx = np.array([0.0, 0.5 * (x[ip] + x[i]), x[i], 0.5 * (x[i] + x[inx])])
        vy = np.array([0.0, 0.5 * (y[ip] + y[i]), y[i], 0.5 * (y[i] + y[inx])])
        th, r = np.arctan2(vy, vx), np.hypot(vx, vy)
        th[0] = angles[i]
        kites.append((th, r))
    return kites


# ---------------------------------------------------------------- v3/v4 helpers: root -> muscle labels
def muscle_label_groups(ordered_roots, angles):
    segs = sorted({r.split("_")[0] for r in ordered_roots}, key=seg_sort_key)
    n_seg, n_mus = len(segs), len(MUSCLE_ORDER)
    seg2mus = {}
    for k, s in enumerate(segs):
        seg2mus[s] = SEG_TO_MUSCLE.get(s) or MUSCLE_ORDER[min(int(k * n_mus / n_seg), n_mus - 1)]

    groups = []
    for ang, r in zip(angles, ordered_roots):
        mus, side = seg2mus[r.split("_")[0]], r[-1]
        if groups and groups[-1][0] == mus and groups[-1][1] == side:
            groups[-1][2].append(ang)
        else:
            groups.append([mus, side, [ang]])
    return [(float(np.mean(a)), m) for m, _, a in groups]


def plot_subject_polarity_radar(
    sub, pol, elecs, ordered_roots, angles, rec_map, has_data, ma_steps, dark_mode=True,
    version="v1", v_hue_shift=V_HUE_SHIFT_DEG, frame_idx=None, frame_mode="single"
):
    cfg = VERSIONS[version]
    dv_colors = cfg["dv_colors"]
    label_mode = cfg["label_mode"]
    is_v4 = cfg["palette_mode"] == "v4_coral"
    is_frame = frame_idx is not None

    fg = "#f8fafc" if dark_mode else "#0f172a"
    grid_col = "#94a3b8" if dark_mode else "#64748b"
    ring_col = "#cbd5e1" if dark_mode else "#475569"
    muted_col = "#94a3b8" if dark_mode else "#64748b"

    fig = plt.figure(figsize=(13.5, 13.5))
    fig.patch.set_alpha(0.0)

    ax_size = 0.235
    x_vals = [p[0] for p in ELEC_POS.values()]
    y_vals = [p[1] for p in ELEC_POS.values()]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)

    def to_fig_xy(ex, ey):
        nx = (ex - x_min) / max(x_max - x_min, 1e-6)
        ny = (ey - y_min) / max(y_max - y_min, 1e-6)
        cx = 0.19 + nx * 0.56
        cy = 0.15 + ny * 0.66
        return cx, cy

    if is_v4:
        # Opaque stepped layers so 60 mA sits cleanly over 70..100 mA with no bleed-through
        palette = make_v4_palette(len(ma_steps), alpha=1.0)
        palette_v = palette
    else:
        fill_alpha = 0.62 if (is_frame and frame_mode == "single") else 0.42
        palette = make_crimson_palette(len(ma_steps), dark_mode=dark_mode, alpha=fill_alpha)
        palette_v = make_crimson_palette(
            len(ma_steps), dark_mode=dark_mode, alpha=fill_alpha, hue_shift_deg=v_hue_shift
        )

    angles_closed = np.append(angles, angles[0])
    root_pal = [palette_v if root_dv(r) == "V" else palette for r in ordered_roots]

    if label_mode == "muscle":
        perimeter_labels = [(a, m) for a, m in muscle_label_groups(ordered_roots, angles)]
        label_fs, label_fw = 9.4, "bold"
    else:
        perimeter_labels = [
            (a, r[:-1] if ROOT_DV_MODE == "both" else r.split("_")[0]) for a, r in zip(angles, ordered_roots)
        ]
        label_fs, label_fw = 7.2, "medium"

    if not is_frame:
        layer_order = list(range(len(ma_steps) - 1, -1, -1))
    elif frame_mode == "cumulative":
        layer_order = list(range(frame_idx, -1, -1))
    else:
        layer_order = [frame_idx]

    guide_rings = [0.10, 0.50, 0.80]
    outer_ring = 1.00

    # In v4, draw polygons underneath the grid/rings (zorder=1.5) so spokes & rings stay crisp over the opaque fills
    poly_z_base = 1.5 if is_v4 else 3.0
    grid_z = 2.5 if is_v4 else 1.0
    ring_z = 2.6 if is_v4 else 2.0

    for elec in elecs:
        if elec not in ELEC_POS:
            continue
        cx, cy = to_fig_xy(*ELEC_POS[elec])
        ax = fig.add_axes([cx - ax_size / 2, cy - ax_size / 2, ax_size, ax_size], polar=True)
        ax.set_facecolor("none")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1.04)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines["polar"].set_visible(False)
        ax.grid(False)

        for ang in angles:
            ax.plot([ang, ang], [0, outer_ring], color=grid_col, lw=0.65, alpha=0.55, zorder=grid_z)

        theta_ring = np.linspace(0, 2 * np.pi, 360)
        for r_ring in guide_rings:
            ax.plot(theta_ring, np.full_like(theta_ring, r_ring), color=ring_col, lw=0.75, alpha=0.75, zorder=ring_z)
        ax.plot(
            theta_ring, np.full_like(theta_ring, outer_ring),
            color=ring_col, lw=1.05, ls=(0, (3, 3)), alpha=0.9, zorder=ring_z
        )

        for idx_i in layer_order:
            radii = np.array([
                rec_map.get((sub, elec, pol, r), np.zeros(len(ma_steps)))[idx_i]
                for r in ordered_roots
            ], dtype=float)
            z = poly_z_base + (len(ma_steps) - idx_i) * 0.05
            ci = 0 if (is_frame and frame_mode == "single") else idx_i
            if not dv_colors:
                radii_closed = np.append(radii, radii[0])
                ax.fill(angles_closed, radii_closed, color=palette[ci], zorder=z)
                if not is_v4:
                    ax.plot(angles_closed, radii_closed, color=palette[ci][:3], lw=0.7, alpha=0.65, zorder=z)
            else:
                for (th, rr), pal in zip(root_kites(angles, radii), root_pal):
                    col = pal[ci]
                    ax.fill(th, rr, facecolor=col, edgecolor=col, linewidth=0.3, zorder=z)
                    ax.plot(th[1:], rr[1:], color=col[:3], lw=0.7, alpha=0.65, zorder=z)

        for ang, r_name in zip(angles, ordered_roots):
            if (sub, elec, pol, r_name) not in has_data:
                ax.scatter([ang], [0.5], marker="x", s=16, color=muted_col, linewidths=0.8, zorder=6)

        for ang, disp in perimeter_labels:
            deg = np.degrees(ang) % 360
            if 10 < deg < 170:
                ha = "left"
            elif 190 < deg < 350:
                ha = "right"
            else:
                ha = "center"
            if deg < 65 or deg > 295:
                va = "bottom"
            elif 115 < deg < 245:
                va = "top"
            else:
                va = "center"
            ax.text(ang, 1.13, disp, ha=ha, va=va, fontsize=label_fs, color=fg, fontweight=label_fw)

        ax.text(np.deg2rad(270), 1.48, "L", ha="center", va="center", fontsize=8.5, fontweight="bold", color=fg)
        ax.text(np.deg2rad(90),  1.48, "R", ha="center", va="center", fontsize=8.5, fontweight="bold", color=fg)
        ax.text(0.0, 1.46, elec, ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=fg)

    if "E2" in ELEC_POS and not is_v4:
        cx2, cy2 = to_fig_xy(*ELEC_POS["E2"])
        ax_e2 = fig.add_axes([cx2 - ax_size / 2, cy2 - ax_size / 2, ax_size, ax_size], polar=True)
        ax_e2.set_facecolor("none")
        ax_e2.set_theta_zero_location("N")
        ax_e2.set_theta_direction(-1)
        ax_e2.set_ylim(0, 1.04)
        ax_e2.axis("off")
        for r_ring in guide_rings:
            ax_e2.text(np.deg2rad(180), r_ring, f"{int(r_ring*100)}%", ha="center", va="center",
                       fontsize=5.8, color=muted_col, alpha=0.9)

    # ---- Legend (top right)
    mid = 0 if (is_frame and frame_mode == "single") else len(ma_steps) // 2
    extra_handles = []
    if dv_colors:
        extra_handles += [
            Patch(facecolor=palette[mid][:3], edgecolor=palette[mid][:3], alpha=0.88, label="dorsal roots (D)"),
            Patch(facecolor=palette_v[mid][:3], edgecolor=palette_v[mid][:3], alpha=0.88, label="ventral roots (V)"),
        ]
    extra_handles.append(
        Line2D([0], [0], marker="x", color="none", markeredgecolor=muted_col, markersize=5, label="no data")
    )
    if not is_v4:
        extra_handles.append(
            Line2D([0], [0], color=ring_col, lw=0.8, label="rings: 10%, 50%, 80% | dashed: 100%")
        )

    if is_frame:
        fig.text(0.97, 0.965, f"{ma_steps[frame_idx]:.0f} mA", ha="right", va="top",
                 fontsize=26, fontweight="bold", color=fg)
        leg_handles, leg_anchor = extra_handles, (0.97, 0.905)
    else:
        patch_alpha = 1.0 if is_v4 else 0.88
        grad = [
            Patch(facecolor=palette[i][:3], edgecolor=palette[i][:3], alpha=patch_alpha, label=f"{int(round(ma))} mA")
            for i, ma in enumerate(ma_steps)
        ]
        leg_handles, leg_anchor = grad + extra_handles, (0.97, 0.96)
    leg = fig.legend(
        handles=leg_handles,
        loc="upper right",
        bbox_to_anchor=leg_anchor,
        frameon=False,
        fontsize=8.5,
        handlelength=1.8,
        handleheight=1.35,
        labelspacing=0.45,
    )
    for txt in leg.get_texts():
        txt.set_color(fg)

    # Subtle suptitle in top-left (omitted on v4 to match clean reference figure; remove `if not is_v4:` if desired)
    if not is_v4:
        subtitle = {
            "v1": "Root Recruitment Radar (Top: rostral -> Bottom: caudal | L / R)",
            "v2": "Root Recruitment Radar - D vs V roots\n(top: rostral -> bottom: caudal)",
            "v3": f"Root Recruitment Radar - arm muscles\n(top: {MUSCLE_ORDER[0]} -> bottom: {MUSCLE_ORDER[-1]})",
        }[version]
        fig.text(
            0.04, 0.96,
            f"Sub {sub}  |  {pol}\n{subtitle}",
            ha="left", va="top", fontsize=11.5, fontweight="bold", color=fg,
        )

    if label_mode == "muscle" and not is_v4:
        names = "  |  ".join(f"{m} = {MUSCLE_FULLNAMES.get(m, m)}" for m in MUSCLE_ORDER)
        fig.text(0.04, 0.0, f"Approximate segmental root -> muscle mapping.   {names}",
                 ha="left", va="top", fontsize=7.2, color=muted_col)
    return fig


# ============================================================ RENDER JOBS (parallel)
CTX = {}


def _init_worker(ctx):
    global CTX
    CTX = ctx


def render_job(job):
    c = CTX
    v = job["version"]
    is_frame = job["frame_idx"] is not None
    v_steps = VERSIONS[v]["ma_steps"]
    if is_frame:
        rmap, steps = c["rec_map_frames"], c["frame_steps"]
    elif v_steps is not None:
        rmap, steps = c["rec_map_by_version"][v], v_steps
    else:
        rmap, steps = c["rec_map"], c["ma_steps"]

    fig = plot_subject_polarity_radar(
        job["sub"], job["pol"], c["elecs"], c["ordered_roots"], c["angles"],
        rmap, c["has_data"], steps,
        dark_mode=job["dark"], version=v, v_hue_shift=c["v_hue_shift"],
        frame_idx=job["frame_idx"], frame_mode=c["frame_mode"],
    )
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if is_frame:
        fig.savefig(out, dpi=c["frame_dpi"], bbox_inches=Bbox.from_extents(*job["bbox"]), transparent=True)
    else:
        fig.savefig(out, dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return out.name


def frame_bbox(version, ctx, sub, pol):
    fig = plot_subject_polarity_radar(
        sub, pol, ctx["elecs"], ctx["ordered_roots"], ctx["angles"], ctx["rec_map_frames"], ctx["has_data"],
        ctx["frame_steps"], dark_mode=False, version=version, v_hue_shift=ctx["v_hue_shift"],
        frame_idx=len(ctx["frame_steps"]) - 1, frame_mode=ctx["frame_mode"],
    )
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close(fig)
    pad = 0.15
    return (bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("TSCS_DATA", str(Path.home() / "Desktop" / "TSCS" / "DATA")))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-ma", type=float, default=30.0, help="lowest current step in mA for v1-v3 (default: 30)")
    ap.add_argument("--max-ma", type=float, default=150.0, help="highest current step in mA for v1-v3 (default: 150)")
    ap.add_argument("--n-steps", type=int, default=7, help="number of amplitude steps for v1-v3 (default: 7)")
    ap.add_argument("--dv", choices=["both", "D", "V"], default=ROOT_DV_MODE,
                    help="which roots to place around each circle: both (D & V), D (dorsal only), or V (ventral only)")
    ap.add_argument("--versions", default="v1,v2,v3,v4", help="static plot versions to render (default: v1,v2,v3,v4)")
    ap.add_argument("--v-hue-shift", type=float, default=V_HUE_SHIFT_DEG,
                    help="hue rotation in degrees applied to ventral roots in v2/v3 (default: -30)")
    ap.add_argument("--no-frames", action="store_true", help="skip the stop-motion frames")
    ap.add_argument("--frame-versions", default="v1,v2,v3,v4", help="versions to export stop-motion frames for")
    ap.add_argument("--frame-step-ma", type=float, default=10.0,
                    help="current increment between frames in mA (default: 10); 0 = reuse the static amplitude steps")
    ap.add_argument("--frame-mode", choices=["single", "cumulative"], default="single",
                    help="single: only the polygon at that current | cumulative: also keep lower-current polygons")
    ap.add_argument("--frame-dpi", type=int, default=150)
    args = ap.parse_args()

    fib = load_fibers(args.base, workers=args.workers)
    ma_scale = calibrate_ma_scale(fib)

    ma_steps = np.linspace(args.min_ma, args.max_ma, args.n_steps)
    if args.frame_step_ma > 0:
        frame_steps = np.arange(args.min_ma, args.max_ma + 1e-6, args.frame_step_ma)
    else:
        frame_steps = ma_steps
    ordered_roots, angles = build_ordered_roots(fib, dv_mode=args.dv)
    rec_map, has_data = compute_recruitment_curves(fib, ma_scale, ma_steps)
    rec_map_frames, _ = compute_recruitment_curves(fib, ma_scale, frame_steps)

    # Precompute recruitment curves for any version with custom fixed mA steps (such as v4: 60..100 mA)
    rec_map_by_version = {}
    for v_name, v_cfg in VERSIONS.items():
        if v_cfg["ma_steps"] is not None:
            rec_map_by_version[v_name], _ = compute_recruitment_curves(fib, ma_scale, v_cfg["ma_steps"])

    subs = sorted(fib["sub"].unique())
    elecs = sorted(fib["elec"].unique(), key=lambda e: int(re.sub(r"\D", "", e)))

    def parse_versions(s):
        vs = [v.strip() for v in s.split(",") if v.strip()]
        bad = [v for v in vs if v not in VERSIONS]
        if bad:
            raise SystemExit(f"Unknown version(s) {bad}; choose from {list(VERSIONS)}")
        if args.dv != "both" and "v2" in vs:
            print("  (v2 skipped: it only differs from v1 when both D and V roots are plotted, --dv both)", flush=True)
            vs.remove("v2")
        return vs

    versions = parse_versions(args.versions)
    frame_versions = [] if args.no_frames else parse_versions(args.frame_versions)

    ctx = dict(
        elecs=elecs, ordered_roots=ordered_roots, angles=angles, has_data=has_data,
        rec_map=rec_map, ma_steps=ma_steps, rec_map_by_version=rec_map_by_version,
        rec_map_frames=rec_map_frames, frame_steps=frame_steps,
        v_hue_shift=args.v_hue_shift, frame_mode=args.frame_mode, frame_dpi=args.frame_dpi,
    )

    pols = ((CATH, "cathodic"), (ANO, "anodic"))
    jobs = []
    for v in versions:
        for sub in subs:
            for pol, pol_tag in pols:
                for dark in (False, True):
                    jobs.append(dict(kind="static", version=v, sub=sub, pol=pol, dark=dark, frame_idx=None, bbox=None,
                                     out=static_dir(v, dark) / f"radar_sub{sub}_{pol_tag}.png"))
    n_static = len(jobs)
    for v in frame_versions:
        bbox = frame_bbox(v, ctx, subs[0], CATH)
        for sub in subs:
            for pol, pol_tag in pols:
                for dark in (False, True):
                    folder = FRAMES_DIR / v / ("dark" if dark else "light") / f"sub{sub}_{pol_tag}"
                    for k, ma in enumerate(frame_steps):
                        jobs.append(dict(kind="frame", version=v, sub=sub, pol=pol, dark=dark, frame_idx=k, bbox=bbox,
                                         out=folder / f"frame_{k:02d}_{int(round(ma)):03d}mA.png"))

    print(f"Subjects {subs} | {len(ordered_roots)} roots per circle | static versions {versions} "
          f"| frame versions {frame_versions} ({len(frame_steps)} frames per sequence)", flush=True)
    print(f"Rendering {n_static} static figures + {len(jobs) - n_static} stop-motion frames "
          f"with {max(args.workers, 1)} worker(s) ...", flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(ctx,)) as ex:
            results = ex.map(render_job, jobs, chunksize=4)
            for i, name in enumerate(results, 1):
                if i % 25 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}  (last: {name})", flush=True)
    else:
        _init_worker(ctx)
        for i, job in enumerate(jobs, 1):
            name = render_job(job)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  (last: {name})", flush=True)

    print(f"\nDone! Output folder: {OUT_DIR}", flush=True)
    for v in versions:
        print(f"  {v}: {static_dir(v, False)} | {static_dir(v, True)}", flush=True)
    if frame_versions:
        print(f"  stop-motion frames: {FRAMES_DIR}/<version>/<light|dark>/sub<ID>_<polarity>/", flush=True)


if __name__ == "__main__":
    main()