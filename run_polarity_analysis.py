#!/usr/bin/env python3
"""
TSCS - anodic (+) vs cathodic (-): FULL fiber-level analysis of the GAF files
=============================================================================
Reads every  <BASE>/TSCS_sub*/Results/GAF/GAF_E*_typical_test_pulse.csv
(all subjects x all electrodes), parses the AF array of EVERY fiber and builds:

  fibers (one row / fibre)  ->  roots (one row / sub,elec,pol,root)  ->  conditions (one row / sub,elec,pol)

Threshold proxy (same convention as your first extractor):
    cathode (-) depolarises where AF > 0   ->  peak_C = max(AF)
    anode   (+) depolarises where AF < 0   ->  peak_A = -min(AF)
    thr = 1 / peak   (proportional to the current needed; calibrated to mA via CALIBRATION_ANCHORS_MA or MA_PER_THR_PROXY)
    "q% of a root recruited"  = q-th percentile of the fibre thresholds of that root.

Run:
    python tscs_gaf_full_analysis.py                       # BASE = ~/Desktop/TSCS/DATA
    python tscs_gaf_full_analysis.py --base /path/to/DATA --workers 4
    python tscs_gaf_full_analysis.py --reload              # ignore the parsing cache

Outputs (next to this script, in ./gaf_analysis_output/):
    figures/*.png   figures/*.mp4 (or .gif)   tables/*.csv   gaf_report.txt   cache_fibers.pkl
Conventions: every "log ratio" is cathode/anode  ->  >0 means the ANODE needs LESS current.
"""
import argparse
import glob
import os
import pickle
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    HAS_SM = False

warnings.filterwarnings("ignore")

# ============================================================ CONFIG (edit me)
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
OUT_DIR = HERE / "gaf_analysis_output"
FIG_DIR, FIG_DARK_DIR, TAB_DIR = OUT_DIR / "figures", OUT_DIR / "figures_dark", OUT_DIR / "tables"
TRANSPARENT_BG = True               # export figures without background (transparent PNG)
EXPORT_DARK_SLIDE_VERSION = True    # also export white-ink versions into figures_dark/ for dark/black slides

CATH, ANO = "Cathode (-)", "Anode (+)"
COL = {CATH: "#2563eb", ANO: "#dc2626"}
VENTRAL_ADV_COL = {CATH: "#595959", ANO: "#dc2626"}  # dark gray = cathode, red = anode
STOPMOTION_FPS = 3
STOPMOTION_HOLD_END_FRAMES = 4
LEVELS = [10, 50, 80, 95, 100]        # % of a root's fibres recruited
POOL_LEVELS = list(range(10, 101, 10))   # % of the depolarisable fibres of a condition recruited (D/V composition plots, 07d / 07e)
DV_COL = {"D": "#595959", "V": "#ED2939"}   # dark gray = dorsal, red = ventral
CO_RECRUIT_FRAC = 0.5                 # a root counts as "co-recruited" if >= 50% of its fibres fire
RNG = np.random.default_rng(0)
N_PERM, N_BOOT = 20000, 5000

# Calibration from 1/AF proxy -> mA using known SENN app thresholds (set MA_PER_THR_PROXY directly to override)
MA_PER_THR_PROXY = None
CALIBRATION_LEVEL = 80                # recruitment % in condition_table ('thr_min{q}') matching the app threshold
CALIBRATION_ANCHORS_MA = {
    ("01", "E1", CATH): 49.5,
    ("01", "E1", ANO): 34.0,
    ("01", "E2", CATH): 117.0,
}
FOCUS_ELEC = "E1"                     # reference electrode for v2 per-subject/polarity segment breakdown

# Flower layout (x, y) and side.
ELEC_POS = {"E1": (0, 1), "E2": (0, 0), "E3": (0, -1), "E4": (-1, 0.5), "E5": (-1, -0.5),
            "E6": (1, 0.5), "E7": (1, -0.5)}
ELEC_SIDE = {"E1": 0, "E2": 0, "E3": 0, "E4": -1, "E5": -1, "E6": 1, "E7": 1}   # -1 left, +1 right, 0 central

AXON_RE = r"^(?P<root>[A-Z]+\d+_[DV][LR])(?:_rlet_(?P<rlet>\d+))?(?:_fibers_(?P<fid>\d+))?"
KEEP_COLS = {"Axon", "AF", "Diameter", "nnodes", "nodes", "n2ndist"}
BR = str.maketrans("[]", "  ")

REPORT, ROWS, PV = [], [], {}


# ============================================================ small helpers
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    REPORT.append(s)


def fp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def seg_key(s):
    return (s[0] == "T", int(re.sub(r"\D", "", s) or 0))


def root_key(r):
    m = re.match(r"([A-Z]+)(\d+)_([DV])([LR])", r)
    return (m[1] == "T", int(m[2]), m[3] == "V", m[4] == "R") if m else (9, 99, 0, 0)


def calibrate_ma_scale(cond):
    """Resolve MA_PER_THR_PROXY either from explicit value or from CALIBRATION_ANCHORS_MA."""
    global MA_PER_THR_PROXY
    if MA_PER_THR_PROXY is not None:
        say(f"Using manual MA_PER_THR_PROXY = {MA_PER_THR_PROXY:.6g} mA / (1/AF)")
        return
    if not CALIBRATION_ANCHORS_MA:
        return
    col = f"thr_min{CALIBRATION_LEVEL}"
    ratios = []
    say(f"\n--- Empirical SENN mA calibration (matching app mA against {col}) ---")
    for (sub_a, elec_a, pol_a), ma_val in CALIBRATION_ANCHORS_MA.items():
        sub_norm = str(sub_a).lstrip("0") or "0"
        m = cond[(cond["elec"] == elec_a) & (cond["pol"] == pol_a) &
                 (cond["sub"].astype(str).str.lstrip("0").replace("", "0") == sub_norm)]
        if len(m) and np.isfinite(m[col].iat[0]) and m[col].iat[0] > 0:
            proxy_v = float(m[col].iat[0])
            k_i = float(ma_val) / proxy_v
            ratios.append(k_i)
            say(f"  anchor sub={m['sub'].iat[0]} {elec_a} {pol_a}: app={ma_val:.2f} mA, "
                f"{col}={proxy_v:.4f} -> scale={k_i:.4f} mA/(1/AF)")
    if ratios:
        MA_PER_THR_PROXY = float(np.median(ratios))
        say(f"  -> Adopted median MA_PER_THR_PROXY = {MA_PER_THR_PROXY:.4f} mA/(1/AF) "
            f"(range {min(ratios):.4f}..{max(ratios):.4f})")


def thr_scale(val):
    return val * MA_PER_THR_PROXY if MA_PER_THR_PROXY is not None else val


def thr_unit_label(base_label="current"):
    return f"{base_label} (mA)" if MA_PER_THR_PROXY is not None else f"{base_label} proxy (1/AF)"


def sign_flip_test(d, n_perm=N_PERM):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    obs = d.mean()
    null = (RNG.choice([-1.0, 1.0], size=(n_perm, len(d))) * d).mean(axis=1)
    return (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)


def boot_ci(x, stat=np.mean, n=N_BOOT, alpha=0.05):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = stat(x[RNG.integers(0, len(x), (n, len(x)))], axis=1)
    return tuple(np.nanpercentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def _dz(a, axis=1):
    sd = a.std(axis=axis, ddof=1)
    return a.mean(axis=axis) / np.where(sd > 0, sd, np.nan)


def safe_wilcoxon(a):
    d = np.asarray(a, float)
    d = d[~np.isnan(d)]
    if len(d) < 2 or np.all(d == 0):
        return np.nan
    try:
        return stats.wilcoxon(d).pvalue
    except ValueError:
        return np.nan


def paired_report(name, diff, exp_scale=False, note="", register=True):
    """diff: Series indexed by (sub, elec)."""
    d = diff.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(d)
    if n < 3:
        say(f"\n[{name}] not enough pairs (n={n})")
        return d
    mean, (lo, hi) = d.mean(), boot_ci(d.values)
    p_perm, p_w = sign_flip_test(d.values), safe_wilcoxon(d.values)
    sd = d.std(ddof=1)
    dz = mean / sd if sd > 0 else np.nan
    dzlo, dzhi = boot_ci(d.values, stat=_dz)
    f = (lambda v: f"x{np.exp(v):.2f}") if exp_scale else (lambda v: f"{v:+.3f}")
    say(f"\n[{name}] {note}")
    say(f"  n = {n} | mean = {f(mean)}  95% boot CI [{f(lo)}, {f(hi)}] | dz = {dz:.2f}")
    say(f"  sign-flip p = {fp(p_perm)} | Wilcoxon p = {fp(p_w)} | #>0 = {(d > 0).sum()}, #<0 = {(d < 0).sum()}")
    for s, g in d.groupby(level="sub"):
        say(f"    sub {s}: n={len(g)} mean={f(g.mean())} #>0={(g > 0).sum()} #<0={(g < 0).sum()} "
            f"Wilcoxon p={fp(safe_wilcoxon(g.values))}")
    ROWS.append(dict(test=name, n=n, mean=mean, ci_lo=lo, ci_hi=hi, dz=dz, dz_lo=dzlo, dz_hi=dzhi,
                     p_signflip=p_perm, p_wilcoxon=p_w, primary=register))
    if register:
        PV[name] = p_perm
    return d


def holm(pdict):
    items = sorted(pdict.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def icc1(values, groups):
    t = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(groups)}).dropna()
    k, n = t["g"].nunique(), len(t)
    if k < 2 or n <= k:
        return np.nan
    gm, sizes = t["v"].mean(), t.groupby("g").size()
    ssb = sum(len(g) * (g["v"].mean() - gm) ** 2 for _, g in t.groupby("g"))
    ssw = sum(((g["v"] - g["v"].mean()) ** 2).sum() for _, g in t.groupby("g"))
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)


def zscore_within(s, groups):
    def z(x):
        sd = x.std(ddof=0)
        return (x - x.mean()) / sd if sd > 0 else x * 0
    return s.groupby(groups).transform(z)


def pair(cond, col):
    return cond.pivot(index=["sub", "elec"], columns="pol", values=col)


# ============================================================ 1. PARSING
def read_gaf_csv(path):
    for sep in (",", "\t"):
        d = pd.read_csv(path, sep=sep, usecols=lambda c: c in KEEP_COLS)
        if "Axon" in d.columns and "AF" in d.columns:
            return d
    raise ValueError(f"Could not find 'Axon' and 'AF' columns in {path}")


def parse_af(s):
    """AF string -> (max, min, n_rows, n_cols, row_of_max, row_of_min). Robust to newlines."""
    if not isinstance(s, str):
        return (np.nan,) * 2 + (0, 0, -1, -1)
    arr = np.fromstring(s.translate(BR), sep=" ")
    if arr.size == 0:
        return (np.nan,) * 2 + (0, 0, -1, -1)
    nrows = max(s.count("]") - 1, 1)
    if arr.size % nrows == 0:
        A = arr.reshape(nrows, -1)
        return arr.max(), arr.min(), nrows, A.shape[1], int(np.argmax(A.max(axis=1))), int(np.argmin(A.min(axis=1)))
    return arr.max(), arr.min(), nrows, -1, -1, -1


def parse_one(job):
    path, sub, elec = job
    d = read_gaf_csv(path)
    ext = d["Axon"].str.extract(AXON_RE)
    res = np.array([parse_af(s) for s in d["AF"].values], dtype=float)
    out = pd.DataFrame({
        "sub": sub, "elec": elec, "root": ext["root"].values, "rlet": ext["rlet"].values,
        "fid": ext["fid"].values,
        "diam": pd.to_numeric(d["Diameter"], errors="coerce").values if "Diameter" in d else np.nan,
        "af_max": res[:, 0], "af_min": res[:, 1], "af_rows": res[:, 2], "af_cols": res[:, 3],
        "row_of_max": res[:, 4], "row_of_min": res[:, 5]})
    out = out.dropna(subset=["root", "af_max", "af_min"]).copy()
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


def load_fibers(base, workers, reload):
    cache = OUT_DIR / "cache_fibers.pkl"
    if cache.exists() and not reload:
        say(f"Loading cached fibre table {cache.name} (use --reload to re-parse)")
        return pickle.load(open(cache, "rb"))
    jobs = discover(base)
    if not jobs:
        raise FileNotFoundError(f"No GAF_E*_typical_test_pulse.csv found under {base}/TSCS_sub*/Results/GAF/")
    say(f"Parsing {len(jobs)} GAF files from {base} ...")
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(parse_one, jobs))
    else:
        parts = [parse_one(j) for j in jobs]
    fib = pd.concat(parts, ignore_index=True)
    pickle.dump(fib, open(cache, "wb"))
    return fib


# ============================================================ 2. TABLES
def build_tables(fib):
    fib = fib.copy()
    fib["peak_C"] = np.clip(fib["af_max"], 0, None)
    fib["peak_A"] = np.clip(-fib["af_min"], 0, None)
    both = (fib["peak_C"] > 0) & (fib["peak_A"] > 0)
    pc_, pa_ = np.where(both, fib["peak_C"], 1.0), np.where(both, fib["peak_A"], 1.0)
    fib["lr_thr"] = np.where(both, np.log2(pa_ / pc_), np.nan)   # log2(thr_C / thr_A): >0 anode favoured

    fl = pd.concat([fib.assign(pol=CATH, peak=fib["peak_C"]), fib.assign(pol=ANO, peak=fib["peak_A"])],
                   ignore_index=True)
    fl["thr"] = np.where(fl["peak"] > 0, 1.0 / np.where(fl["peak"] > 0, fl["peak"], 1.0), np.inf)

    rrows = []
    for (sub, elec, pol, root), g in fl.groupby(["sub", "elec", "pol", "root"], sort=False):
        t = np.sort(g["thr"].values)
        n = len(t)
        rec = dict(sub=sub, elec=elec, pol=pol, root=root, seg=g["seg"].iat[0], DV=g["DV"].iat[0],
                   side=g["side"].iat[0], n_fibers=n, frac_recruitable=float(np.isfinite(t).mean()),
                   diam_med=g["diam"].median())
        for q in LEVELS:
            rec[f"thr{q}"] = t[min(max(int(np.ceil(q / 100 * n)) - 1, 0), n - 1)]
        rrows.append(rec)
    roots = pd.DataFrame(rrows)

    fl_groups = {k: g for k, g in fl.groupby(["sub", "elec", "pol"])}
    crows = []
    for (sub, elec, pol), r in roots.groupby(["sub", "elec", "pol"]):
        r = r.sort_values("thr80")
        t80 = r["thr80"].values
        if not np.isfinite(t80[0]):
            continue
        g = fl_groups[(sub, elec, pol)]
        first = r.iloc[0]
        r10 = r.sort_values("thr10")
        first10 = r10.iloc[0]
        rec = dict(sub=sub, elec=elec, pol=pol, is_anode=int(pol == ANO), first_root=first["root"],
                   first_seg=first["seg"], first_DV=first["DV"], first_DV10=first10["DV"],
                   first_side=first["side"], first_is_dorsal=float(first["DV"] == "D"))
        for q in LEVELS:
            m = r[f"thr{q}"].min()
            rec[f"thr_min{q}"] = m
            rec[f"ln_thr_min{q}"] = np.log(m) if np.isfinite(m) else np.nan
        thrD = r.loc[r["DV"] == "D", "thr80"].min()
        thrV = r.loc[r["DV"] == "V", "thr80"].min()
        rec["thrD80"], rec["thrV80"] = thrD, thrV
        rec["SI_ln_V_over_D"] = np.log(thrV / thrD) if np.isfinite(thrD) and np.isfinite(thrV) else np.nan
        sec = t80[1] if len(t80) > 1 else np.inf
        rec["window_ln"] = np.log(sec / t80[0]) if np.isfinite(sec) else np.nan
        I = t80[0]
        frac = g.assign(rec=(g["thr"] <= I)).groupby("root")["rec"].mean()
        dv = r.set_index("root").loc[frac.index, "DV"]
        rec["n_roots_any"], rec["n_roots_ge50"] = int((frac > 0).sum()), int((frac >= CO_RECRUIT_FRAC).sum())
        rec["dorsal_weight"] = frac[dv == "D"].sum() / frac.sum() if frac.sum() > 0 else np.nan
        thrL, thrR = (r.loc[r["side"] == s, "thr80"].min() for s in ("L", "R"))
        rec["LI_ln_R_over_L"] = np.log(thrR / thrL) if np.isfinite(thrL) and np.isfinite(thrR) else np.nan
        sd_ = ELEC_SIDE.get(elec, 0)
        rec["first_is_ipsi"] = (np.nan if sd_ == 0 else float(first["side"] == ("L" if sd_ < 0 else "R")))
        crows.append(rec)
    cond = pd.DataFrame(crows)

    # root-level polarity preference: log2(thr_C / thr_A) per level (>0 -> anode needs less)
    rp = None
    for q in (10, 50, 80):
        w = roots.pivot_table(index=["sub", "elec", "root", "seg", "DV", "side"], columns="pol",
                              values=f"thr{q}", aggfunc="first")
        ok = np.isfinite(w[CATH]) & np.isfinite(w[ANO])
        s = pd.Series(np.where(ok, np.log2(w[CATH].where(ok, 1.0) / w[ANO].where(ok, 1.0)), np.nan),
                      index=w.index, name=f"lr{q}")
        rp = s.to_frame() if rp is None else rp.join(s)
    rp = rp.reset_index()
    return fib, fl, roots, cond, rp


def dv_pool_table(fl, levels=POOL_LEVELS):
    """
    For every (sub, elec, pol): rank all DEPOLARISABLE fibres (finite threshold) by threshold and, at each level p
    (p % of that pool recruited = the p % easiest fibres), report
      v_share / d_share : composition of the recruited fibres (ventral vs dorsal)
      pop_V / pop_D     : % of ALL ventral (resp. dorsal) fibres of the condition recruited so far
      thr               : threshold proxy (1/AF) reached at that level
    """
    rows = []
    for (sub, elec, pol), g in fl.groupby(["sub", "elec", "pol"], sort=False):
        thr = g["thr"].values
        ok = np.isfinite(thr)
        if ok.sum() < 10:
            continue
        thr, isV = thr[ok], (g["DV"].values[ok] == "V")
        order = np.argsort(thr, kind="stable")
        thr, isV = thr[order], isV[order]
        n, nV = len(thr), int(isV.sum())
        nD = n - nV
        cV = np.cumsum(isV)
        for p in levels:
            k = min(max(int(np.ceil(p / 100.0 * n)), 1), n)
            v_k = int(cV[k - 1])
            d_k = k - v_k
            rows.append(dict(sub=sub, elec=elec, pol=pol, level=p, thr=thr[k - 1],
                             v_share=v_k / k, d_share=d_k / k,
                             pop_V=v_k / nV if nV else np.nan, pop_D=d_k / nD if nD else np.nan,
                             n_pool=n, frac_V_in_pool=nV / n))
    return pd.DataFrame(rows)


# ============================================================ 3. PLOT HELPERS
def _recolor_artist_for_dark(obj):
    """Convert black/dark-neutral lines, text, spines, and edges to white for dark slides."""
    def _is_dark_neutral(col):
        if col is None or (isinstance(col, str) and col.lower() in ("none", "")):
            return False
        try:
            r, g, b, a = to_rgba(col)
            if a == 0:
                return False
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = max(r, g, b) - min(r, g, b)
            return lum < 0.35 and sat < 0.18
        except Exception:
            return False

    if getattr(obj, "_keep_color", False):      # artists tagged on purpose (e.g. violin envelopes) keep their colours
        return
    if hasattr(obj, "get_color") and hasattr(obj, "set_color"):
        try:
            if _is_dark_neutral(obj.get_color()):
                obj.set_color("white")
        except Exception:
            pass
    if hasattr(obj, "get_edgecolor") and hasattr(obj, "set_edgecolor"):
        try:
            ec = obj.get_edgecolor()
            if isinstance(ec, np.ndarray):
                if ec.ndim == 2 and len(ec) > 0 and all(_is_dark_neutral(c) for c in ec):
                    obj.set_edgecolor("white")
            elif _is_dark_neutral(ec):
                obj.set_edgecolor("white")
        except Exception:
            pass
    if hasattr(obj, "get_markeredgecolor") and hasattr(obj, "set_markeredgecolor"):
        try:
            if _is_dark_neutral(obj.get_markeredgecolor()):
                obj.set_markeredgecolor("white")
        except Exception:
            pass


def _style_fig_for_dark(fig, tight=True):
    if fig._suptitle is not None:
        _recolor_artist_for_dark(fig._suptitle)
    for leg in fig.legends:
        for txt in leg.get_texts():
            txt.set_color("white")
        frame = leg.get_frame()
        frame.set_facecolor("#1e293b")
        frame.set_edgecolor("white")
        frame.set_alpha(0.85)
    for ax in fig.get_axes():
        ax.set_facecolor("none")
        for sp in ax.spines.values():
            sp.set_edgecolor("white")
        ax.tick_params(axis="both", which="both", colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for tl in ax.get_yticklabels():
            _recolor_artist_for_dark(tl)
        for tl in ax.get_xticklabels():
            _recolor_artist_for_dark(tl)
        for line in ax.get_lines():
            _recolor_artist_for_dark(line)
        for col in ax.collections:
            _recolor_artist_for_dark(col)
        for p in ax.patches:
            _recolor_artist_for_dark(p)
        for txt in ax.texts:
            bb = txt.get_bbox_patch()
            if bb is None:
                _recolor_artist_for_dark(txt)
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                txt.set_color("white")
            frame = leg.get_frame()
            frame.set_facecolor("#1e293b")
            frame.set_edgecolor("white")
            frame.set_alpha(0.85)
    if tight:
        fig.tight_layout()


def _save_dark_variant(fig, name, tight=True):
    if not EXPORT_DARK_SLIDE_VERSION:
        return
    _style_fig_for_dark(fig, tight=tight)
    fig.savefig(FIG_DARK_DIR / name, dpi=200, bbox_inches="tight", transparent=True)
    say(f"  saved figures_dark/{name}")


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight", transparent=TRANSPARENT_BG)
    say(f"  saved figures/{name}")
    _save_dark_variant(fig, name, tight=True)
    plt.close(fig)


def _save_animation(fig, anim, stem_name, fps=STOPMOTION_FPS, dark_mode=False):
    """Save a stop-motion animation as MP4 (preferred) with automatic GIF fallback."""
    out_dir = FIG_DARK_DIR if dark_mode else FIG_DIR
    rel_dir = "figures_dark" if dark_mode else "figures"
    mp4_path = out_dir / f"{stem_name}.mp4"
    gif_path = out_dir / f"{stem_name}.gif"
    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
        anim.save(mp4_path, writer=writer, dpi=200,
                  savefig_kwargs={"bbox_inches": "tight", "transparent": (True if dark_mode else TRANSPARENT_BG)})
        say(f"  saved {rel_dir}/{stem_name}.mp4")
        plt.close(fig)
        return
    except Exception as e:
        say(f"  MP4 writer unavailable ({e}); falling back to GIF")
    try:
        writer = animation.PillowWriter(fps=fps)
        anim.save(gif_path, writer=writer, dpi=160,
                  savefig_kwargs={"bbox_inches": "tight", "transparent": (True if dark_mode else TRANSPARENT_BG)})
        say(f"  saved {rel_dir}/{stem_name}.gif")
    except Exception as e2:
        say(f"  stop-motion animation skipped ({e2})")
    plt.close(fig)


def make_ventral_advantage_stopmotion(dvp, levels=POOL_LEVELS):
    """
    Create a stop-motion video stepping through recruitment levels for the
    'Ventral advantage: cathode vs anode' plot (cathode = dark gray, anode = red).
    """
    series_by_pol = {}
    all_x, all_y_lo, all_y_hi = [], [], []
    for pol in (CATH, ANO):
        sub_gap = dvp[dvp["pol"] == pol].assign(gap=lambda d: (d["pop_V"] - d["pop_D"]) * 100)
        if sub_gap.empty:
            continue
        grp = sub_gap.groupby("level")["gap"]
        xs = np.array(grp.mean().index, dtype=float)
        ys = np.array(grp.mean().values, dtype=float)
        errs = np.array(grp.sem().fillna(0).values, dtype=float)
        series_by_pol[pol] = (xs, ys, errs)
        all_x.extend(xs)
        all_y_lo.extend(ys - errs)
        all_y_hi.extend(ys + errs)

    if not series_by_pol:
        return

    x_min, x_max = min(all_x) - 3.0, max(all_x) + 3.0
    pad = max(0.12 * (max(all_y_hi) - min(all_y_lo)), 2.0)
    y_min, y_max = min(all_y_lo) - pad, max(all_y_hi) + pad

    n_steps = len(max((v[0] for v in series_by_pol.values()), key=len))
    frame_indices = list(range(n_steps)) + [n_steps - 1] * STOPMOTION_HOLD_END_FRAMES

    def _build_one(dark_mode=False):
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")

        markers = {CATH: "o", ANO: "s"}
        linestyles = {CATH: "-", ANO: "--"}
        lines = {}
        err_collections = {}
        for pol, (xs, ys, errs) in series_by_pol.items():
            c_pol = VENTRAL_ADV_COL[pol]
            ln, = ax.plot([], [], color=c_pol, ls=linestyles[pol], marker=markers[pol],
                          ms=6, lw=2.3, label=pol, zorder=4)
            ln._keep_color = True
            lines[pol] = ln
            err_collections[pol] = []

        ax.axhline(0, color="#6b7280", ls=":", lw=1.1, zorder=1)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(levels)
        ax.set_xticklabels([f"{int(p)}%" for p in levels], fontsize=8.5)
        ax.set_xlabel("% of all depolarisable fibres recruited")
        ax.set_ylabel("ventral minus dorsal, % of type recruited  (>0: ventral ahead)")
        title_obj = ax.set_title("Ventral advantage: cathode vs anode (0% recruited)", fontsize=11)
        badge_obj = ax.text(
            0.03, 0.96, "", transform=ax.transAxes, ha="left", va="top",
            fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.9),
        )
        leg = ax.legend(fontsize=8.5, loc="lower right")
        for txt in leg.get_texts():
            txt._keep_color = True

        if dark_mode:
            _style_fig_for_dark(fig, tight=False)
            badge_obj.set_color("white")
            badge_obj.get_bbox_patch().set_facecolor("#1e293b")
            badge_obj.get_bbox_patch().set_edgecolor("white")

        def _update(f_idx):
            k = frame_indices[f_idx] + 1
            for ec_list in err_collections.values():
                while ec_list:
                    art = ec_list.pop()
                    try:
                        art.remove()
                    except Exception:
                        pass
            cur_pct = 0
            for pol, (xs, ys, errs) in series_by_pol.items():
                c_pol = VENTRAL_ADV_COL[pol]
                xp, yp, ep = xs[:k], ys[:k], errs[:k]
                lines[pol].set_data(xp, yp)
                cur_pct = int(round(xp[-1]))
                eb = ax.errorbar(xp, yp, yerr=ep, fmt="none", ecolor=c_pol, elinewidth=1.4,
                                 capsize=3, zorder=3)
                for c_art in ([eb[0]] + list(eb[1]) + list(eb[2])):
                    c_art._keep_color = True
                    err_collections[pol].append(c_art)
            title_obj.set_text(f"Ventral advantage: cathode vs anode  —  stop motion ({cur_pct}%)")
            badge_obj.set_text(f"Frame {f_idx + 1}/{len(frame_indices)}  |  Recruited: {cur_pct}%")
            return list(lines.values()) + [title_obj, badge_obj]

        anim = animation.FuncAnimation(fig, _update, frames=len(frame_indices), interval=1000 // STOPMOTION_FPS, blit=False)
        _save_animation(fig, anim, "07e_ventral_advantage_stopmotion", fps=STOPMOTION_FPS, dark_mode=dark_mode)

    _build_one(dark_mode=False)
    if EXPORT_DARK_SLIDE_VERSION:
        _build_one(dark_mode=True)


def paired_lines(ax, pc, ylabel, title, logy=False, scale_ma=False):
    tf = thr_scale if scale_ma else (lambda x: x)
    for (s, e), r in pc.iterrows():
        if np.isnan(r[CATH]) or np.isnan(r[ANO]):
            continue
        ax.plot([0, 1], [tf(r[CATH]), tf(r[ANO])], color=SUB_COL[s], alpha=0.55, lw=1.1,
                marker=SUB_MARK[s], ms=5, mec="k", mew=0.3)
    m = pc.dropna()
    if len(m):
        y = [tf(np.exp(np.log(m[c]).mean())) if logy else tf(m[c].mean()) for c in (CATH, ANO)]
        ax.plot([0, 1], y, "k-o", lw=3, zorder=5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([CATH, ANO])
    ax.set_xlim(-0.3, 1.3)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)


def heat(ax, M, title, cmap, vmin=None, vmax=None, cbar_label="", annot=False, fmt="{:.1f}", dv_ticks=False):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#e5e7eb")
    im = ax.imshow(np.ma.masked_invalid(M.values.astype(float)), cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, fontsize=8)
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index, fontsize=7)
    if dv_ticks:
        for tl in ax.get_yticklabels():
            tl.set_color("#595959" if "_D" in tl.get_text() else "#ED2939")
    ax.grid(False)
    if annot:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=cbar_label)
    return im


def legend_subs(ax, fontsize=8):
    ax.legend(handles=[Line2D([0], [0], marker=SUB_MARK[s], color="w", markerfacecolor=SUB_COL[s],
                              markeredgecolor="k", markersize=7, label=f"Sub {s}") for s in SUBS], fontsize=fontsize)


def fit_mixed(formula, data, vc=None):
    if not HAS_SM:
        return None
    try:
        data = data.dropna()
        return smf.mixedlm(formula, data, groups=data["sub"], vc_formula=vc).fit(reml=True, method="lbfgs")
    except Exception as e:
        say("  mixed model failed:", e)
        return None


def show_fixed(m, keep=None):
    if m is None:
        return
    fe = m.fe_params
    for k in fe.index:
        if k == "Intercept" or (keep and not any(x in k for x in keep)):
            continue
        ci = m.conf_int().loc[k]
        say(f"    {k:<40s} coef = {fe[k]:+.3f}  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  p = {fp(m.pvalues[k])}")


# ============================================================ 4. ANALYSES + FIGURES
def run(base, workers, reload, no_mixed):
    global SUBS, SUB_COL, SUB_MARK
    for d in (FIG_DIR, FIG_DARK_DIR, TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    fib = load_fibers(base, workers, reload)
    fib, fl, roots, cond, rp = build_tables(fib)
    SUBS = sorted(fib["sub"].unique())
    ELECS = sorted(fib["elec"].unique(), key=lambda e: int(re.sub(r"\D", "", e)))
    SUB_COL = {s: plt.cm.Dark2(i % 8) for i, s in enumerate(SUBS)}
    SUB_MARK = {s: "o^Ds*"[i % 5] for i, s in enumerate(SUBS)}
    SEGS = sorted(fib["seg"].unique(), key=seg_key)
    ROOTS = sorted(fib["root"].unique(), key=root_key)

    calibrate_ma_scale(cond)
    if MA_PER_THR_PROXY is not None:
        for q in LEVELS:
            roots[f"thr{q}_mA"] = thr_scale(roots[f"thr{q}"])
            cond[f"thr_min{q}_mA"] = thr_scale(cond[f"thr_min{q}"])

    roots.to_csv(TAB_DIR / "root_table.csv", index=False)
    cond.to_csv(TAB_DIR / "condition_table.csv", index=False)
    rp.to_csv(TAB_DIR / "root_polarity_preference.csv", index=False)

    say("=" * 78 + "\nTSCS GAF - full fibre-level analysis\n" + "=" * 78)
    say(f"subjects: {SUBS} | electrodes: {ELECS} | segments: {SEGS}")
    say(f"fibres: {len(fib)} | roots/cond: {roots.groupby(['sub','elec','pol']).size().median():.0f} | "
        f"fibres/root (median): {roots['n_fibers'].median():.0f} | conditions kept: {len(cond)}")
    say("Convention: log ratios = cathode/anode (>0: anode needs LESS current). thr proxy = 1/peak AF.")
    say("Unit of inference = (subject, electrode) pair; fibres within a root are NOT independent.")

    # ---- QC / diagnostics ------------------------------------------------------------------
    say("\n--- QC ---")
    say(f"AF array shapes (rows x cols): {fib.groupby(['af_rows','af_cols']).size().sort_values(ascending=False).head(5).to_dict()}")
    nr = roots.groupby("pol")["frac_recruitable"].mean()
    say("mean fraction of fibres that can be depolarised at all: " + ", ".join(f"{k}: {v:.2f}" for k, v in nr.items()))
    say(f"fibres with only one lobe (peak_C=0 or peak_A=0): {(fib['lr_thr'].isna()).mean() * 100:.1f}%")
    say(f"AF row holding the max / min (diagnostic of what the AF rows are): "
        f"max rows {fib['row_of_max'].value_counts().head(4).to_dict()} | min rows {fib['row_of_min'].value_counts().head(4).to_dict()}")

    samp = fib.sample(min(len(fib), 20000), random_state=0)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    for dv, c in (("D", "#595959"), ("V", "#ED2939")):
        q = samp[(samp["DV"] == dv) & (samp["peak_C"] > 0) & (samp["peak_A"] > 0)]
        ax[0, 0].scatter(q["peak_A"], q["peak_C"], s=4, alpha=0.3, color=c, label=f"{dv} fibres")
        ax[0, 1].hist(q["lr_thr"].dropna(), bins=60, alpha=0.55, color=c, label=dv)
    hi_lim = samp[["peak_C", "peak_A"]].max().max()
    lim = [1e-4, max(hi_lim, 1e-3)]
    ax[0, 0].plot(lim, lim, "k--", lw=1)
    ax[0, 0].set(xscale="log", yscale="log", xlim=lim, ylim=lim,
                 xlabel="anodic depolarising peak  (-min AF)",
                 ylabel="cathodic depolarising peak  (max AF)",
                 title="Per-fibre cathodic vs anodic peak (above line: cathode stronger)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].axvline(0, color="k", ls="--")
    ax[0, 1].set(xlabel="log2(thr_C / thr_A) per fibre  (>0 anode better)", ylabel="# fibres",
                 title="Fibre-level polarity preference")
    ax[0, 1].legend()
    nrp = roots.groupby(["sub", "pol", "DV"])["frac_recruitable"].mean().unstack(["pol", "DV"])
    nrp.plot(kind="bar", ax=ax[1, 0], edgecolor="k", linewidth=0.3, legend=True)
    ax[1, 0].set(ylabel="fraction of fibres depolarisable", title="Recruitable fibres (peak > 0)")
    ax[1, 0].legend(fontsize=7)
    ax[1, 1].hist([fib["row_of_max"], fib["row_of_min"]], bins=np.arange(-1.5, max(fib["af_rows"].max(), 2) + 1),
                  label=["row of max", "row of min"], color=["#2563eb", "#dc2626"])
    ax[1, 1].set(xlabel="AF row index", ylabel="# fibres", title="Which AF row holds the extreme value")
    ax[1, 1].legend()
    savefig(fig, "00_qc_diagnostics.png")

    # ---- AF examples ---------------------------------------------------------------------
    try:
        jobs = discover(base)
        d = read_gaf_csv(jobs[0][0])
        idx = sorted({0, len(d) // 3, 2 * len(d) // 3, len(d) - 1})[:3]
        fig, ax = plt.subplots(1, len(idx), figsize=(5 * len(idx), 3.6), squeeze=False)
        for a, i in zip(ax[0], idx):
            s = d["AF"].iat[i]
            arr = np.fromstring(s.translate(BR), sep=" ")
            n = max(s.count("]") - 1, 1)
            A = arr.reshape(n, -1)
            v = np.abs(A).max()
            im = a.imshow(A, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
            a.set_title(d["Axon"].iat[i].split(" [")[0], fontsize=9)
            a.set_xlabel("AF column (compartment?)")
            a.set_ylabel("AF row")
            a.grid(False)
            plt.colorbar(im, ax=a, fraction=0.046)
        fig.suptitle(f"Raw AF matrices ({jobs[0][1]} {jobs[0][2]}) - check what rows/columns represent", fontsize=10)
        savefig(fig, "01_af_examples.png")
    except Exception as e:
        say("  AF example figure skipped:", e)

    # ---- A. fibre-level polarity preference, D vs V, subjects, electrodes -------------------
    say("\n" + "=" * 78 + "\nA. FIBRE / ROOT-LEVEL POLARITY PREFERENCE  (log2 thr_C/thr_A)\n" + "=" * 78)
    fb = fib.dropna(subset=["lr_thr"])
    say(f"fibre-level median log2 ratio: all = {fb['lr_thr'].median():+.2f}; "
        f"D = {fb.loc[fb['DV']=='D','lr_thr'].median():+.2f}; V = {fb.loc[fb['DV']=='V','lr_thr'].median():+.2f}")
    say("(Because AF is linear in the injected current, anodic = -cathodic field: this ratio is a pure property of the "
        "geometry - which lobe of the AF is stronger on each fibre.)")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    pos, data, cols = [], [], []
    for i, s in enumerate(SUBS):
        for j, (dv, c) in enumerate((("D", "#595959"), ("V", "#ED2939"))):
            v = fb.loc[(fb["sub"] == s) & (fb["DV"] == dv), "lr_thr"].values
            if len(v) > 1:
                pos.append(i + (j - 0.5) * 0.35)
                data.append(v)
                cols.append(c)
    vp = ax[0].violinplot(data, positions=pos, widths=0.3, showmedians=True)
    for b, c in zip(vp["bodies"], cols):
        b.set_alpha(None)
        b.set_facecolor(to_rgba(c, 0.6))
        b.set_edgecolor(to_rgba(c, 1.0))
        b.set_linewidth(1.5)
        b._keep_color = True
    for part in ("cmedians", "cbars", "cmins", "cmaxes"):
        if part in vp:
            vp[part].set_color("k")
            vp[part].set_linewidth(1.8 if part == "cmedians" else 1.1)
    ax[0].axhline(0, color="k", ls="--")
    ax[0].set_xticks(range(len(SUBS)))
    ax[0].set_xticklabels([f"Sub {s}" for s in SUBS])
    ax[0].set_ylabel("log2(thr_C / thr_A)  (>0 anode better)")
    ax[0].set_title("Fibre-level polarity preference (dark gray=dorsal, red=ventral)")
    x0 = np.arange(len(ELECS))
    for j, (dv, c) in enumerate((("D", "#595959"), ("V", "#ED2939"))):
        bp = ax[1].boxplot([fb.loc[(fb["elec"] == e) & (fb["DV"] == dv), "lr_thr"].values for e in ELECS],
                           positions=x0 + (j - 0.5) * 0.35, widths=0.3, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set_facecolor(c)
            b.set_alpha(0.7)
    ax[1].axhline(0, color="k", ls="--")
    ax[1].set_xticks(x0)
    ax[1].set_xticklabels(ELECS)
    ax[1].set_title("By electrode (all subjects pooled)")
    ax[1].set_ylabel("log2(thr_C / thr_A)")
    savefig(fig, "02_fibre_polarity_preference.png")

    # D vs V difference in polarity preference, unit = (sub, elec)
    rpm = rp.dropna(subset=["lr80"])
    dvdiff = (rpm[rpm["DV"] == "D"].groupby(["sub", "elec"])["lr80"].median()
              - rpm[rpm["DV"] == "V"].groupby(["sub", "elec"])["lr80"].median())
    paired_report("Polarity preference (thr80) DORSAL minus VENTRAL roots", dvdiff,
                  note="per (sub,elec) median over roots; <0 => anode relatively better for VENTRAL roots (your hypothesis)")
    for dv in ("D", "V"):
        u = rpm[rpm["DV"] == dv].groupby(["sub", "elec"])["lr80"].median()
        paired_report(f"Polarity preference thr80, {dv} roots only (log2 C/A)", u, register=False,
                      note=">0 => anode needs less current for these roots")

    if HAS_SM and not no_mixed:
        say("\n[Mixed model] root-level log2(thrC80/thrA80) ~ DV + segment + side | random: subject, electrode(subject)")
        m = fit_mixed("lr80 ~ C(DV) + C(seg) + C(side)", rpm[["sub", "elec", "lr80", "DV", "seg", "side"]],
                      vc={"elec": "0 + C(elec)"})
        show_fixed(m)
        say("[Mixed model] root-level log2 thr80 ~ polarity x DV + segment | random: subject, electrode, root(subject)")
        rt = roots[np.isfinite(roots["thr80"])].copy()
        rt["l2"] = np.log2(rt["thr80"])
        rt["is_anode"] = (rt["pol"] == ANO).astype(int)
        m2 = fit_mixed("l2 ~ is_anode * C(DV) + C(seg)", rt[["sub", "elec", "root", "l2", "is_anode", "DV", "seg"]],
                       vc={"elec": "0 + C(elec)", "root": "0 + C(root)"})
        show_fixed(m2, keep=["is_anode", "DV"])
        say("   is_anode:C(DV)[T.V] < 0 => the anode advantage is larger for ventral than dorsal roots")

    # ---- B. condition-level paired tests --------------------------------------------------
    say("\n" + "=" * 78 + "\nB. CONDITION-LEVEL PAIRED TESTS (sub x electrode, anode vs cathode)\n" + "=" * 78)
    pcs = {}
    for q in LEVELS:
        pcs[q] = pair(cond, f"thr_min{q}")
        paired_report(f"thr {q}% of first root: ln(cathode/anode)", np.log(pcs[q][CATH] / pcs[q][ANO]),
                      exp_scale=True, register=(q == 80), note="x>1: anode needs less current")
    paired_report("first root is dorsal (1=D)", pair(cond, "first_is_dorsal")[ANO] - pair(cond, "first_is_dorsal")[CATH],
                  note="anode - cathode (<0: anode more often ventral-first)")
    for col, lab, reg, note in [
        ("SI_ln_V_over_D", "D/V selectivity ln(thrV/thrD)", True, ">0 dorsal easier; anode - cathode <0 => shift to ventral"),
        ("dorsal_weight", "dorsal share of recruited fibres @I(thr80 first)", True, "anode - cathode"),
        ("window_ln", "selectivity window ln(thr 2nd root / thr 1st root)", False, "larger = more selective"),
        ("n_roots_ge50", "# roots >=50% recruited when first root hits 80%", False, "anode - cathode"),
        ("n_roots_any", "# roots with any fibre recruited at that current", False, "anode - cathode")]:
        p = pair(cond, col)
        paired_report(lab, p[ANO] - p[CATH], register=reg, note=note)
    li = pair(cond, "LI_ln_R_over_L")
    paired_report("|lateralisation| ln(thr R / thr L)", li[ANO].abs() - li[CATH].abs(), register=False,
                  note="anode - cathode; >0 => anode more lateralised")
    ips = cond.dropna(subset=["first_is_ipsi"])
    if len(ips):
        say("\nFirst root ipsilateral to a lateral electrode (E4-E7): " +
            ", ".join(f"{p}: {g['first_is_ipsi'].mean():.2f} (n={len(g)})" for p, g in ips.groupby("pol")))

    if HAS_SM:
        c2 = cond.dropna(subset=["ln_thr_min80"]).copy()
        say("\n[Mixed model] ln thr80 ~ is_anode + electrode | random subject")
        m = fit_mixed("ln_thr_min80 ~ is_anode + C(elec)", c2[["sub", "elec", "ln_thr_min80", "is_anode"]])
        if m is not None:
            b = m.fe_params["is_anode"]
            ci = m.conf_int().loc["is_anode"]
            say(f"    anode effect = x{np.exp(b):.2f} (CI x{np.exp(ci[0]):.2f}-x{np.exp(ci[1]):.2f}), p = {fp(m.pvalues['is_anode'])}")
        red = smf.ols("ln_thr_min80 ~ is_anode + C(sub) + C(elec)", c2).fit()
        if m is None:
            b, ci = red.params["is_anode"], red.conf_int().loc["is_anode"]
            say(f"    fallback OLS (subject & electrode fixed effects): anode effect = x{np.exp(b):.2f} "
                f"(CI x{np.exp(ci[0]):.2f}-x{np.exp(ci[1]):.2f}), p = {fp(red.pvalues['is_anode'])}")
        for lab, form in [("polarity x subject", "ln_thr_min80 ~ is_anode*C(sub) + C(elec)"),
                          ("polarity x electrode", "ln_thr_min80 ~ is_anode*C(elec) + C(sub)")]:
            try:
                cm_ = sm.stats.anova_lm(red, smf.ols(form, c2).fit())
                say(f"[Interaction] {lab}: F = {cm_['F'].iloc[1]:.2f}, p = {fp(cm_['Pr(>F)'].iloc[1])}")
            except Exception as e:
                say("  interaction test failed:", e)

    # ---- C. variability --------------------------------------------------------------------
    say("\n" + "=" * 78 + "\nC. INTRA vs INTER-SUBJECT VARIABILITY\n" + "=" * 78)
    eta = None
    if HAS_SM:
        try:
            rr = rpm.copy()
            vd = smf.ols("lr80 ~ C(sub) + C(elec) + C(DV) + C(seg) + C(side) + C(sub):C(elec) + C(sub):C(DV) + C(elec):C(DV)",
                         rr).fit()
            av = sm.stats.anova_lm(vd, typ=2)
            av["pct_SS"] = 100 * av["sum_sq"] / av["sum_sq"].sum()
            av.index = [i.replace("C(", "").replace(")", "") for i in av.index]
            eta = av["pct_SS"].sort_values()
            say("Variance decomposition of the root-level polarity preference lr80 (% of total SS):")
            say(av[["sum_sq", "pct_SS"]].round(2).to_string())
        except Exception as e:
            say("variance decomposition failed:", e)
    say("\nICC(1) by subject (share of variance between subjects):")
    iccs = {"root pref lr80": icc1(rpm["lr80"], rpm["sub"])}
    for pol in (CATH, ANO):
        c_ = cond[cond["pol"] == pol]
        iccs[f"ln thr80 {pol}"] = icc1(c_["ln_thr_min80"], c_["sub"])
    for k, v in iccs.items():
        say(f"  {k}: {v:.2f}")

    def map_corr(pv, label):
        out = {}
        for a, b in combinations(pv.columns, 2):
            ok = pv[[a, b]].dropna()
            if len(ok) > 4:
                rho, p = stats.spearmanr(ok[a], ok[b])
                out[f"{a}-{b}"] = rho
                say(f"  {label}: sub{a} vs sub{b}: rho = {rho:+.2f} (p = {fp(p)}, n cells = {len(ok)})")
        return out

    say("\nIs the SAME electrode x root map found in different subjects? (Spearman over electrode-root cells)")
    mc = {}
    mc["polarity preference"] = map_corr(rpm.pivot_table(index=["elec", "root"], columns="sub", values="lr80"),
                                         "polarity preference lr80")
    for pol in (CATH, ANO):
        t = roots[(roots["pol"] == pol) & np.isfinite(roots["thr80"])].assign(l=lambda x: np.log(x["thr80"]))
        mc[f"log thr80 {pol[:4]}"] = map_corr(t.pivot_table(index=["elec", "root"], columns="sub", values="l"),
                                              f"ln thr80 {pol}")

    say("\nIntra-subject spread of ln thr80 across electrodes (geometric CV %):")
    g = cond.groupby(["sub", "pol"])["ln_thr_min80"].agg(["mean", "std", "count"])
    g["geoCV_%"] = 100 * np.sqrt(np.exp(g["std"] ** 2) - 1)
    say(g.round(2).to_string())

    # per-subject polarity effect + heterogeneity
    lr80 = np.log(pcs[80][CATH] / pcs[80][ANO]).dropna()
    grp = [x.values for _, x in lr80.groupby(level="sub")]
    if len(grp) > 1:
        kw = stats.kruskal(*grp)
        say(f"\nKruskal-Wallis on the polarity ratio (thr80) across subjects: H = {kw.statistic:.2f}, p = {fp(kw.pvalue)}")

    # ---- D. Figures: thresholds, recruitment curves, maps ---------------------------------
    # recruitment curves grid (gray = dorsal, red = ventral, solid = cathode, dashed = anode)
    fig, axes = plt.subplots(len(SUBS), len(ELECS), figsize=(2.7 * len(ELECS), 2.5 * len(SUBS)), sharey=True,
                             squeeze=False)
    for i, s in enumerate(SUBS):
        for j, e in enumerate(ELECS):
            a = axes[i, j]
            sub_df = fl[(fl["sub"] == s) & (fl["elec"] == e)]
            fin = thr_scale(sub_df.loc[np.isfinite(sub_df["thr"]), "thr"])
            if fin.empty:
                continue
            grid = np.logspace(np.log10(fin.min()), np.log10(fin.max()), 120)
            for dv in ("D", "V"):
                for pol, ls in ((CATH, "-"), (ANO, "--")):
                    t = np.sort(thr_scale(sub_df.loc[(sub_df["pol"] == pol) & (sub_df["DV"] == dv), "thr"].values))
                    if len(t):
                        a.plot(grid, np.searchsorted(t, grid, side="right") / len(t), color=DV_COL[dv], ls=ls, lw=1.4)
            a.set_xscale("log")
            a.set_title(f"sub{s} {e}", fontsize=8)
            a.tick_params(labelsize=6)
    axes[-1, 0].set_xlabel(thr_unit_label("current"), fontsize=7)
    axes[0, 0].set_ylabel("fraction recruited", fontsize=7)
    fig.legend(
        handles=[
            Line2D([0], [0], color=DV_COL["D"], label="dorsal fibres"),
            Line2D([0], [0], color=DV_COL["V"], label="ventral fibres"),
            Line2D([0], [0], color="k", ls="-", label="cathode"),
            Line2D([0], [0], color="k", ls="--", label="anode"),
        ],
        loc="lower center",
        ncol=4,
    )
    fig.suptitle("Recruitment curves: dorsal (gray) vs ventral (red), cathode (solid) vs anode (dashed)", fontsize=11)
    savefig(fig, "03_recruitment_curves_grid.png")

    # thresholds by polarity
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    paired_lines(ax[0], pcs[80], f"{thr_unit_label('thr')} @80% of first root (log)", "Paired thresholds", logy=True, scale_ma=True)
    legend_subs(ax[0])
    for i, q in enumerate(LEVELS):
        v = np.exp(np.log(pcs[q][CATH] / pcs[q][ANO]).replace([np.inf, -np.inf], np.nan).dropna())
        for s in SUBS:
            gv = v[v.index.get_level_values("sub") == s]
            ax[1].scatter(np.full(len(gv), i) + RNG.uniform(-0.15, 0.15, len(gv)), gv.values, color=SUB_COL[s],
                          marker=SUB_MARK[s], s=40, edgecolors="k", linewidths=0.4, alpha=0.85)
        if len(v):
            ax[1].plot([i - 0.25, i + 0.25], [np.exp(np.log(v).mean())] * 2, "k-", lw=3)
    ax[1].axhline(1, color="#6b7280", ls="--")
    ax[1].set_yscale("log")
    ax[1].set_xticks(range(len(LEVELS)))
    ax[1].set_xticklabels([f"{q}%" for q in LEVELS])
    ax[1].set_xlabel("% of first root's fibres recruited")
    ax[1].set_ylabel("cathodic / anodic threshold")
    ax[1].set_title("Polarity effect vs recruitment level")
    r80 = np.exp(lr80)
    for k, s in enumerate(SUBS):
        gv = r80[r80.index.get_level_values("sub") == s]
        ax[2].scatter([ELECS.index(e) + (k - (len(SUBS) - 1) / 2) * 0.2 for e in gv.index.get_level_values("elec")],
                      gv.values, color=SUB_COL[s], marker=SUB_MARK[s], s=50, edgecolors="k", linewidths=0.4)
    ax[2].axhline(1, color="#6b7280", ls="--")
    ax[2].axhline(np.exp(lr80.mean()), color="k")
    ax[2].set_yscale("log")
    ax[2].set_xticks(range(len(ELECS)))
    ax[2].set_xticklabels(ELECS)
    ax[2].set_ylabel("cathodic / anodic thr80")
    ax[2].set_title("By electrode")
    savefig(fig, "04_threshold_by_polarity.png")

    # polarity preference maps (root x electrode)
    fig, axes = plt.subplots(1, len(SUBS), figsize=(5.2 * len(SUBS), max(5, 0.25 * len(ROOTS))), squeeze=False)
    allv = rpm["lr80"].abs()
    vm = max(np.nanpercentile(allv, 95), 0.5) if len(allv) else 1
    for a, s in zip(axes[0], SUBS):
        M = rpm[rpm["sub"] == s].pivot_table(index="root", columns="elec", values="lr80")
        M = M.reindex(index=[r for r in ROOTS if r in M.index], columns=ELECS)
        im = heat(a, M, f"Sub {s}", "RdBu_r", -vm, vm, dv_ticks=True)
    fig.suptitle("Polarity preference per root & electrode: log2(thr_C80 / thr_A80)  "
                 "(red >0: ANODE needs less current; blue: cathode better; label colour: dark gray D / red V)", fontsize=10)
    savefig(fig, "05_polarity_preference_maps.png")

    # threshold maps
    fig, axes = plt.subplots(2, len(SUBS), figsize=(5.2 * len(SUBS), 2 * max(4, 0.2 * len(ROOTS))), squeeze=False)
    for j, s in enumerate(SUBS):
        rs = roots[(roots["sub"] == s) & np.isfinite(roots["thr80"])]
        base_ = rs["thr80"].min()
        vmax = np.nanpercentile(np.log2(rs["thr80"] / base_), 95)
        for i, pol in enumerate((CATH, ANO)):
            M = rs[rs["pol"] == pol].assign(v=lambda x: np.log2(x["thr80"] / base_)).pivot_table(
                index="root", columns="elec", values="v")
            M = M.reindex(index=[r for r in ROOTS if r in M.index], columns=ELECS)
            heat(axes[i, j], M, f"Sub {s} - {pol}", "magma_r", 0, vmax, "log2(thr80 / best in subject)", dv_ticks=True)
    fig.suptitle("Where is the threshold lowest? (dark = low threshold; common scale across polarities within a subject)")
    savefig(fig, "06_threshold_maps.png")

    # D/V figure
    fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    paired_lines(ax[0, 0], pair(cond, "SI_ln_V_over_D"), "ln(thrV / thrD)", "D/V selectivity (>0 dorsal easier)")
    ax[0, 0].axhline(0, color="#6b7280", ls="--")
    legend_subs(ax[0, 0])
    paired_lines(ax[0, 1], pair(cond, "dorsal_weight"), "dorsal share of recruited fibres", "Dorsal share @ first-root thr80")
    paired_lines(ax[0, 2], pair(cond, "window_ln"), "ln(thr 2nd root / thr 1st root)", "Selectivity window")
    paired_lines(ax[0, 3], pair(cond, "n_roots_ge50"), "# roots", f"Roots >= {int(CO_RECRUIT_FRAC*100)}% recruited at that current")

    def _plot_first_dv_fraction(ax_target, col_name, title_str):
        cnt = cond.groupby(["pol", col_name]).size().unstack(fill_value=0).reindex([CATH, ANO]).fillna(0)
        tot = cnt.sum(axis=1).replace(0, np.nan)
        frac_df = cnt.div(tot, axis=0).fillna(0.0)
        bottom = np.zeros(2)
        for dv, c, lbl in (("D", "#595959", "Dorsal (D)"), ("V", "#ED2939", "Ventral (V)")):
            if dv in frac_df:
                vals = frac_df[dv].values
                ax_target.bar([0, 1], vals, bottom=bottom, color=c, edgecolor="k", label=lbl)
                for xi, (v_i, b_i) in enumerate(zip(vals, bottom)):
                    if v_i >= 0.08:
                        ax_target.text(xi, b_i + v_i / 2.0, f"{v_i:.2f}", ha="center", va="center",
                                       color="white", fontsize=8.5, fontweight="bold")
                bottom += vals
        ax_target.set_xticks([0, 1])
        ax_target.set_xticklabels([CATH, ANO])
        ax_target.set_ylim(0, 1.05)
        ax_target.set_title(title_str, fontsize=10)
        ax_target.set_ylabel("fraction of conditions")
        ax_target.legend(fontsize=8)

    _plot_first_dv_fraction(ax[1, 0], "first_DV10", "Type of first root recruited at 10% threshold")
    _plot_first_dv_fraction(ax[1, 1], "first_DV", "Type of first root recruited at 80% threshold")

    fr = cond.groupby(["pol", "first_seg"]).size().unstack(fill_value=0).reindex(columns=SEGS, fill_value=0)
    for k, pol in enumerate((CATH, ANO)):
        ax[1, 2].bar(np.arange(len(SEGS)) + (k - 0.5) * 0.38, fr.loc[pol].values if pol in fr.index else 0, width=0.36,
                     color=COL[pol], edgecolor="k", linewidth=0.3, label=pol)
    ax[1, 2].set_xticks(range(len(SEGS)))
    ax[1, 2].set_xticklabels(SEGS)
    ax[1, 2].set_title("Segment of the first root recruited")
    ax[1, 2].set_ylabel("# conditions")
    ax[1, 2].legend(fontsize=8)
    ax[1, 3].axis("off")
    savefig(fig, "07_dorsal_ventral.png")

    # ---- 07d / 07e: which fibre TYPE (dorsal gray / ventral red) is recruited first, at 10, 20 ... 100 % -------------
    say("\n--- D vs V composition of the recruited fibre pool (levels = % of the condition's depolarisable fibres) ---")
    dvp = dv_pool_table(fl)
    if len(dvp):
        dvp.to_csv(TAB_DIR / "dv_recruitment_by_level.csv", index=False)
        pols = (CATH, ANO)
        g_ = dvp.groupby(["pol", "level"])
        mean_ = g_[["v_share", "d_share", "pop_V", "pop_D"]].mean()
        sem_ = g_[["v_share", "d_share", "pop_V", "pop_D"]].sem()
        for pol in pols:
            if (pol, 10) in mean_.index:
                say(f"  {pol}: ventral share of recruited fibres  @10% = {mean_.loc[(pol, 10), 'v_share']*100:.0f}% | "
                    f"@50% = {mean_.loc[(pol, 50), 'v_share']*100:.0f}% | @100% (whole pool) = {mean_.loc[(pol, 100), 'v_share']*100:.0f}%")

        # 07d: stacked bars = composition of the recruited pool at each level
        fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
        for a, pol in zip(axs, pols):
            if pol not in mean_.index.get_level_values(0):
                a.axis("off")
                continue
            m, e = mean_.loc[pol], sem_.loc[pol].fillna(0)
            x = np.arange(len(POOL_LEVELS))
            a.bar(x, m["d_share"].values, color=DV_COL["D"], edgecolor="k", linewidth=0.5, label="Dorsal (D)")
            a.bar(x, m["v_share"].values, bottom=m["d_share"].values, color=DV_COL["V"], edgecolor="k",
                  linewidth=0.5, label="Ventral (V)")
            a.errorbar(x, m["d_share"].values, yerr=e["v_share"].values, fmt="none", ecolor="k", capsize=3, lw=1)
            for xi, (dv_, vv_) in enumerate(zip(m["d_share"].values, m["v_share"].values)):
                a.text(xi, dv_ / 2, f"{dv_ * 100:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
                a.text(xi, dv_ + vv_ / 2, f"{vv_ * 100:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            a.set_xticks(x)
            a.set_xticklabels([f"{p}%" for p in POOL_LEVELS])
            a.set_xlabel("% of the condition's depolarisable fibres recruited (easiest first)")
            a.set_title(pol)
            a.set_ylim(0, 1.0)
        axs[0].set_ylabel("share of the recruited fibres")
        axs[0].legend(loc="lower left", fontsize=8.5)
        fig.suptitle("Dorsal vs ventral composition of the recruited fibres as recruitment grows "
                     f"(mean over {dvp[['sub', 'elec']].drop_duplicates().shape[0]} sub x elec; bars = SEM)", fontsize=11)
        savefig(fig, "07d_dv_composition_by_recruitment_level.png")

        # 07e: recruitment curve of each fibre TYPE + V-minus-D gap, cathode (dark gray) vs anode (red)
        fig, axs = plt.subplots(1, 3, figsize=(18, 5.4))
        for a, pol in zip(axs[:2], pols):
            if pol not in mean_.index.get_level_values(0):
                a.axis("off")
                continue
            m, e = mean_.loc[pol], sem_.loc[pol].fillna(0)
            x = np.array(POOL_LEVELS)
            for dv, lbl in (("D", "Dorsal (D) fibres"), ("V", "Ventral (V) fibres")):
                y, ee = m[f"pop_{dv}"].values * 100, e[f"pop_{dv}"].values * 100
                a.plot(x, y, "-o", color=DV_COL[dv], lw=2.2, ms=5, label=lbl)
                a.fill_between(x, y - ee, y + ee, color=DV_COL[dv], alpha=0.2, linewidth=0)
            a.plot([0, 100], [0, 100], "k--", lw=1, label="no type preference")
            a.set_xlim(0, 102)
            a.set_ylim(0, 102)
            a.set_xlabel("% of all depolarisable fibres recruited")
            a.set_ylabel("% of that fibre type recruited")
            a.set_title(pol)
            a.legend(fontsize=8.5, loc="lower right")
        for pol, ls, mk in ((CATH, "-", "o"), (ANO, "--", "s")):
            if pol not in mean_.index.get_level_values(0):
                continue
            gap = dvp[dvp["pol"] == pol].assign(gap=lambda d: (d["pop_V"] - d["pop_D"]) * 100).groupby("level")["gap"]
            c_line = VENTRAL_ADV_COL[pol]
            eb = axs[2].errorbar(gap.mean().index, gap.mean().values, yerr=gap.sem().fillna(0).values,
                               color=c_line, ecolor=c_line, ls=ls, marker=mk, ms=5, lw=2, capsize=3, label=pol)
            eb[0]._keep_color = True
            for art in list(eb[1]) + list(eb[2]):
                art._keep_color = True
        axs[2].axhline(0, color="#6b7280", ls=":", lw=1)
        axs[2].set_xlabel("% of all depolarisable fibres recruited")
        axs[2].set_ylabel("ventral minus dorsal, % of type recruited  (>0: ventral ahead)")
        axs[2].set_title("Ventral advantage: cathode vs anode")
        axs[2].legend(fontsize=8.5)
        fig.suptitle("Which fibre type is recruited first? (dark gray = dorsal, red = ventral)", fontsize=11)
        savefig(fig, "07e_dv_type_recruitment_curves.png")

        # Stop-motion evolution video of "Ventral advantage: cathode vs anode"
        make_ventral_advantage_stopmotion(dvp, levels=POOL_LEVELS)

    # D/V figure v2: per-subject first-root segments + proportional subject x polarity share on FOCUS_ELEC
    fig2, ax2 = plt.subplots(2, 2, figsize=(15, 9))
    sub_seg = cond.groupby(["sub", "first_seg"]).size().unstack(fill_value=0).reindex(index=SUBS, columns=SEGS, fill_value=0)
    x_seg = np.arange(len(SEGS))
    w_s = 0.8 / max(len(SUBS), 1)
    for idx_s, s in enumerate(SUBS):
        ax2[0, 0].bar(x_seg + (idx_s - (len(SUBS) - 1) / 2) * w_s, sub_seg.loc[s].values, width=w_s * 0.92,
                      color=SUB_COL[s], edgecolor="k", linewidth=0.35, label=f"Sub {s}")
    ax2[0, 0].set_xticks(x_seg)
    ax2[0, 0].set_xticklabels(SEGS)
    ax2[0, 0].set_ylabel("# conditions")
    ax2[0, 0].set_title("First-root segment per participant (all electrodes)")
    ax2[0, 0].legend(fontsize=8)

    fe_cond = cond[cond["elec"] == FOCUS_ELEC]
    pairs_sp = [(s, pol) for s in SUBS for pol in (CATH, ANO)]
    sp_cnt = pd.DataFrame(0.0, index=SEGS, columns=[f"{s}_{'C' if pol == CATH else 'A'}" for s, pol in pairs_sp])
    for _, row_c in fe_cond.iterrows():
        col_key = f"{row_c['sub']}_{'C' if row_c['pol'] == CATH else 'A'}"
        if row_c["first_seg"] in sp_cnt.index and col_key in sp_cnt.columns:
            sp_cnt.loc[row_c["first_seg"], col_key] += 1.0
    totals = sp_cnt.sum(axis=1)
    prop_sp = sp_cnt.div(totals.replace(0, np.nan), axis=0).fillna(0.0)
    bottom_p = np.zeros(len(SEGS))
    for s, pol in pairs_sp:
        ck = f"{s}_{'C' if pol == CATH else 'A'}"
        vals = prop_sp[ck].values
        hatch = "//" if pol == ANO else None
        ax2[0, 1].bar(x_seg, vals, bottom=bottom_p, width=0.58, color=SUB_COL[s],
                      edgecolor="k", linewidth=0.5, hatch=hatch, alpha=0.9)
        bottom_p += vals
    for xi, tot in enumerate(totals.values):
        if tot > 0:
            ax2[0, 1].text(xi, 1.02, f"n={int(tot)}", ha="center", va="bottom", fontsize=7.5)
    ax2[0, 1].set_xticks(x_seg)
    ax2[0, 1].set_xticklabels(SEGS)
    ax2[0, 1].set_ylim(0, 1.15)
    ax2[0, 1].set_ylabel("proportional share of segment conditions")
    ax2[0, 1].set_title(f"{FOCUS_ELEC} first-root segment: proportional share by Sub & Polarity (plain=Cathode, //=Anode)")
    handles_sp = [Patch(facecolor=SUB_COL[s], edgecolor="k", label=f"Sub {s}") for s in SUBS] + [
        Patch(facecolor="#d1d5db", edgecolor="k", hatch=None, label=CATH),
        Patch(facecolor="#d1d5db", edgecolor="k", hatch="//", label=ANO),
    ]
    ax2[0, 1].legend(handles=handles_sp, fontsize=7, ncol=2)

    fe_sp_pol = fe_cond.groupby(["sub", "pol", "first_seg"]).size().unstack(fill_value=0).reindex(columns=SEGS, fill_value=0)
    x_sp = np.arange(len(SUBS) * 2)
    sp_labels = [f"{s}\n{'C' if pol == CATH else 'A'}" for s in SUBS for pol in (CATH, ANO)]
    bot_sp = np.zeros(len(x_sp))
    seg_cmap = plt.cm.tab20(np.linspace(0, 0.9, max(len(SEGS), 1)))
    for sg_i, sg in enumerate(SEGS):
        sg_vals = []
        for s in SUBS:
            for pol in (CATH, ANO):
                sg_vals.append(fe_sp_pol.loc[(s, pol), sg] if (s, pol) in fe_sp_pol.index else 0)
        sg_arr = np.array(sg_vals, float)
        ax2[1, 0].bar(x_sp, sg_arr, bottom=bot_sp, width=0.6, color=seg_cmap[sg_i], edgecolor="k", linewidth=0.35, label=sg)
        bot_sp += sg_arr
    ax2[1, 0].set_xticks(x_sp)
    ax2[1, 0].set_xticklabels(sp_labels, fontsize=7.5)
    ax2[1, 0].set_ylabel("# first-root occurrences")
    ax2[1, 0].set_title(f"{FOCUS_ELEC} segment breakdown per participant & polarity")
    ax2[1, 0].legend(fontsize=7, ncol=3)

    all_sp_cnt = pd.DataFrame(0.0, index=SEGS, columns=[f"{s}_{'C' if pol == CATH else 'A'}" for s, pol in pairs_sp])
    for _, row_c in cond.iterrows():
        col_key = f"{row_c['sub']}_{'C' if row_c['pol'] == CATH else 'A'}"
        if row_c["first_seg"] in all_sp_cnt.index and col_key in all_sp_cnt.columns:
            all_sp_cnt.loc[row_c["first_seg"], col_key] += 1.0
    all_tot = all_sp_cnt.sum(axis=1)
    all_prop = all_sp_cnt.div(all_tot.replace(0, np.nan), axis=0).fillna(0.0)
    bot_all = np.zeros(len(SEGS))
    for s, pol in pairs_sp:
        ck = f"{s}_{'C' if pol == CATH else 'A'}"
        vals = all_prop[ck].values
        ax2[1, 1].bar(x_seg, vals, bottom=bot_all, width=0.58, color=SUB_COL[s],
                      edgecolor="k", linewidth=0.5, hatch="//" if pol == ANO else None, alpha=0.9)
        bot_all += vals
    for xi, tot in enumerate(all_tot.values):
        if tot > 0:
            ax2[1, 1].text(xi, 1.02, f"n={int(tot)}", ha="center", va="bottom", fontsize=7.5)
    ax2[1, 1].set_xticks(x_seg)
    ax2[1, 1].set_xticklabels(SEGS)
    ax2[1, 1].set_ylim(0, 1.15)
    ax2[1, 1].set_ylabel("proportional share of segment conditions")
    ax2[1, 1].set_title("All electrodes: proportional share by Sub & Polarity (plain=Cathode, //=Anode)")
    savefig(fig2, "07_dorsal_ventral_v2.png")

    # 07b: literal "Segment of the first root recruited" plot for each individual electrode on one panel
    n_el = len(ELECS)
    ncols_7b = min(4, max(n_el, 1))
    nrows_7b = int(np.ceil(n_el / ncols_7b))
    fig_7b, axes_7b = plt.subplots(nrows_7b, ncols_7b, figsize=(4.2 * ncols_7b, 3.6 * nrows_7b), squeeze=False)
    for idx_e, el in enumerate(ELECS):
        ax_e = axes_7b[idx_e // ncols_7b, idx_e % ncols_7b]
        fr_e = cond[cond["elec"] == el].groupby(["pol", "first_seg"]).size().unstack(fill_value=0).reindex(
            index=[CATH, ANO], columns=SEGS, fill_value=0)
        for k, pol in enumerate((CATH, ANO)):
            ax_e.bar(np.arange(len(SEGS)) + (k - 0.5) * 0.38, fr_e.loc[pol].values, width=0.36,
                     color=COL[pol], edgecolor="k", linewidth=0.3, label=pol)
        ax_e.set_xticks(range(len(SEGS)))
        ax_e.set_xticklabels(SEGS, fontsize=8)
        ax_e.set_title(f"{el}", fontsize=9.5)
        if idx_e % ncols_7b == 0:
            ax_e.set_ylabel("# conditions")
        if idx_e == 0:
            ax_e.legend(fontsize=7.5)
    for idx_e in range(n_el, nrows_7b * ncols_7b):
        axes_7b[idx_e // ncols_7b, idx_e % ncols_7b].axis("off")
    fig_7b.suptitle("Segment of the first root recruited — per electrode", fontsize=11)
    savefig(fig_7b, "07b_segment_first_root_per_electrode.png")

    # 07c: literal "Segment of the first root recruited" plot, with each bar divided per subject
    fig_7c, ax_7c = plt.subplots(figsize=(9, 4.8))
    fr_sub = cond.groupby(["pol", "first_seg", "sub"]).size().unstack(fill_value=0)
    for k, pol in enumerate((CATH, ANO)):
        x_pos = np.arange(len(SEGS)) + (k - 0.5) * 0.38
        bot_s = np.zeros(len(SEGS))
        for s in SUBS:
            vals_s = []
            for sg in SEGS:
                if (pol, sg) in fr_sub.index and s in fr_sub.columns:
                    vals_s.append(fr_sub.loc[(pol, sg), s])
                else:
                    vals_s.append(0)
            arr_s = np.array(vals_s, float)
            hatch = "//" if pol == ANO else None
            ax_7c.bar(x_pos, arr_s, bottom=bot_s, width=0.36, color=SUB_COL[s],
                    edgecolor="k", linewidth=0.4, hatch=hatch)
            bot_s += arr_s
    ax_7c.set_xticks(range(len(SEGS)))
    ax_7c.set_xticklabels(SEGS)
    ax_7c.set_ylabel("# conditions")
    ax_7c.set_title("Segment of the first root recruited (divided per subject; plain=Cathode, //=Anode)")
    handles_7c = [Patch(facecolor=SUB_COL[s], edgecolor="k", label=f"Sub {s}") for s in SUBS] + [
        Patch(facecolor="#d1d5db", edgecolor="k", hatch=None, label=CATH),
        Patch(facecolor="#d1d5db", edgecolor="k", hatch="//", label=ANO),
    ]
    ax_7c.legend(handles=handles_7c, fontsize=8, ncol=2)
    savefig(fig_7c, "07c_segment_first_root_by_subject.png")

    # segmental profile (y axis flipped upside down as requested)
    rt = roots[np.isfinite(roots["thr80"])].copy()
    rt["excess"] = np.log2(rt["thr80"] / rt.groupby(["sub", "elec", "pol"])["thr80"].transform("min"))
    fig, axes = plt.subplots(1, len(SUBS) + 1, figsize=(5 * (len(SUBS) + 1), 4.5), squeeze=False)
    for a, s in zip(axes[0], SUBS):
        for pol in (CATH, ANO):
            for dv, ls in (("D", "-"), ("V", "--")):
                q = rt[(rt["sub"] == s) & (rt["pol"] == pol) & (rt["DV"] == dv)].groupby("seg")["excess"].agg(["mean", "sem"])
                q = q.reindex(SEGS)
                a.errorbar(range(len(SEGS)), q["mean"], yerr=q["sem"], color=COL[pol], ls=ls, marker="o", ms=4, capsize=2)
        a.set_xticks(range(len(SEGS)))
        a.set_xticklabels(SEGS)
        a.set_title(f"Sub {s}")
        a.set_ylabel("log2(thr80 / best root of the condition)")
        a.invert_yaxis()
    axes[0, 0].legend(handles=[Line2D([0], [0], color=COL[CATH], label="cathode"), Line2D([0], [0], color=COL[ANO], label="anode"),
                               Line2D([0], [0], color="k", label="dorsal"), Line2D([0], [0], color="k", ls="--", label="ventral")],
                      fontsize=7)
    a = axes[0, -1]
    bx = [rpm.loc[rpm["seg"] == sg, "lr80"].values for sg in SEGS]
    a.boxplot([b if len(b) else [np.nan] for b in bx], showfliers=False)
    a.set_xticks(range(1, len(SEGS) + 1))
    a.set_xticklabels(SEGS)
    a.axhline(0, color="k", ls="--")
    a.set_title("Polarity preference by segment")
    a.set_ylabel("log2(thr_C / thr_A)")
    a.invert_yaxis()
    kwp = stats.kruskal(*[b for b in bx if len(b) > 1]) if sum(len(b) > 1 for b in bx) > 1 else None
    if kwp:
        say(f"\nKruskal-Wallis of root polarity preference across segments: H = {kwp.statistic:.1f}, p = {fp(kwp.pvalue)}")
    savefig(fig, "08_segmental_profile.png")

    # lateralisation
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for pol, off in ((CATH, -0.15), (ANO, 0.15)):
        for s in SUBS:
            q = cond[(cond["pol"] == pol) & (cond["sub"] == s)]
            ax[0].scatter([ELECS.index(e) + off for e in q["elec"]], q["LI_ln_R_over_L"], color=COL[pol],
                          marker=SUB_MARK[s], s=40, edgecolors="k", linewidths=0.4, alpha=0.85)
    ax[0].axhline(0, color="k", ls="--")
    ax[0].set_xticks(range(len(ELECS)))
    ax[0].set_xticklabels(ELECS)
    ax[0].set_ylabel("ln(thr best R root / thr best L root)  (>0 left easier)")
    ax[0].set_title("Laterality of recruitment (blue cathode, red anode)")
    if len(ips):
        ip = ips.groupby("pol")["first_is_ipsi"].agg(["mean", "count"]).reindex([CATH, ANO])
        ax[1].bar([0, 1], ip["mean"], color=[COL[CATH], COL[ANO]], edgecolor="k")
        for k, (m_, n_) in enumerate(zip(ip["mean"], ip["count"])):
            ax[1].text(k, m_ + 0.02, f"n={n_}", ha="center")
        ax[1].axhline(0.5, color="k", ls="--")
        ax[1].set_xticks([0, 1])
        ax[1].set_xticklabels([CATH, ANO])
        ax[1].set_ylim(0, 1.1)
        ax[1].set_title("First root ipsilateral to lateral electrodes (E4-E7)")
    savefig(fig, "09_lateralisation.png")

    # flower maps
    fig, axes = plt.subplots(3, len(SUBS), figsize=(4.6 * len(SUBS), 11), squeeze=False)
    for j, s in enumerate(SUBS):
        cs = cond[cond["sub"] == s]
        base_ = cs["thr_min80"].min()
        for i, (title, fn, cmap, vmin, vmax) in enumerate([
                ("cathode thr80", lambda e: cs[(cs["elec"] == e) & (cs["pol"] == CATH)], "magma_r", 0, None),
                ("anode thr80", lambda e: cs[(cs["elec"] == e) & (cs["pol"] == ANO)], "magma_r", 0, None),
                ("log2(thr_C/thr_A)", None, "RdBu_r", None, None)]):
            a = axes[i, j]
            xs, ys, vs, labs = [], [], [], []
            for e in ELECS:
                x, y = ELEC_POS.get(e, (0, 0))
                if fn is not None:
                    r_ = fn(e)
                    v = np.log2(r_["thr_min80"].iat[0] / base_) if len(r_) else np.nan
                    lab = r_["first_root"].iat[0] if len(r_) else ""
                else:
                    rc, ra = cs[(cs["elec"] == e) & (cs["pol"] == CATH)], cs[(cs["elec"] == e) & (cs["pol"] == ANO)]
                    v = np.log2(rc["thr_min80"].iat[0] / ra["thr_min80"].iat[0]) if len(rc) and len(ra) else np.nan
                    lab = ""
                xs.append(x); ys.append(y); vs.append(v); labs.append(f"{e}\n{lab}\n{v:+.1f}" if np.isfinite(v) else e)
            vv = np.array(vs, float)
            lim = np.nanmax(np.abs(vv)) if cmap == "RdBu_r" and np.isfinite(vv).any() else None
            sc = a.scatter(xs, ys, c=vv, s=2600, cmap=cmap, vmin=-lim if lim else vmin, vmax=lim if lim else None,
                           edgecolors="k")
            for x, y, t in zip(xs, ys, labs):
                a.text(x, y, t, ha="center", va="center", fontsize=7)
            a.set_xlim(-1.7, 1.7)
            a.set_ylim(-1.7, 1.7)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"Sub {s}: {title}", fontsize=9)
    fig.suptitle("Flower montage: text = electrode / first root / value (edit ELEC_POS if the layout differs)", fontsize=10)
    savefig(fig, "10_flower_maps.png")

    # flower maps v2: Cathode vs Anode thr80 heatmaps on shared color scale + colorbar
    fig_f2, axes_f2 = plt.subplots(2, len(SUBS), figsize=(5.0 * len(SUBS), 8.2), squeeze=False)
    global_min = cond["thr_min80"].min()
    all_vals_f2 = []
    for s in SUBS:
        cs = cond[cond["sub"] == s]
        for pol in (CATH, ANO):
            for e in ELECS:
                r_ = cs[(cs["elec"] == e) & (cs["pol"] == pol)]
                if len(r_) and np.isfinite(r_["thr_min80"].iat[0]) and np.isfinite(global_min) and global_min > 0:
                    all_vals_f2.append(np.log2(r_["thr_min80"].iat[0] / global_min))
    f2_vmin = 0.0
    f2_vmax = float(np.nanmax(all_vals_f2)) if len(all_vals_f2) else 1.0
    last_sc = None
    for i, pol in enumerate((CATH, ANO)):
        for j, s in enumerate(SUBS):
            cs = cond[(cond["sub"] == s) & (cond["pol"] == pol)]
            a = axes_f2[i, j]
            xs, ys, vs, labs = [], [], [], []
            for e in ELECS:
                x, y = ELEC_POS.get(e, (0, 0))
                r_ = cs[cs["elec"] == e]
                if len(r_) and np.isfinite(r_["thr_min80"].iat[0]) and np.isfinite(global_min) and global_min > 0:
                    v = np.log2(r_["thr_min80"].iat[0] / global_min)
                    lab = r_["first_root"].iat[0]
                    txt = f"{e}\n{lab}\n{v:.1f}"
                else:
                    v = np.nan
                    txt = e
                xs.append(x); ys.append(y); vs.append(v); labs.append(txt)
            last_sc = a.scatter(xs, ys, c=np.array(vs, float), s=2700, cmap="RdBu_r",
                                vmin=f2_vmin, vmax=f2_vmax, edgecolors="k", linewidths=0.8)
            for x, y, t in zip(xs, ys, labs):
                a.text(x, y, t, ha="center", va="center", fontsize=7.5, color="k")
            a.set_xlim(-1.7, 1.7)
            a.set_ylim(-1.7, 1.7)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"Sub {s} - {pol}", fontsize=9.5)
    if last_sc is not None:
        cbar_ax = fig_f2.add_axes([0.92, 0.14, 0.018, 0.72])
        fig_f2.colorbar(last_sc, cax=cbar_ax, label="log2(thr80 / global min thr80)")
    fig_f2.suptitle("Flower montage v2: Cathode vs Anode thr80 (shared color scale across subjects & polarities)", fontsize=10.5)
    fig_f2.savefig(FIG_DIR / "10_flower_maps_v2.png", dpi=200, bbox_inches="tight", transparent=TRANSPARENT_BG)
    say("  saved figures/10_flower_maps_v2.png")
    _save_dark_variant(fig_f2, "10_flower_maps_v2.png", tight=False)
    plt.close(fig_f2)

    # flower maps v3: direct min threshold (thr_min80, in mA if calibrated) with shared colorbar
    fig_f3, axes_f3 = plt.subplots(2, len(SUBS), figsize=(5.0 * len(SUBS), 8.2), squeeze=False)
    all_vals_f3 = thr_scale(cond["thr_min80"].dropna().values)
    f3_vmin = float(np.nanmin(all_vals_f3)) if len(all_vals_f3) else 0.0
    f3_vmax = min(float(np.nanmax(all_vals_f3)), 420.0) if len(all_vals_f3) else 420.0
    last_sc3 = None
    val_fmt = "{:.1f}" if MA_PER_THR_PROXY is not None else "{:.2f}"
    for i, pol in enumerate((CATH, ANO)):
        for j, s in enumerate(SUBS):
            cs = cond[(cond["sub"] == s) & (cond["pol"] == pol)]
            a = axes_f3[i, j]
            xs, ys, vs, labs = [], [], [], []
            for e in ELECS:
                x, y = ELEC_POS.get(e, (0, 0))
                r_ = cs[cs["elec"] == e]
                if len(r_) and np.isfinite(r_["thr_min80"].iat[0]):
                    v = float(thr_scale(r_["thr_min80"].iat[0]))
                    lab = r_["first_root"].iat[0]
                    txt = f"{e}\n{lab}\n" + val_fmt.format(v)
                else:
                    v = np.nan
                    txt = e
                xs.append(x); ys.append(y); vs.append(v); labs.append(txt)
            last_sc3 = a.scatter(xs, ys, c=np.array(vs, float), s=2700, cmap="RdBu_r",
                                 vmin=f3_vmin, vmax=f3_vmax, edgecolors="k", linewidths=0.8)
            for x, y, t in zip(xs, ys, labs):
                a.text(x, y, t, ha="center", va="center", fontsize=7.5, color="k")
            a.set_xlim(-1.7, 1.7)
            a.set_ylim(-1.7, 1.7)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"Sub {s} - {pol}", fontsize=9.5)
    if last_sc3 is not None:
        cbar_ax3 = fig_f3.add_axes([0.92, 0.14, 0.018, 0.72])
        fig_f3.colorbar(last_sc3, cax=cbar_ax3, label=thr_unit_label("min thr80"))
    fig_f3.suptitle(f"Flower montage v3: min thr80 ({thr_unit_label('scale')}, shared colorbar)", fontsize=10.5)
    fig_f3.savefig(FIG_DIR / "10_flower_maps_v3.png", dpi=200, bbox_inches="tight", transparent=TRANSPARENT_BG)
    say("  saved figures/10_flower_maps_v3.png")
    _save_dark_variant(fig_f3, "10_flower_maps_v3.png", tight=False)
    plt.close(fig_f3)

    # flower maps v4: same as v3, with Dorsal (D) solid-filled and Ventral (V) hatched + dashed border,
    # and circle contour matching the fill color instead of black
    fig_f4, axes_f4 = plt.subplots(2, len(SUBS), figsize=(5.0 * len(SUBS), 8.2), squeeze=False)
    cmap_f4 = plt.get_cmap("RdBu_r")
    norm_f4 = matplotlib.colors.Normalize(vmin=f3_vmin, vmax=f3_vmax)
    sm_f4 = matplotlib.cm.ScalarMappable(cmap=cmap_f4, norm=norm_f4)
    sm_f4.set_array([])
    circle_r = 0.36
    empty_col = "#e5e7eb"
    for i, pol in enumerate((CATH, ANO)):
        for j, s in enumerate(SUBS):
            cs = cond[(cond["sub"] == s) & (cond["pol"] == pol)]
            a = axes_f4[i, j]
            for e in ELECS:
                x, y = ELEC_POS.get(e, (0, 0))
                r_ = cs[cs["elec"] == e]
                if len(r_) and np.isfinite(r_["thr_min80"].iat[0]):
                    v = float(thr_scale(r_["thr_min80"].iat[0]))
                    lab = r_["first_root"].iat[0]
                    dv_type = r_["first_DV"].iat[0]
                    txt = f"{e}\n{lab}\n" + val_fmt.format(v)
                    facecolor = cmap_f4(norm_f4(v))
                    is_ventral = (dv_type == "V")
                    circ = matplotlib.patches.Circle(
                        (x, y), radius=circle_r,
                        facecolor=facecolor,
                        edgecolor=facecolor,
                        linewidth=1.3 if is_ventral else 0.9,
                        linestyle="--" if is_ventral else "-",
                        hatch="///" if is_ventral else None,
                        zorder=2,
                    )
                    circ._keep_color = True
                    a.add_patch(circ)
                    a.text(x, y, txt, ha="center", va="center", fontsize=7.5, color="k", zorder=3,
                           bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.72, edgecolor="none") if is_ventral else None)
                else:
                    circ = matplotlib.patches.Circle((x, y), radius=circle_r, facecolor=empty_col,
                                                     edgecolor=empty_col, linewidth=0.8, zorder=2)
                    circ._keep_color = True
                    a.add_patch(circ)
                    a.text(x, y, e, ha="center", va="center", fontsize=7.5, color="k", zorder=3)
            a.set_xlim(-1.7, 1.7)
            a.set_ylim(-1.7, 1.7)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"Sub {s} - {pol}", fontsize=9.5)
    cbar_ax4 = fig_f4.add_axes([0.92, 0.14, 0.018, 0.72])
    fig_f4.colorbar(sm_f4, cax=cbar_ax4, label=thr_unit_label("min thr80"))
    fig_f4.legend(
        handles=[
            Patch(facecolor="#d1d5db", edgecolor="#d1d5db", linestyle="-", linewidth=0.9, label="Dorsal first (D): solid fill"),
            Patch(facecolor="#d1d5db", edgecolor="#d1d5db", linestyle="--", linewidth=1.3, hatch="///", label="Ventral first (V): hatched & dashed"),
        ],
        loc="lower center", ncol=2, frameon=True, facecolor="white", fontsize=8.5, bbox_to_anchor=(0.48, 0.02)
    )
    fig_f4.suptitle(f"Flower montage v4: min thr80 ({thr_unit_label('scale')}, solid = Dorsal D, hatched/dashed = Ventral V)", fontsize=10.5)
    fig_f4.savefig(FIG_DIR / "10_flower_maps_v4.png", dpi=200, bbox_inches="tight", transparent=TRANSPARENT_BG)
    say("  saved figures/10_flower_maps_v4.png")
    _save_dark_variant(fig_f4, "10_flower_maps_v4.png", tight=False)
    plt.close(fig_f4)

    # variability figure
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    if eta is not None:
        eta.plot(kind="barh", ax=ax[0, 0], color="#475569", edgecolor="k")
        ax[0, 0].set_xlabel("% of total variance in root polarity preference")
        ax[0, 0].tick_params(axis="y", labelsize=7)
    ax[0, 0].set_title("Variance decomposition (intra: root/segment/electrode; inter: subject)")
    labs, vals = [], []
    for k, dct in mc.items():
        for pr, v in dct.items():
            labs.append(f"{k}\nsub{pr}")
            vals.append(v)
    ax[0, 1].bar(range(len(vals)), vals, color="#0d9488", edgecolor="k")
    ax[0, 1].set_xticks(range(len(vals)))
    ax[0, 1].set_xticklabels(labs, rotation=70, fontsize=6, ha="right")
    ax[0, 1].axhline(0, color="k")
    ax[0, 1].set_ylabel("Spearman rho between subjects")
    ax[0, 1].set_title("Are maps conserved across subjects?")
    ax[1, 0].bar(range(len(iccs)), list(iccs.values()), color="#7c3aed", edgecolor="k")
    ax[1, 0].set_xticks(range(len(iccs)))
    ax[1, 0].set_xticklabels(list(iccs.keys()), rotation=30, fontsize=7, ha="right")
    ax[1, 0].set_ylabel("ICC(1) by subject")
    ax[1, 0].set_title("Between-subject share of variance")
    for i, s in enumerate(SUBS):
        for k, q in enumerate(LEVELS):
            v = np.log(pcs[q][CATH] / pcs[q][ANO]).replace([np.inf, -np.inf], np.nan).dropna()
            v = v[v.index.get_level_values("sub") == s]
            if len(v) > 1:
                m_, (lo_, hi_) = v.mean(), boot_ci(v.values)
                ax[1, 1].errorbar(k + (i - (len(SUBS) - 1) / 2) * 0.15, np.exp(m_), yerr=[[np.exp(m_) - np.exp(lo_)], [np.exp(hi_) - np.exp(m_)]],
                                  fmt=SUB_MARK[s], color=SUB_COL[s], capsize=3, ms=7, mec="k")
    ax[1, 1].axhline(1, color="#6b7280", ls="--")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_xticks(range(len(LEVELS)))
    ax[1, 1].set_xticklabels([f"{q}%" for q in LEVELS])
    ax[1, 1].set_ylabel("cathodic / anodic thr (mean, 95% CI over electrodes)")
    ax[1, 1].set_title("Polarity effect per subject")
    legend_subs(ax[1, 1])
    savefig(fig, "11_variability.png")

    # diameter check
    if fib["diam"].notna().any():
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        sm_ = fib.sample(min(len(fib), 15000), random_state=1)
        ax[0].scatter(sm_["diam"], sm_["peak_C"], s=3, alpha=0.25, color=COL[CATH])
        ax[0].scatter(sm_["diam"], sm_["peak_A"], s=3, alpha=0.25, color=COL[ANO])
        ax[0].set(xlabel="fibre diameter (um)", ylabel="depolarising peak AF", yscale="log",
                  title="Peak AF vs diameter (blue cathode, red anode)")
        ok = sm_.dropna(subset=["lr_thr", "diam"])
        for dv, c in (("D", "#595959"), ("V", "#ED2939")):
            q = ok[ok["DV"] == dv]
            ax[1].scatter(q["diam"], q["lr_thr"], s=3, alpha=0.25, color=c, label=dv)
        rho = stats.spearmanr(ok["diam"], ok["lr_thr"])[0] if len(ok) > 5 else np.nan
        ax[1].set(xlabel="diameter (um)", ylabel="log2(thr_C / thr_A)", title=f"Polarity preference vs diameter (rho = {rho:+.2f})")
        ax[1].axhline(0, color="k", ls="--")
        ax[1].legend()
        dd = roots.dropna(subset=["diam_med"])
        ax[2].hist([dd.loc[dd["DV"] == "D", "diam_med"], dd.loc[dd["DV"] == "V", "diam_med"]], bins=25,
                   color=["#595959", "#ED2939"], label=["D", "V"])
        ax[2].set(xlabel="median fibre diameter per root (um)", title="Do D and V roots have the same diameters?")
        ax[2].legend()
        say(f"\nDiameter check: Spearman(diameter, polarity preference) = {rho:+.2f}; "
            f"median diam D = {dd.loc[dd['DV']=='D','diam_med'].median():.1f}, V = {dd.loc[dd['DV']=='V','diam_med'].median():.1f} um")
        say("NOTE: the AF alone ignores the diameter dependence of the real SENN threshold; if D and V roots have "
            "different diameters, ratios of AF-based thresholds across D/V are only a first approximation.")
        savefig(fig, "12_diameter_checks.png")

    # ---- E. PCA + cross-subject classifier -----------------------------------------------
    say("\n" + "=" * 78 + "\nD. PCA and leave-one-subject-out polarity decoding (polarity NOT in the features)\n" + "=" * 78)
    feat = cond.copy()
    for q in LEVELS:
        feat[f"ln_thr_min{q}_z"] = zscore_within(feat[f"ln_thr_min{q}"], feat["sub"])
    cols = [f"ln_thr_min{q}_z" for q in LEVELS] + ["SI_ln_V_over_D", "window_ln", "dorsal_weight",
                                                      "n_roots_ge50", "first_is_dorsal", "LI_ln_R_over_L"]
    feat["abs_LI"] = feat["LI_ln_R_over_L"].abs()
    cols[-1] = "abs_LI"
    cols = [c for c in cols if feat[c].isna().mean() < 0.25]
    X = feat[cols].apply(lambda c: c.fillna(c.median()))
    Z = StandardScaler().fit_transform(X)
    k = min(4, len(cols))
    pca = PCA(n_components=k).fit(Z)
    sc = pca.transform(Z)
    load = pd.DataFrame(pca.components_.T, index=cols, columns=[f"PC{i+1}" for i in range(k)])
    say("explained variance %: " + str(np.round(pca.explained_variance_ratio_ * 100, 1)))
    say(load.round(2).to_string())
    sc_df = pd.DataFrame(sc, columns=load.columns, index=feat.index).join(feat[["sub", "elec", "pol"]])
    for pc in load.columns[:2]:
        pv = sc_df.pivot(index=["sub", "elec"], columns="pol", values=pc).dropna()
        paired_report(f"PCA {pc}: anode - cathode", pv[ANO] - pv[CATH], register=False)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    ax[0].bar(range(1, k + 1), pca.explained_variance_ratio_ * 100, color="#334155", edgecolor="k")
    ax[0].set(xlabel="component", ylabel="% variance", title="Scree")
    for _, r in sc_df.iterrows():
        ax[1].scatter(r["PC1"], r["PC2"], c=[COL[r["pol"]]], marker=SUB_MARK[r["sub"]], s=60, edgecolors="k",
                      linewidths=0.4, alpha=0.9)
    scl = np.abs(sc[:, :2]).max()
    for f_, (l1, l2) in zip(load.index, load[["PC1", "PC2"]].values):
        ax[1].arrow(0, 0, l1 * scl * 0.85, l2 * scl * 0.85, color="#374151", head_width=0.05 * scl, length_includes_head=True)
        ax[1].text(l1 * scl * 0.95, l2 * scl * 0.95, f_, fontsize=7, ha="center")
    ax[1].axhline(0, color="#9ca3af", ls="--")
    ax[1].axvline(0, color="#9ca3af", ls="--")
    ax[1].set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)",
              title="Condition-level PCA (blue cathode, red anode)")
    legend_subs(ax[1], 7)
    heat(ax[2], load, "Loadings", "RdBu_r", -1, 1, annot=True, fmt="{:.2f}")
    ax[2].set_xticks(range(k))
    savefig(fig, "13_pca.png")

    y = feat["is_anode"].values
    groups = feat["sub"].values
    if len(set(groups)) >= 3:
        logo = LeaveOneGroupOut()
        res, probs = [], np.zeros(len(y))
        for tr, te in logo.split(Z, y, groups):
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], y[tr])
            probs[te] = clf.predict_proba(Z[te])[:, 1]
            auc = roc_auc_score(y[te], probs[te]) if len(set(y[te])) > 1 else np.nan
            res.append((groups[te][0], ((probs[te] > 0.5) == y[te]).mean(), auc))
        say("\nLeave-one-subject-out logistic regression (train on other subjects, decode polarity of the held-out one):")
        for s, acc, auc in res:
            say(f"  held-out sub {s}: accuracy = {acc:.2f}, AUC = {auc:.2f}")
        pooled = roc_auc_score(y, probs)
        say(f"  pooled AUC = {pooled:.2f}  (0.5 = polarity profile does not generalise across subjects)")
        coefs = pd.Series(LogisticRegression(C=1.0, max_iter=1000).fit(Z, y).coef_[0], index=cols).sort_values()
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        ax[0].bar([r[0] for r in res], [r[1] for r in res], color="#0d9488", edgecolor="k", label="accuracy")
        ax[0].plot(range(len(res)), [r[2] for r in res], "ko-", label="AUC")
        ax[0].axhline(0.5, color="r", ls="--")
        ax[0].set(ylim=(0, 1.05), xlabel="held-out subject", title=f"Cross-subject decoding of polarity (pooled AUC {pooled:.2f})")
        ax[0].legend()
        coefs.plot(kind="barh", ax=ax[1], color="#7c3aed", edgecolor="k")
        ax[1].set_title("What distinguishes anodic from cathodic conditions (logit coef, + = anodic)")
        savefig(fig, "14_cross_subject_decoding.png")

    # ---- F. wrap-up: Holm + forest -----------------------------------------------------------
    say("\n" + "=" * 78 + "\nHolm correction over the PRIMARY paired tests (sign-flip p)\n" + "=" * 78)
    hp = holm(PV)
    for kx, v in hp.items():
        say(f"  {kx:<70s} p = {fp(PV[kx]):>6s}  Holm p = {fp(v)}")
    tab = pd.DataFrame(ROWS)
    tab["p_holm_primary"] = tab["test"].map(hp)
    tab.to_csv(TAB_DIR / "paired_tests.csv", index=False)
    t2 = tab.dropna(subset=["dz"]).iloc[::-1]
    if len(t2):
        fig, ax = plt.subplots(figsize=(11, 0.34 * len(t2) + 2))
        yy = np.arange(len(t2))
        ax.errorbar(t2["dz"], yy, xerr=[t2["dz"] - t2["dz_lo"], t2["dz_hi"] - t2["dz"]], fmt="none", ecolor="#6b7280")
        ax.scatter(t2["dz"], yy, c=np.where(t2["primary"], "#dc2626", "#2563eb"), s=45, zorder=3, edgecolors="k")
        ax.axvline(0, color="k")
        ax.set_yticks(yy)
        ax.set_yticklabels([t[:70] for t in t2["test"]], fontsize=7)
        ax.set_xlabel("standardised paired effect dz (mean/SD) with 95% bootstrap CI")
        ax.set_title("Forest plot of all paired tests (red = primary family, Holm-corrected)")
        savefig(fig, "15_forest_all_tests.png")

    # ---- G. Threshold Amplitude (80%) by Polarity per Subject + sig brackets ----
    CATH_GRAY = "#64748b"
    CATH_GRAY_EDGE = "#334155"
    ANO_BRICK = "#b22222"
    ANO_BRICK_EDGE = "#7f1d1d"

    fig_tp, ax_tp = plt.subplots(figsize=(7.5, 6.2))
    fig_tp.patch.set_alpha(0.0)
    ax_tp.set_facecolor("none")

    def _p_stars(p):
        if p is None or (isinstance(p, float) and np.isnan(p)):
            return None
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return None

    def _add_bracket(ax_, x1, x2, y_log, h_log, text, lw=1.3, fs=9.5):
        y0 = 10 ** y_log
        y1 = 10 ** (y_log + h_log)
        ln, = ax_.plot([x1, x1, x2, x2], [y0, y1, y1, y0], color="#1e293b", lw=lw, clip_on=False)
        tx = ax_.text(
            0.5 * (x1 + x2),
            10 ** (y_log + h_log * 1.12),
            text,
            ha="center",
            va="bottom",
            fontsize=fs,
            fontweight="bold",
            color="#0f172a",
        )
        return ln, tx

    pc80 = pcs[80].dropna()
    all_y_vals = []
    sub_centers = []
    for idx_s, s in enumerate(SUBS):
        sub_df = pc80[pc80.index.get_level_values("sub") == s]
        x_c, x_a = idx_s - 0.16, idx_s + 0.16
        sub_centers.append((s, idx_s, x_c, x_a))
        c_vals = thr_scale(sub_df[CATH].values.astype(float))
        a_vals = thr_scale(sub_df[ANO].values.astype(float))
        all_y_vals.extend(c_vals[c_vals > 0])
        all_y_vals.extend(a_vals[a_vals > 0])

        sc_c = ax_tp.scatter(
            np.full(len(c_vals), x_c),
            c_vals,
            s=75,
            color=CATH_GRAY,
            marker="o",
            edgecolors=CATH_GRAY_EDGE,
            linewidths=1.0,
            zorder=4,
        )
        sc_c._keep_color = True

        sc_a = ax_tp.scatter(
            np.full(len(a_vals), x_a),
            a_vals,
            s=75,
            color=ANO_BRICK,
            marker="s",
            edgecolors=ANO_BRICK_EDGE,
            linewidths=1.0,
            zorder=4,
        )
        sc_a._keep_color = True

        if len(c_vals) and len(a_vals):
            m_c = np.exp(np.log(c_vals).mean())
            m_a = np.exp(np.log(a_vals).mean())
            ax_tp.plot([x_c, x_a], [m_c, m_a], color="#475569", lw=2.2, zorder=5)

    ax_tp.set_yscale("log")
    ax_tp.set_xticks(range(len(SUBS)))
    ax_tp.set_xticklabels([f"Sub {s}" for s in SUBS], fontsize=10.5, color="#1e293b")
    ax_tp.set_ylabel(
        f"80% Recruitment Amplitude ({'mA' if MA_PER_THR_PROXY is not None else '1/AF proxy'}, log scale)",
        fontsize=10.5,
        color="#1e293b",
    )
    ax_tp.set_title("Threshold Amplitude by Polarity", fontsize=12.5, pad=18, color="#0f172a")

    if len(all_y_vals):
        log_min = np.floor(np.log10(np.min(all_y_vals)) * 10) / 10
        step_h = 0.11
        max_bracket_top = np.log10(np.max(all_y_vals))

        # Only draw brackets for statistically significant (p < 0.05) within-subject differences
        for s, _, x_c, x_a in sub_centers:
            sub_df = pc80[pc80.index.get_level_values("sub") == s]
            c_vals = thr_scale(sub_df[CATH].values.astype(float))
            a_vals = thr_scale(sub_df[ANO].values.astype(float))
            if len(c_vals) >= 2 and len(a_vals) >= 2:
                diff_log = np.log(c_vals / a_vals)
                p_sub = sign_flip_test(diff_log)
                stars = _p_stars(p_sub)
                if stars is not None:
                    y_b = max(np.log10(np.max(c_vals)), np.log10(np.max(a_vals))) + 0.05
                    _add_bracket(ax_tp, x_c, x_a, y_b, step_h * 0.55, stars, lw=1.2, fs=9.5)
                    max_bracket_top = max(max_bracket_top, y_b + step_h * 1.25)

        ax_tp.set_ylim(10 ** log_min, 10 ** (max_bracket_top + 0.08))

    h_cath = Line2D(
        [0], [0], marker="o", color="w", markerfacecolor=CATH_GRAY,
        markeredgecolor=CATH_GRAY_EDGE, markersize=8, label=CATH,
    )
    h_cath._keep_color = True
    h_ano = Line2D(
        [0], [0], marker="s", color="w", markerfacecolor=ANO_BRICK,
        markeredgecolor=ANO_BRICK_EDGE, markersize=8, label=ANO,
    )
    h_ano._keep_color = True

    ax_tp.legend(
        handles=[h_cath, h_ano],
        loc="lower right",
        frameon=False,
        fontsize=8.5,
    )
    savefig(fig_tp, "16_threshold_amplitude_by_polarity_subjects.png")

    (OUT_DIR / "gaf_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
    say(f"\nDone. Report: {OUT_DIR/'gaf_report.txt'} | tables: {TAB_DIR} | figures: {FIG_DIR} | dark slides: {FIG_DARK_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("TSCS_DATA", str(Path.home() / "Desktop" / "TSCS" / "DATA")))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reload", action="store_true", help="re-parse the CSVs even if a cache exists")
    ap.add_argument("--no-mixed", action="store_true", help="skip the (slow) root-level mixed models")
    a = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    run(a.base, a.workers, a.reload, a.no_mixed)