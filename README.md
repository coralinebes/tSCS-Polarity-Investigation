# TSCS GAF Analysis & Visualization Pipeline

A Python toolkit for analyzing **Transcutaneous Spinal Cord Stimulation (TSCS)** Generalized Activating Function (GAF) simulation outputs. It evaluates **anodic (+) vs. cathodic (-)** polarity effects at the fiber, root, and condition levels, generates 7-electrode flower-montage radar plots, and stitches stop-motion frames into MP4/GIF animations.

---

## Table of Contents

1. [Prerequisites & Installation](#prerequisites--installation)
2. [Expected Input Data Format](#expected-input-data-format)
3. [Repository Files](#repository-files)
   - [`run_polarity_analysis.py`](#1-run_polarity_analysispy)
   - [`run_flower_radar_roots.py`](#2-run_flower_radar_rootspy)
   - [`stop_motion_maker.py`](#3-stop_motion_makerpy)
4. [Quick Start Workflow](#quick-start-workflow)
5. [Output Directory Structure](#output-directory-structure)
6. [Key Conventions & Calibration](#key-conventions--calibration)

---

## Prerequisites & Installation

### Python Version
* **Python 3.8+** is recommended.

### Required Dependencies
Install all core packages across the three scripts with:

```bash
pip install numpy pandas scipy matplotlib scikit-learn imageio imageio-ffmpeg pillow
```

### Optional Dependency
For linear mixed-effects models and Type-II ANOVA variance decomposition in `run_polarity_analysis.py`:

```bash
pip install statsmodels
```

---

## Expected Input Data Format

Both analysis scripts automatically discover GAF CSV files using the following directory pattern under your `--base` directory (or the `TSCS_DATA` environment variable; defaults to `~/Desktop/TSCS/DATA`):

```text
<BASE>/
├── TSCS_sub01/
│   └── Results/
│       └── GAF/
│           ├── GAF_E1_typical_test_pulse.csv
│           ├── GAF_E2_typical_test_pulse.csv
│           └── ... (up to E7)
├── TSCS_sub02/
│   └── Results/
│       └── GAF/
│           └── GAF_E*_typical_test_pulse.csv
└── TSCS_sub04/
    └── ...
```

### File & Column Specifications
* **Delimiter:** Comma (`,`) or tab (`\t`) separated (auto-detected).
* **Required Columns:**
  * `Axon`: Fiber identifier matching the regex pattern:
    ```regex
    ^(?P<root>[A-Z]+\d+_[DV][LR])(?:_rlet_(?P<rlet>\d+))?(?:_fibers_(?P<fid>\d+))?
    ```
    *Example:* `C6_DR_rlet_1_fibers_12` → Segment `C6`, Dorsal (`D`), Right (`R`).
  * `AF`: String representation of the Activating Function array (brackets `[` `]` and whitespace-separated floats, e.g., `"[ -0.12 0.45 ... ]"`). Robust to newlines inside cells.
* **Optional Columns** (used by `run_polarity_analysis.py` if present):
  * `Diameter`: Fiber diameter (numeric).
  * `nnodes`, `nodes`, `n2ndist`: Read if present in the CSV header.

### Electrode Layout (Flower Montage)
The scripts expect up to 7 electrodes (`E1`–`E7`) mapped to the following spatial coordinates:
* **Central:** `E1` (top), `E2` (center), `E3` (bottom)
* **Left:** `E4` (upper-left), `E5` (lower-left)
* **Right:** `E6` (upper-right), `E7` (lower-right)

---

## Repository Files

### 1. `run_polarity_analysis.py`
Performs a full fiber-to-condition statistical analysis comparing **cathodic (-)** vs. **anodic (+)** stimulation across all discovered subjects and electrodes.

* **What it does:**
  1. **Parses GAF CSVs in parallel** and caches the parsed fiber table to `gaf_analysis_output/cache_fibers.pkl`.
  2. **Builds hierarchical tables:**
     * `fibers`: one row per fiber (`af_max`, `af_min`, AF shape diagnostics, `lr_thr`).
     * `roots`: one row per `(sub, elec, pol, root)` with recruitment thresholds at 10%, 50%, 80%, 95%, and 100% (`thr10`..`thr100`).
     * `conditions`: one row per `(sub, elec, pol)` with selectivity indices (`SI_ln_V_over_D`), lateralisation index (`LI_ln_R_over_L`), selectivity window, dorsal weight, and co-recruitment counts.
     * `dv_recruitment_by_level.csv`: dorsal vs. ventral composition of the recruited pool from 10% to 100% in 10% increments.
  3. **Runs statistical tests** using `(subject, electrode)` as the unit of inference:
     * Non-parametric sign-flip permutation tests ($N = 20{,}000$), Wilcoxon signed-rank tests, and bootstrap 95% confidence intervals ($N = 5{,}000$).
     * Holm-Bonferroni correction over the primary paired tests.
     * Linear mixed-effects models & variance decomposition (if `statsmodels` is installed and `--no-mixed` is not passed).
     * ICC(1), inter-subject Spearman map correlations, and Kruskal-Wallis heterogeneity tests.
  4. **Multivariate analysis:** Condition-level PCA and leave-one-subject-out logistic regression decoding of polarity.
  5. **Generates 16 figures** (`00_qc_diagnostics.png` through `15_threshold_amplitude_by_polarity_subjects.png`) in both transparent light-ink (`figures/`) and dark-slide white-ink (`figures_dark/`) variants.
* **CLI Arguments:**
  ```bash
  python run_polarity_analysis.py [--base PATH] [--workers 4] [--reload] [--no-mixed]
  ```
  * `--base`: Path to the `DATA` root folder (default: `$TSCS_DATA` or `~/Desktop/TSCS/DATA`).
  * `--workers`: Number of parallel worker processes for CSV parsing (default: `4`).
  * `--reload`: Ignore `cache_fibers.pkl` and re-parse all CSVs.
  * `--no-mixed`: Skip root-level `statsmodels` mixed-effects models.

---

### 2. `run_flower_radar_roots.py`
Generates polar radar plots arranged in the 7-electrode flower montage (`E1`–`E7`) for each `(subject, polarity)` pair, plus optional stop-motion frames across current steps.

* **Plot Layout:**
  * Each electrode circle arranges spinal roots symmetrically around the perimeter: **Top = rostral** (`C3` → `C8`/`T1` toward bottom), **Right = R**, **Left = L**.
  * Radial axis = fraction of fibers recruited per root (guide rings at `10%`, `50%`, `80%`, dashed outer ring at `100%`).
  * Missing data points are marked with an `x` at radius `0.5`.
* **Versions Generated (both light and dark themes):**
  * **`v1`**: Original crimson overlapping polygons with spinal root labels (e.g., `C3_D`, `C3_V`).
  * **`v2`**: Same as `v1`, with dorsal (D) and ventral (V) roots hue-shifted (default `-30°` for ventral).
  * **`v3`**: `v2` coloring, with root labels replaced by approximate arm-muscle labels (`BB`, `TBlg`, `FCR`, `ED`, `FD`, `The`).
  * **`v4`**: Muscle labels, opaque coral-to-blush palette (no D/V color split), fixed at `60, 70, 80, 90, 100 mA`.
* **CLI Arguments:**
  ```bash
  python run_flower_radar_roots.py [--base PATH] [--workers 4] [--min-ma 30] [--max-ma 150] \
    [--n-steps 7] [--dv both|D|V] [--versions v1,v2,v3,v4] [--v-hue-shift -30] \
    [--no-frames] [--frame-versions v1,v2,v3,v4] [--frame-step-ma 10] \
    [--frame-mode single|cumulative] [--frame-dpi 150]
  ```
  * `--dv`: Plot both dorsal & ventral (`both`), dorsal only (`D`), or ventral only (`V`).
  * `--no-frames`: Skip exporting stop-motion PNG sequences.
  * `--frame-step-ma`: Current increment in mA between frames (`0` reuses the static amplitude steps).
  * `--frame-mode`: `single` renders only the polygon at that current; `cumulative` retains lower-current polygons underneath.

---

### 3. `stop_motion_maker.py`
Stitches the stop-motion PNG sequences generated by `run_flower_radar_roots.py` into H.264 `.mp4` videos (and optional animated `.gif` files).

* **What it does:**
  * Scans `<frames-root>/<version>/<theme>/<condition>/` (or flat `<version>/<condition>/`) using natural filename sorting (`frame_02` before `frame_10`).
  * Flattens transparent RGBA backgrounds onto black (for `dark` theme) or white (for `light` theme).
  * Resizes dimensions to even integers as required by `libx264` / `yuv420p`.
  * Currently configured to process versions `v1`, `v2`, `v3` and subject conditions (`sub01`, `sub_01`, `sub02`, `sub04` × `anodic`/`cathodic`).
* **CLI Arguments:**
  ```bash
  python stop_motion_maker.py [--frames-root PATH] [--out-dir PATH] [--fps 6] \
    [--bg white|black] [--gif]
  ```
  * `--fps`: Output video frame rate (default: `6`).
  * `--bg`: Override background fill color (`white` or `black`).
  * `--gif`: Also export an animated `.gif` alongside each `.mp4`.

---

## Quick Start Workflow

```bash
# 1. Run full statistical analysis & generate summary figures/tables
python run_polarity_analysis.py --base /path/to/TSCS/DATA --workers 4

# 2. Generate 7-electrode flower radar plots & stop-motion frames (reuses cache_fibers.pkl)
python run_flower_radar_roots.py --base /path/to/TSCS/DATA --workers 4

# 3. Stitch stop-motion frames into MP4 videos (and optional GIFs)
python stop_motion_maker.py --fps 6 --gif
```

---

## Output Directory Structure

All scripts write to `gaf_analysis_output/` next to the scripts:

```text
gaf_analysis_output/
├── cache_fibers.pkl              # Shared parsed fiber table cache
├── gaf_report.txt                # Full text statistical report
├── tables/
│   ├── condition_table.csv
│   ├── dv_recruitment_by_level.csv
│   ├── paired_tests.csv
│   ├── root_polarity_preference.csv
│   └── root_table.csv
├── figures/                      # Light-theme statistical plots (00–15)
├── figures_dark/                 # Dark-slide (white-ink) statistical plots
├── radar_plots/                  # v1 static radar plots (light)
├── radar_plots_dark/             # v1 static radar plots (dark)
├── radar_plots_v{2,3,4}/         # v2–v4 static radar plots (light)
├── radar_plots_v{2,3,4}_dark/    # v2–v4 static radar plots (dark)
├── radar_frames/
│   └── <version>/<light|dark>/sub<ID>_<polarity>/frame_XX_XXXmA.png
└── radar_videos/
    └── <version>/<light|dark>/sub<ID>_<polarity>.{mp4,gif}
```

---

## Key Conventions & Calibration

* **Polarity Threshold Proxy:**
  * Cathode (`-`) depolarizes where $\text{AF} > 0 \implies \text{peak}_C = \max(\text{AF})$
  * Anode (`+`) depolarizes where $\text{AF} < 0 \implies \text{peak}_A = -\min(\text{AF})$
  * Threshold proxy: $\text{thr} = 1 / \text{peak}$
* **Log-Ratio Convention:** All polarity log ratios are computed as $\text{cathode} / \text{anode}$. Values **$> 0$** indicate the **anode needs less current**.
* **Empirical mA Calibration:** Both analysis scripts convert the $1/\text{AF}$ proxy to mA using the median ratio derived from `CALIBRATION_ANCHORS_MA` (matched against `thr_min80`, or overridden directly via `MA_PER_THR_PROXY`):
  ```python
  CALIBRATION_ANCHORS_MA = {
      ("01", "E1", "Cathode (-)"): 49.5,
      ("01", "E1", "Anode (+)"):   34.0,
      ("01", "E2", "Cathode (-)"): 117.0,
  }
  ```
