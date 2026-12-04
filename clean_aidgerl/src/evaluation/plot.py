"""
ppo_plot.py
-----------
Two public entry points:

  plot_results(csv_path)
      Called at the end of a single training run (from train() in ppo.py).
      Saves a per-run plot next to the CSV.

  plot_multi_seed(logcsv_dir, pattern, smooth, x_axis, out_path, ...)
      Call this after all seeds have finished. Loads every matching CSV,
      aligns them on a common x-axis via interpolation, and plots
      mean ± 1 std for each metric. Can compare multiple experiments side-by-side.

CLI usage
---------
  # Single run:
  python ppo_plot.py --csv logcsv/ppo__Pendulum-v1__seed0__...csv

  # Multi-seed (Single Experiment):
  python ppo_plot.py --logcsv-dir logcsv --smooth 10 --x-axis timesteps_so_far

  # Multi-seed (Comparing Two or More Experiments):
  python ppo_plot.py --logcsv-dirs logcsv/experiment_A logcsv/experiment_B --labels "Baseline" "Tuned" --smooth 10

  # Multi-seed Comparison truncated to first 100k timesteps:
  python ppo_plot.py --logcsv-dirs logcsv/exp_A logcsv/exp_B --total-timesteps 100000
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime

# ── Style ──────────────────────────────────────────────────────────────────────
DARK_BG   = "#ffffff"
PANEL_BG  = "#ffffff"
GRID_COL  = "#2a2d3a"
TEXT_COL  = "#000000"
ACCENT    = "#f88010"          # purple — main mean line
STD_ALPHA = 0.18
PALETTE   = ["#07f7d7", "#d38d25", "#07a86d", "#f7d86a", "#6aadf7"]

METRICS = [
    ("avg_episodic_return",  "Avg Episodic Return"),
    ("avg_episodic_length",  "Avg Episodic Length"),
    ("avg_actor_loss",       "Avg Actor Loss"),
    ("actor_loss",           "Actor Loss"),
    ("avg_approx_kl",        "Approx KL Divergence"),
    ("critic_loss",          "Avg Critic Loss"),
    ("explained_var",        "Explained Var"),
    ("qf1_value",            "Q1 value"),
    ("qf2_value",            "Q2 value"),
    ("qf1_loss",             "Q1 loss"),
    ("qf2_loss",             "Q2 loss"),
    ("SPS",                  "Steps per Second")
]

X_OPTIONS      = ["timesteps_so_far", "iteration", "walltime"]
METRIC_KEYS    = [m for m, _ in [
    ("avg_episodic_return", ""),
    ("avg_episodic_length", ""),
    ("avg_actor_loss",      ""),
    ("avg_approx_kl",       ""),
    ("critic_loss",         ""),
    ("explained_var",       ""),
    ("SPS",                 ""),
    ("qf1_loss",            ""),
    ("qf2_loss",            "")
]]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _apply_style():
    plt.rcParams.update({
        "figure.facecolor":  DARK_BG,
        "axes.facecolor":    PANEL_BG,
        "axes.edgecolor":    GRID_COL,
        "axes.labelcolor":   TEXT_COL,
        "axes.titlecolor":   TEXT_COL,
        "xtick.color":       TEXT_COL,
        "ytick.color":       TEXT_COL,
        "grid.color":        GRID_COL,
        "grid.linewidth":    0.6,
        "text.color":        TEXT_COL,
        "legend.facecolor":  PANEL_BG,
        "legend.edgecolor":  GRID_COL,
        "font.family":       "monospace",
        "font.size":         9,
    })


def _smooth(arr: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return arr
    return pd.Series(arr).rolling(w, min_periods=1, center=True).mean().values


def _load_csvs(logcsv_dir: str, pattern: str = "*.csv") -> list[pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(logcsv_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No CSV files found in '{logcsv_dir}' matching '{pattern}'")
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"  [warn] Could not load {f}: {e}")
    print(f"Loaded {len(dfs)} CSV file(s) from '{logcsv_dir}'")
    return dfs


def _align(dfs: list[pd.DataFrame], x_col: str, n_points: int = 400, max_x: float = None):
    """Interpolate all runs onto a shared x grid, bound by optional max_x."""
    x_min = max(df[x_col].min() for df in dfs)
    x_max = min(df[x_col].max() for df in dfs)
    
    if max_x is not None:
        x_max = min(x_max, max_x)
        
    x_common = np.linspace(x_min, x_max, n_points)

    aligned = {}
    for metric, _ in METRICS:
        rows = []
        for df in dfs:
            if metric not in df.columns:
                continue
            y = pd.to_numeric(df[metric], errors="coerce").values
            x = df[x_col].values
            mask = ~np.isnan(y)
            if mask.sum() < 2:
                continue
            rows.append(np.interp(x_common, x[mask], y[mask]))
        if rows:
            aligned[metric] = np.array(rows)   # shape: (n_runs, n_points)

    return x_common, aligned


# ── Single-run plot ────────────────────────────────────────────────────────────

def plot_results(csv_path: str, smooth: int = 5, x_axis: str = "timesteps_so_far", total_timesteps: int = None, logscale: bool = False):
    """
    Quick per-run plot saved alongside the CSV.
    Called automatically from train() at the end of each run.
    """
    _apply_style()
    df = pd.read_csv(csv_path)
    print(df)

    available = [(m, label) for m, label in METRICS if m in df.columns]
    if not available:
        print("[plot_results] No plottable metrics found in CSV.")
        return

    x_col = x_axis if x_axis in df.columns else df.columns[1]
    n = len(available)
    ncols = 2
    nrows = (n + 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
    fig.patch.set_facecolor(DARK_BG)
    axes = np.array(axes).flatten()

    for i, (metric, label) in enumerate(available):
        ax = axes[i]
        y  = pd.to_numeric(df[metric], errors="coerce").values
        x  = df[x_col].values
        
        if total_timesteps is not None:
            time_mask = x <= total_timesteps
            x = x[time_mask]
            y = y[time_mask]

        ys = _smooth(y, smooth)

        ax.plot(x, y,  color=ACCENT, alpha=0.25, linewidth=0.8)
        ax.plot(x, ys, color=ACCENT, linewidth=2.0, label="smoothed")
        ax.set_title(label, fontweight="bold", pad=8)
        ax.set_xlabel(x_col.replace("_", " "))
        if logscale:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    run_name = os.path.splitext(os.path.basename(csv_path))[0]
    fig.suptitle(f"Training run — {run_name}", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()

    out = f"./results/plots/training/{run_name}__plot.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot_results] Saved → {out}")


# ── Multi-seed plot (With Comparison & Truncation Support) ───────────────────

def plot_multi_seed(
    logcsv_dir      : str        = "logcsv",
    pattern         : str        = "*.csv",
    smooth          : int        = 10,
    x_axis          : str        = "timesteps_so_far",
    out_path        : str        = None,
    metrics         : list[str]  = None,   # e.g. ["avg_actor_loss"] — None means all
    logcsv_dirs     : list[str]  = None,   # List of folders for multi-experiment comparison
    patterns        : list[str]  = None,   # Optional custom patterns per experiment
    labels          : list[str]  = None,   # Custom legend labels per experiment
    total_timesteps : int        = None,   # Cap evaluation limit on x-axis
    logscale        : bool       = False,  # Plot y-axis on a log scale
):
    """
    Load all CSVs from one or more experiment configurations, align on x_axis, 
    and plot mean ± 1 std for every metric, color-coded by experiment.
    """
    _apply_style()

    # 1. Parse experiment configurations dynamically
    exp_specs = []
    if logcsv_dirs or patterns:
        n_exp = max(len(logcsv_dirs) if logcsv_dirs else 0, len(patterns) if patterns else 0)
        for i in range(n_exp):
            d = logcsv_dirs[i] if (logcsv_dirs and i < len(logcsv_dirs)) else logcsv_dir
            pat = patterns[i] if (patterns and i < len(patterns)) else pattern
            
            # Smart automatic labeling if names are omitted
            if labels and i < len(labels):
                lbl = labels[i]
            elif logcsv_dirs and i < len(logcsv_dirs):
                lbl = os.path.basename(os.path.normpath(logcsv_dirs[i]))
            elif patterns and i < len(patterns):
                lbl = patterns[i]
            else:
                lbl = f"Exp {i+1}"
                
            exp_specs.append({"dir": d, "pattern": pat, "label": lbl})
    else:
        # Backward compatibility for single run tracking
        exp_specs.append({"dir": logcsv_dir, "pattern": pattern, "label": None})

    # 2. Gather and interpolate data across all listed experiments
    compiled_exps = []
    all_available_metrics = set()
    
    for i, spec in enumerate(exp_specs):
        try:
            dfs = _load_csvs(spec["dir"], spec["pattern"])
        except FileNotFoundError as e:
            print(f"  [warn] {e}. Skipping this experiment group.")
            continue
            
        if not dfs:
            continue
            
        n_runs = len(dfs)
        
        # Fall back gracefully if requested x_axis is absent in a group
        x_col = x_axis
        for fallback in X_OPTIONS:
            if all(fallback in df.columns for df in dfs):
                x_col = fallback
                break
        if x_col != x_axis:
            print(f"  [warn] '{x_axis}' not found in '{spec['dir']}', using '{x_col}' instead")
            
        x_common, aligned = _align(dfs, x_col, max_x=total_timesteps)
        available = [m for m, _ in METRICS if m in aligned]
        if metrics:
            available = [m for m in available if m in metrics]
            
        if available:
            for m in available:
                all_available_metrics.add(m)
            color = PALETTE[i % len(PALETTE)]
            compiled_exps.append({
                "label": spec["label"],
                "n_runs": n_runs,
                "x_common": x_common,
                "aligned": aligned,
                "color": color,
                "x_col": x_col
            })

    if not compiled_exps:
        print("[plot_multi_seed] No plottable metrics found for any experiment.")
        return

    # 3. Handle Canvas Setup
    available_metrics = [(m, label) for m, label in METRICS if m in all_available_metrics]
    if metrics:
        available_metrics = [(m, label) for m, label in available_metrics if m in metrics]

    n      = len(available_metrics)
    ncols  = min(2, n)
    nrows  = (n + ncols - 1) // ncols

    fig = plt.figure(figsize=(7 * ncols, 4.5 * nrows))
    fig.patch.set_facecolor(DARK_BG)
    gs  = gridspec.GridSpec(nrows, ncols, hspace=0.45, wspace=0.3)

    # 4. Draw Subplots
    for idx, (metric, label) in enumerate(available_metrics):
        ax   = fig.add_subplot(gs[idx // ncols, idx % ncols])
        
        for exp in compiled_exps:
            if metric not in exp["aligned"]:
                continue
                
            data     = exp["aligned"][metric]
            x_common = exp["x_common"]
            color    = exp["color"]
            
            mean = _smooth(data.mean(axis=0), smooth)
            std  = _smooth(data.std(axis=0),  smooth)

            # Individual runs (faint lines behind the mean curves)
            for run in data:
                ax.plot(x_common, _smooth(run, smooth),
                        color=color, alpha=0.06, linewidth=0.7)

            # Custom labeling logic for Legend clarity
            if len(compiled_exps) == 1 and exp["label"] is None:
                lbl = f"mean ({exp['n_runs']} seeds)"
                ax.fill_between(x_common, mean - std, mean + std,
                                color=color, alpha=STD_ALPHA, label="± 1 std")
            else:
                lbl = f"{exp['label']} ({exp['n_runs']} seeds)"
                ax.fill_between(x_common, mean - std, mean + std,
                                color=color, alpha=STD_ALPHA)
                                
            # Main Mean line
            ax.plot(x_common, mean, color=color, linewidth=2.2, label=lbl)

        ax.set_title(label, fontweight="bold", pad=9)
        display_x = compiled_exps[0]["x_col"].replace("_", " ").title()
        ax.set_xlabel(display_x, fontsize=8)
        if logscale:
            ax.set_yscale("log")
        ax.legend(fontsize=7.5, loc="best")
        ax.grid(True, alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)

    # Hide empty panels
    for j in range(len(available_metrics), nrows * ncols):
        fig.add_subplot(gs[j // ncols, j % ncols]).set_visible(False)

    # Title banner
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    display_x_title = compiled_exps[0]["x_col"].replace('_',' ')
    if len(compiled_exps) == 1:
        title_text = f"PPO — {compiled_exps[0]['n_runs']} seeds   ·   {display_x_title}   ·   {timestamp}"
    else:
        title_text = f"Comparison   ·   {display_x_title}"
        
    fig.suptitle(title_text, fontsize=11, fontweight="bold", color=TEXT_COL, y=1.01)

    if out_path is None:
        out_path = os.path.join(logcsv_dir if not logcsv_dirs else "results", "plots", "training", "multi_seed_summary.png")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"[plot_multi_seed] Saved → {out_path}")
    return out_path


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description="PPO experiment plotter")
    p.add_argument("--csv",             type=str,  default=None,
                   help="Path to a single CSV (single-run plot)")
    p.add_argument("--logcsv-dir",      type=str,  default="logcsv",
                   help="Directory containing multi-seed CSVs (single experiment)")
    p.add_argument("--pattern",         type=str,  default="*.csv",
                   help="Glob pattern to filter CSVs (e.g. 'ppo__Pendulum*.csv')")
    p.add_argument("--smooth",          type=int,  default=10,
                   help="Rolling-average window (1 = off)")
    p.add_argument("--x-axis",          type=str,  default="timesteps_so_far",
                   choices=X_OPTIONS,
                   help="X-axis column")
    p.add_argument("--total-timesteps", type=int,  default=None,
                   help="Maximum timesteps (or x-axis units) to plot")
    p.add_argument("--metrics",         type=str,  nargs="+", default=None,
                   choices=METRIC_KEYS, metavar="METRIC",
                   help=(
                       "One or more metrics to plot. "
                       f"Choices: {METRIC_KEYS}. "
                       "Default: all metrics."
                   ))
    p.add_argument("--out",             type=str,  default=None,
                   help="Output path for the multi-seed plot")
    p.add_argument("--logscale",        action="store_true",
                   help="Plot all metrics with a log-scaled y-axis")
    
    # Multi-Experiment comparison arguments
    p.add_argument("--logcsv-dirs",     type=str,  nargs="+", default=None,
                   help="Space-separated directories for multiple experiments to compare side-by-side")
    p.add_argument("--patterns",        type=str,  nargs="+", default=None,
                   help="Space-separated glob patterns mapping 1-to-1 with specified directories")
    p.add_argument("--labels",          type=str,  nargs="+", default=None,
                   help="Space-separated labels for the experiments appearing in the legend")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.csv:
        plot_results(args.csv, smooth=args.smooth, x_axis=args.x_axis, total_timesteps=args.total_timesteps, logscale=args.logscale)
    else:
        plot_multi_seed(
            logcsv_dir      = args.logcsv_dir,
            pattern         = args.pattern,
            smooth          = args.smooth,
            x_axis          = args.x_axis,
            out_path        = args.out,
            metrics         = args.metrics,
            logcsv_dirs     = args.logcsv_dirs,
            patterns        = args.patterns,
            labels          = args.labels,
            total_timesteps = args.total_timesteps,
            logscale        = args.logscale,
        )