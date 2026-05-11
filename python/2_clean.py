"""2_clean.py — Dataset cleaner and validator.

Loads all CSVs from data/raw/, validates readings, removes outliers,
flags problem sessions, then exports data/cleaned/combined.csv.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
from utils import data_utils

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)


# ── Session removal list ────────────────────────────────────────────────────
# Add session filenames to exclude manually. Set REMOVE_INTERACTIVE=True to
# interactively select which sessions to drop.
REMOVE_INTERACTIVE = True
SESSIONS_TO_REMOVE = []   # e.g. ['session_20250109_120000.csv']


def load_all_raw() -> pd.DataFrame:
    raw_dir = Path(config.PATH_RAW)
    raw_dir.mkdir(parents=True, exist_ok=True)

    csv_files = data_utils.list_csv_in_dir(raw_dir)
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files in {raw_dir}/. "
            "Run 1_record.py first to collect data."
        )

    dfs = []
    for fp in csv_files:
        if fp.name in SESSIONS_TO_REMOVE:
            log.info(f"  Skipping manually excluded: {fp.name}")
            continue
        try:
            df = pd.read_csv(fp)
            df['_session'] = fp.name
            dfs.append(df)
            log.info(f"  Loaded {fp.name}: {len(df)} rows")
        except Exception as e:
            log.warning(f"  Failed to load {fp.name}: {e}")

    if not dfs:
        raise RuntimeError("No valid CSV files loaded.")

    combined = pd.concat(dfs, ignore_index=True)
    log.info(f"  Total: {len(combined)} rows from {len(dfs)} sessions")
    return combined


def validate_readings(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with invalid sensor values."""
    palm_cols = config.SENSOR_COLUMNS['palm']
    arm_cols  = config.SENSOR_COLUMNS['arm']

    mask = pd.Series(True, index=df.index)

    for sensor, cols in [('palm', palm_cols), ('arm', arm_cols)]:
        accel_cols = [cols[0], cols[1], cols[2]]
        gyro_cols  = [cols[3], cols[4], cols[5]]

        for col in accel_cols:
            mask &= df[col].abs() <= config.ACCEL_RANGE_MS2

        for col in gyro_cols:
            mask &= df[col].abs() <= config.GYRO_RANGE_DEGS

    n_removed = (~mask).sum()
    removed_pct = n_removed / len(df) * 100
    log.info(f"  Out-of-range readings removed: {n_removed} ({removed_pct:.1f}%)")

    return df[mask].copy()


def check_monotonic(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure timestamps increase, flag large backwards jumps."""
    n_rev = (df['timestamp'].diff() < 0).sum()
    if n_rev > 0:
        log.warning(f"  {n_rev} rows have decreasing timestamps — fixing by sorting")
        df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n_dup = df.duplicated(subset=['timestamp']).sum()
    if n_dup > 0:
        log.info(f"  Dropping {n_dup} duplicate-timestamp rows")
        return df.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
    return df


def validate_labels(df: pd.DataFrame) -> pd.DataFrame:
    invalid = ~df['label'].isin(config.LABELS)
    n_invalid = invalid.sum()
    if n_invalid > 0:
        log.warning(f"  {n_invalid} rows with unknown labels — dropping")
        return df[~invalid].copy()
    return df


def check_class_balance(df: pd.DataFrame):
    counts = df['label'].value_counts()
    for lbl in config.LABELS:
        cnt = counts.get(lbl, 0)
        flag = "⚠️ LOW" if cnt < config.MIN_SAMPLES_PER_CLASS else "✓"
        log.info(f"    {lbl:8s}: {cnt:>4}  {flag}")


def detect_session_gaps(df: pd.DataFrame):
    """Print sessions with large time gaps (>SESSION_GAP_MS ms)."""
    for session, grp in df.groupby('_session'):
        grp_sorted = grp.sort_values('timestamp')
        deltas = grp_sorted['timestamp'].diff()
        large_gaps = deltas[deltas > config.SESSION_GAP_MS]
        if not large_gaps.empty:
            log.warning(
                f"  Session '{session}': {len(large_gaps)} gap(s) > "
                f"{config.SESSION_GAP_MS}ms  max={large_gaps.max():.0f}ms"
            )


def plot_class_overview(df: pd.DataFrame, out_path: Path):
    """Save per-class time-series overview plot."""
    fig, axes = plt.subplots(len(config.LABELS), 2, figsize=(14, 10), sharex=True)
    fig.suptitle('Sensor Overview by Class', fontsize=14)

    for row_idx, lbl in enumerate(config.LABELS):
        subset = df[df['label'] == lbl]
        if subset.empty:
            continue

        t_rel = (subset['timestamp'] - subset['timestamp'].iloc[0]) / 1000

        for col_idx, (sensor, cols) in enumerate([('palm', config.SENSOR_COLUMNS['palm']),
                                                  ('arm',  config.SENSOR_COLUMNS['arm'])]):
            ax = axes[row_idx, col_idx]
            for axis, col in zip(['X', 'Y', 'Z'], cols[:3]):  # accel only for clarity
                ax.plot(t_rel, subset[col], label=f'{sensor}_{axis}', alpha=0.7, linewidth=0.8)
            ax.set_ylabel(lbl, fontsize=8)
            ax.legend(fontsize=6, loc='upper right')
            ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel('Time (s) — Palm')
    axes[-1, 1].set_xlabel('Time (s) — Arm')
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    log.info(f"  Saved overview plot: {out_path}")


def plot_class_distribution(df: pd.DataFrame, out_path: Path):
    counts = df['label'].value_counts()
    plt.figure(figsize=(8, 4))
    plt.bar(counts.index, counts.values, color=['#888', '#4c1', '#c44', '#44c', '#c4c'])
    plt.title('Sample Count per Class')
    plt.xlabel('Gesture'); plt.ylabel('Samples')
    for i, (lbl, cnt) in enumerate(counts.items()):
        plt.text(i, cnt + max(counts) * 0.01, str(cnt), ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    log.info(f"  Saved distribution plot: {out_path}")


def run(args):
    raw_dir      = Path(config.PATH_RAW)
    cleaned_dir  = Path(config.PATH_CLEANED)
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load ─────────────────────────────────────────────────────────────
    log.info("=== Step 1: Loading raw CSVs ===")
    df = load_all_raw()

    # ── 2. Clean ────────────────────────────────────────────────────────────
    log.info("=== Step 2: Cleaning ===")
    log.info(f"  Before: {len(df)} rows")

    original_rows = len(df)
    df = validate_labels(df)
    df = check_monotonic(df)
    df = drop_duplicates(df)
    df = validate_readings(df)

    log.info(f"  After:  {len(df)} rows  ({len(df)/original_rows*100:.1f}% kept)")

    # ── 3. Class balance check ──────────────────────────────────────────────
    log.info("=== Step 3: Class balance ===")
    check_class_balance(df)

    # ── 4. Session gap check ───────────────────────────────────────────────
    log.info("=== Step 4: Session gaps ===")
    detect_session_gaps(df)

    # ── 5. Interactive session removal ────────────────────────────────────
    if REMOVE_INTERACTIVE:
        sessions = df['_session'].unique()
        print("\n=== Session Summary ===")
        for s in sessions:
            cnt = len(df[df['_session'] == s])
            print(f"  {s}: {cnt} rows")

        print("\nType session filenames to REMOVE (space/comma separated), or press Enter to skip:")
        try:
            user_input = input("  > ").strip()
            if user_input:
                to_remove = [x.strip() for x in user_input.replace(',', ' ').split() if x.strip()]
                df = df[~df['_session'].isin(to_remove)]
                log.info(f"  Removed {len(to_remove)} sessions. Rows now: {len(df)}")
        except EOFError:
            pass

    # ── 6. Save ────────────────────────────────────────────────────────────
    out_csv  = cleaned_dir / 'combined.csv'
    df.drop(columns=['_session'], errors='ignore').to_csv(out_csv, index=False)
    log.info(f"  Saved cleaned CSV: {out_csv}")

    # ── 7. Plots ───────────────────────────────────────────────────────────
    plot_dir = cleaned_dir / 'plots'
    plot_dir.mkdir(exist_ok=True)
    plot_class_distribution(df, plot_dir / 'class_distribution.png')
    plot_class_overview(df, plot_dir / 'sensor_overview.png')

    log.info("=== Cleaning complete ===")
    log.info(f"  Next: run python 3_preprocess.py to window and extract features.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Clean and validate recorded gesture data")
    parser.add_argument('--original-rows', type=int, default=1,
                        help="Used internally for % kept calc; pass from script")
    run(parser.parse_args())
