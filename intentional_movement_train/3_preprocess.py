"""3_preprocess.py — Windowing + feature extraction + session-level split.

Input:  data/cleaned/combined.csv
Output: data/processed/{X_train,X_test,y_train,y_test}.npy
        data/processed/scaler_params.json
        data/processed/feature_windows.parquet  (optional — for inspection)

KEY CHANGES vs v1:
  - Split BEFORE windowing (session-level) to prevent data leakage.
  - Scaler fit on TRAIN only, then applied to TEST.
  - Session detection from timestamp gaps > 50ms.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from utils import data_utils

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)


# ── Motion score computation ─────────────────────────────────────────────────

def compute_motion_score(window: np.ndarray) -> float:
    """RMS of all 12 sensor channels over the window.

    Higher = more motion. Used to gate inference: if motion_score is below
    MOTION_THRESHOLD, the system assumes the user is idle and skips inference.

    window: (WINDOW_SIZE, 12) raw sensor array
    Returns scalar RMS in m/s²-equivalent units.
    """
    return float(np.sqrt(np.mean(window ** 2)))


# ── Feature extraction from a single window ──────────────────────────────────

def extract_features(window: np.ndarray) -> np.ndarray:
    """Extract 79 features from a (WINDOW_SIZE, 12) window.

    window[:, 0:6]  = palm  (ax, ay, az, gx, gy, gz)
    window[:, 6:12] = arm

    Returns np.ndarray of shape (NUM_FEATURES,) = 79.
    """
    palm = window[:, 0:6]   # (W, 6)
    arm  = window[:, 6:12]

    features = []

    for sensor_arr in [palm, arm]:
        # Per-axis: mean, std, min, max, range, rms  → 6 stats × 6 axes = 36
        for axis_idx in range(6):
            col = sensor_arr[:, axis_idx]
            features.extend([
                np.mean(col),
                np.std(col),
                np.min(col),
                np.max(col),
                np.max(col) - np.min(col),
                np.sqrt(np.mean(col ** 2)),   # RMS
            ])

        # Accel magnitude: sqrt(ax²+ay²+az²) — mean over window
        accel = sensor_arr[:, 0:3]
        accel_mag = np.sqrt(np.sum(accel ** 2, axis=1))
        features.append(np.mean(accel_mag))

        # Gyro magnitude
        gyro = sensor_arr[:, 3:6]
        gyro_mag = np.sqrt(np.sum(gyro ** 2, axis=1))
        features.append(np.mean(gyro_mag))

    # Cross-sensor: palm - arm mean accel diff (3 values)
    palm_accel_mean = palm[:, 0:3].mean(axis=0)
    arm_accel_mean  = arm[:,  0:3].mean(axis=0)
    features.extend((palm_accel_mean - arm_accel_mean).tolist())

    result = np.array(features, dtype=np.float32)
    assert result.shape == (config.NUM_FEATURES,), \
        f"Feature count mismatch: got {result.shape[0]}, expected {config.NUM_FEATURES}"
    return result


def sliding_windows(data: np.ndarray, labels: np.ndarray,
                    window_size: int, step: int):
    """Yield (window, label) pairs using sliding window."""
    n = len(data)
    for start in range(0, n - window_size + 1, step):
        end = start + window_size
        win = data[start:end]
        # Majority-vote label
        win_labels = labels[start:end]
        label = Counter(win_labels).most_common(1)[0][0]
        yield win, label


# ── Data augmentation (applied to raw windows before feature extraction) ──────
# Augmentation is ONLY applied to training data — test data is never augmented.

def jitter(window: np.ndarray, sigma: float = 0.01) -> np.ndarray:
    """Add Gaussian noise to simulate sensor drift."""
    noise = np.random.randn(*window.shape).astype(np.float32) * sigma
    return window + noise


def time_shift(window: np.ndarray, max_shift: int = 5) -> np.ndarray:
    """Cyclically shift the window (wrap-around) to simulate timing variation."""
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return window
    return np.roll(window, shift, axis=0)


def amplitude_scale(window: np.ndarray, scale_range: tuple = (0.90, 1.10)) -> np.ndarray:
    """Multiply all sensor values by a random scale factor."""
    scale = np.random.uniform(*scale_range)
    return window * scale


def channel_dropout(window: np.ndarray, drop_prob: float = 0.1) -> np.ndarray:
    """Randomly zero out one axis channel (simulates partial sensor failure)."""
    win = window.copy()
    # Drop one axis randomly (0=ax, 1=ay, 2=az, 3=gx, 4=gy, 5=gz)
    for sensor_start in (0, 6):  # palm channels (0-5), arm channels (6-11)
        if np.random.rand() < drop_prob:
            axis_to_drop = np.random.randint(0, 6)
            win[:, sensor_start + axis_to_drop] = 0.0
    return win


def augment(window: np.ndarray, aug_prob: float = 0.5) -> np.ndarray:
    """Apply a random subset of augmentations (applied probabilistically).

    Each augmentation has ~50% chance of being applied.
    Augmentations are applied to raw sensor data BEFORE feature extraction.
    """
    if np.random.rand() > aug_prob:
        return window

    win = window.copy()
    if np.random.rand() < 0.6:  win = jitter(win, sigma=0.01)
    if np.random.rand() < 0.4:  win = amplitude_scale(win)
    if np.random.rand() < 0.3:  win = time_shift(win, max_shift=3)
    if np.random.rand() < 0.15: win = channel_dropout(win, drop_prob=0.1)
    return win


def detect_sessions(df: pd.DataFrame, gap_ms: int = 50) -> list[tuple[int, int]]:
    """Detect session boundaries from timestamp gaps > gap_ms.

    Returns list of (start_row, end_row_exclusive) tuples.
    """
    ts = pd.to_numeric(df['timestamp'])
    gaps = ts.diff()
    break_indices = ts[gaps > gap_ms].index.tolist()
    boundaries = [0] + break_indices + [len(df)]
    sessions = [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1)]
    return sessions


def session_level_split(df: pd.DataFrame, sessions: list,
                        train_ratio: float = 0.8,
                        random_seed: int = 42):
    """Split at the SESSION level to prevent data leakage.

    Groups sessions by label, then splits within each label group so
    all sessions of the same gesture are proportionally represented in
    train and test. Windows from the same session never appear in both sets.
    """
    rng = np.random.RandomState(random_seed)

    # Build session info
    session_info = []
    for idx, (start, end) in enumerate(sessions):
        session_df = df.iloc[start:end]
        label = Counter(session_df['label']).most_common(1)[0][0]
        session_info.append({'idx': idx, 'start': start, 'end': end, 'label': label})

    # Group by label
    by_label = defaultdict(list)
    for s in session_info:
        by_label[s['label']].append(s)

    train_rows = []
    test_rows = []

    for label, label_sessions in by_label.items():
        n_sessions = len(label_sessions)
        n_train = max(1, int(round(n_sessions * train_ratio)))
        shuffled = sorted(label_sessions, key=lambda _: rng.rand())
        for s in shuffled[:n_train]:
            train_rows.append((s['start'], s['end']))
        for s in shuffled[n_train:]:
            test_rows.append((s['start'], s['end']))

    # Sort to preserve temporal order within each split
    train_rows.sort(key=lambda x: x[0])
    test_rows.sort(key=lambda x: x[0])

    train_df = pd.concat([df.iloc[s:e] for s, e in train_rows], ignore_index=True)
    test_df  = pd.concat([df.iloc[s:e] for s, e in test_rows],  ignore_index=True)

    log.info(f"  Session-level split:")
    for label in sorted(by_label.keys()):
        tr = sum(1 for s, e in train_rows if df.iloc[s:e]['label'].iloc[0] == label)
        te = sum(1 for s, e in test_rows  if df.iloc[s:e]['label'].iloc[0] == label)
        log.info(f"    {label}: {tr} sessions train, {te} sessions test")

    return train_df, test_df


# ── Main ──────────────────────────────────────────────────────────────────────

def run(args):
    in_csv = Path(config.PATH_CLEANED) / 'combined.csv'
    out_dir = Path(config.PATH_PROCESSED)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_csv.exists():
        raise FileNotFoundError(
            f"{in_csv} not found. Run python 2_clean.py first."
        )

    log.info("=== Loading cleaned data ===")
    df = pd.read_csv(in_csv)
    log.info(f"  Rows: {len(df)}, Classes: {df['label'].nunique()}")

    # ── Detect session boundaries ────────────────────────────────────────────
    log.info("=== Detecting sessions (gap > 50ms) ===")
    sessions = detect_sessions(df, gap_ms=50)
    log.info(f"  Found {len(sessions)} sessions")
    for i, (start, end) in enumerate(sessions):
        labels = df.iloc[start:end]['label'].unique()
        log.info(f"    Session {i+1:02d}: rows {start:>4}-{end:>4} "
                 f"({end-start:>3} samples), labels: {list(labels)}")

    # ── Session-level train/test split (prevents data leakage) ───────────────
    log.info(f"\n=== Session-level train/test split "
             f"({config.TRAIN_SPLIT*100:.0f}/{100-config.TRAIN_SPLIT*100:.0f}) ===")
    train_df, test_df = session_level_split(
        df, sessions,
        train_ratio=config.TRAIN_SPLIT,
        random_seed=config.RANDOM_SEED,
    )
    log.info(f"  Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    # Class distribution in raw splits
    for lbl_name in config.LABELS:
        train_cnt = int((train_df['label'] == lbl_name).sum())
        test_cnt  = int((test_df['label']  == lbl_name).sum())
        log.info(f"    {lbl_name:8s}: train={train_cnt:>4}, test={test_cnt:>4}")

    # ── Build (N, 12) sensor arrays per split ───────────────────────────────
    palm_cols = config.SENSOR_COLUMNS['palm']
    arm_cols  = config.SENSOR_COLUMNS['arm']
    all_cols  = palm_cols + arm_cols

    train_data   = train_df[all_cols].values.astype(np.float32)
    train_labels = train_df['label'].map(config.LABEL_TO_IDX).values.astype(np.int32)
    test_data    = test_df[all_cols].values.astype(np.float32)
    test_labels  = test_df['label'].map(config.LABEL_TO_IDX).values.astype(np.int32)

    log.info(f"  Train sensor array: {train_data.shape}")
    log.info(f"  Test  sensor array: {test_data.shape}")

    # ── Sliding windows → feature vectors ─────────────────────────────────
    log.info(f"=== Windowing: size={config.WINDOW_SIZE}, step={config.STEP_SIZE} ===")
    X_list_train, y_list_train, motion_list_train = [], [], []
    for win, lbl in sliding_windows(train_data, train_labels,
                                    config.WINDOW_SIZE, config.STEP_SIZE):
        # Apply augmentation to raw window (before feature extraction)
        win_aug = augment(win)
        X_list_train.append(extract_features(win_aug))
        motion_list_train.append(compute_motion_score(win_aug))
        y_list_train.append(lbl)

    # No augmentation for test data
    X_list_test, y_list_test, motion_list_test = [], [], []
    for win, lbl in sliding_windows(test_data, test_labels,
                                    config.WINDOW_SIZE, config.STEP_SIZE):
        X_list_test.append(extract_features(win))
        motion_list_test.append(compute_motion_score(win))
        y_list_test.append(lbl)

    X_train = np.array(X_list_train, dtype=np.float32)
    y_train = np.array(y_list_train, dtype=np.int32)
    X_test  = np.array(X_list_test,  dtype=np.float32)
    y_test  = np.array(y_list_test,  dtype=np.int32)
    motion_train = np.array(motion_list_train, dtype=np.float32)
    motion_test  = np.array(motion_list_test,  dtype=np.float32)
    log.info(f"  Train windows: {X_train.shape[0]}, Test windows: {X_test.shape[0]}")

    # Class distribution in windowed splits
    log.info("  Window class distribution:")
    for lbl_name in config.LABELS:
        train_cnt = int((y_train == config.LABEL_TO_IDX[lbl_name]).sum())
        test_cnt  = int((y_test  == config.LABEL_TO_IDX[lbl_name]).sum())
        log.info(f"    {lbl_name:8s}: train={train_cnt:>4}, test={test_cnt:>4}")

    # ── Motion threshold calibration ───────────────────────────────────────
    log.info("=== Motion threshold calibration ===")
    idle_class_idx = config.LABEL_TO_IDX['idle']

    # Get motion scores for each class (train + test combined)
    idle_scores = np.concatenate([motion_train[y_train == idle_class_idx],
                                  motion_test[y_test == idle_class_idx]])
    gesture_scores = np.concatenate([motion_train[y_train != idle_class_idx],
                                    motion_test[y_test != idle_class_idx]])

    # Compute threshold = mean(idle) + std(idle) — safely above idle noise floor
    motion_threshold = float(np.mean(idle_scores) + np.std(idle_scores))

    log.info(f"  Idle motion scores:   mean={np.mean(idle_scores):.4f}, std={np.std(idle_scores):.4f}, "
             f"min={np.min(idle_scores):.4f}, max={np.max(idle_scores):.4f}")
    log.info(f"  Gesture motion scores: mean={np.mean(gesture_scores):.4f}, std={np.std(gesture_scores):.4f}, "
             f"min={np.min(gesture_scores):.4f}, max={np.max(gesture_scores):.4f}")
    log.info(f"  Computed MOTION_THRESHOLD = {motion_threshold:.4f} m/s²")
    log.info(f"  (threshold = mean(idle) + std(idle))")

    # Per-class motion score statistics
    log.info("  Motion score per class (train):")
    for lbl_name in config.LABELS:
        lbl_idx = config.LABEL_TO_IDX[lbl_name]
        lbl_scores = motion_train[y_train == lbl_idx]
        if len(lbl_scores) > 0:
            log.info(f"    {lbl_name:8s}: mean={np.mean(lbl_scores):.4f}, "
                     f"std={np.std(lbl_scores):.4f}, n={len(lbl_scores)}")

    # ── Normalize (StandardScaler — fit on TRAIN only, apply to TEST) ───────
    log.info("=== Normalizing (StandardScaler, fit on train only) ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled  = scaler.transform(X_test).astype(np.float32)
    log.info(f"  Scaler fit on {X_train_scaled.shape[0]} train samples")
    log.info(f"  Feature means (train, ~0): {X_train_scaled.mean(axis=0)[:5].round(3)}")
    log.info(f"  Feature stds  (train, ~1): {X_train_scaled.std (axis=0)[:5].round(3)}")

    # ── Save ──────────────────────────────────────────────────────────────
    log.info("=== Saving processed arrays ===")
    data_utils.save_npy_arrays(
        X_train_scaled, X_test_scaled, y_train, y_test,
        out_dir
    )

    # Scaler params for ESP32
    scaler_params = {
        'pipeline_version': config.PIPELINE_VERSION,
        'mean': scaler.mean_.tolist(),
        'std':  scaler.scale_.tolist(),
        'n_features_in': int(scaler.n_features_in_),
        'motion_threshold': motion_threshold,
        'motion_window_size': config.MOTION_WINDOW_SIZE,
    }
    data_utils.save_json(scaler_params, out_dir / 'scaler_params.json')
    log.info(f"  Saved scaler params: {out_dir / 'scaler_params.json'}")

    # Feature extraction summary
    log.info("=== Feature extraction summary (train) ===")
    for i, name in enumerate(config.FEATURE_NAMES[:6]):
        log.info(f"  Feature[{i:02d}]: {name:20s}  mean={X_train[:, i].mean():+.3f}  std={X_train[:, i].std():.3f}")

    log.info("=== Preprocessing complete ===")
    log.info(f"  Next: run python 4_train.py to train the 3 models.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Window, extract features, split train/test")
    run(parser.parse_args())