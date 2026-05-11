"""3_preprocess.py — Windowing + feature extraction + train/test split.

Input:  data/cleaned/combined.csv
Output: data/processed/{X_train,X_test,y_train,y_test}.npy
        data/processed/scaler_params.json
        data/processed/feature_windows.parquet  (optional — for inspection)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config
from utils import data_utils

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)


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


# ── Main ──────────────────────────────────────────────────────────────────────

def run(args):
    in_csv   = Path(config.PATH_CLEANED) / 'combined.csv'
    out_dir   = Path(config.PATH_PROCESSED)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_csv.exists():
        raise FileNotFoundError(
            f"{in_csv} not found. Run python 2_clean.py first."
        )

    log.info("=== Loading cleaned data ===")
    df = pd.read_csv(in_csv)
    log.info(f"  Rows: {len(df)}, Classes: {df['label'].nunique()}")

    # ── Build (N, 12) sensor array ───────────────────���────────────────────
    palm_cols = config.SENSOR_COLUMNS['palm']
    arm_cols  = config.SENSOR_COLUMNS['arm']
    all_cols  = palm_cols + arm_cols

    sensor_data = df[all_cols].values.astype(np.float32)
    label_array = df['label'].map(config.LABEL_TO_IDX).values.astype(np.int32)

    log.info(f"  Sensor array shape: {sensor_data.shape}")

    # ── Sliding windows → feature vectors ─────────────────────────────────
    log.info(f"=== Windowing: size={config.WINDOW_SIZE}, step={config.STEP_SIZE} ===")
    X_list, y_list = [], []
    for win, lbl in sliding_windows(sensor_data, label_array,
                                    config.WINDOW_SIZE, config.STEP_SIZE):
        feat = extract_features(win)
        X_list.append(feat)
        y_list.append(lbl)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    log.info(f"  Windows: {X.shape[0]}, Features per window: {X.shape[1]}")

    # ── Normalize (StandardScaler — fit on full set before split) ──────────
    log.info("=== Normalizing (StandardScaler) ===")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    log.info(f"  Scaler fit on {X_scaled.shape[0]} samples")
    log.info(f"  Feature means (should be ~0): {X_scaled.mean(axis=0)[:5]}")
    log.info(f"  Feature stds  (should be ~1): {X_scaled.std (axis=0)[:5]}")

    # ── Train/test split ────────────────────────────────────────────────────
    log.info(f"=== Train/test split ({config.TRAIN_SPLIT*100:.0f}/{100-config.TRAIN_SPLIT*100:.0f}) ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        train_size=config.TRAIN_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    log.info(f"  Train: {X_train.shape[0]} windows, Test: {X_test.shape[0]} windows")

    # Class distribution in train/test
    for lbl_name, lbl_idx in config.LABEL_TO_IDX.items():
        train_cnt = int((y_train == lbl_idx).sum())
        test_cnt  = int((y_test  == lbl_idx).sum())
        log.info(f"    {lbl_name:8s}: train={train_cnt:>4}, test={test_cnt:>4}")

    # ── Save ──────────────────────────────────────────────────────────────
    log.info("=== Saving processed arrays ===")
    data_utils.save_npy_arrays(
        X_train, X_test, y_train, y_test,
        out_dir
    )

    # Scaler params for ESP32
    scaler_params = {
        'pipeline_version': config.PIPELINE_VERSION,
        'mean': scaler.mean_.tolist(),
        'std':  scaler.scale_.tolist(),
        'n_features_in': int(scaler.n_features_in_),
    }
    data_utils.save_json(scaler_params, out_dir / 'scaler_params.json')
    log.info(f"  Saved scaler params: {out_dir / 'scaler_params.json'}")

    # Feature window metadata (optional — inspect with pandas)
    log.info("=== Feature extraction summary ===")
    for i, name in enumerate(config.FEATURE_NAMES[:6]):
        log.info(f"  Feature[{i:02d}]: {name:20s}  mean={X[:, i].mean():+.3f}  std={X[:, i].std():.3f}")

    log.info("=== Preprocessing complete ===")
    log.info(f"  Next: run python 4_train.py to train the 3 models.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Window, extract features, split train/test")
    run(parser.parse_args())
