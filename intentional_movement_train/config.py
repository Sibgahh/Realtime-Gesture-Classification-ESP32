# config.py — single source of truth for the entire gesture pipeline.
# ALL pipeline scripts import from this. No magic numbers elsewhere.
#
# PIPELINE_VERSION pins config across training and inference.
# If you change WINDOW_SIZE or NUM_FEATURES, retrain models and regenerate
# inference_config.h — they are coupled.

PIPELINE_VERSION = "v1.0"

# ── Sensor / sampling ──────────────────────────────────────────────────────
SAMPLE_RATE_HZ = 100
READ_INTERVAL_MS = 10          # 1000 / 100 = 10ms

# ── Serial ─────────────────────────────────────────────────────────────────
SERIAL_BAUD = 921600

# ── Windowing ───────────────────────────────────────────────────────────────
WINDOW_SIZE = 100              # samples per inference window (1 sec @ 100Hz)
STEP_SIZE = 20                 # advance 20 samples → 5 inferences/sec
OVERLAP = 80                   # percent (WINDOW_SIZE - STEP_SIZE) / WINDOW_SIZE * 100

# ── Features ────────────────────────────────────────────────────────────────
NUM_FEATURES = 79

# Ordered list of 79 feature names. Index 0 = feature[0].
# Matches the order extracted in 3_preprocess.py and consumed in inference.ino
FEATURE_NAMES = [
    # Palm — per-axis time-domain stats (6 axes × 6 stats = 36)
    'palm_ax_mean', 'palm_ax_std', 'palm_ax_min', 'palm_ax_max', 'palm_ax_range', 'palm_ax_rms',
    'palm_ay_mean', 'palm_ay_std', 'palm_ay_min', 'palm_ay_max', 'palm_ay_range', 'palm_ay_rms',
    'palm_az_mean', 'palm_az_std', 'palm_az_min', 'palm_az_max', 'palm_az_range', 'palm_az_rms',
    'palm_gx_mean', 'palm_gx_std', 'palm_gx_min', 'palm_gx_max', 'palm_gx_range', 'palm_gx_rms',
    'palm_gy_mean', 'palm_gy_std', 'palm_gy_min', 'palm_gy_max', 'palm_gy_range', 'palm_gy_rms',
    'palm_gz_mean', 'palm_gz_std', 'palm_gz_min', 'palm_gz_max', 'palm_gz_range', 'palm_gz_rms',
    # Arm — same 6 stats × 6 axes = 36
    'arm_ax_mean', 'arm_ax_std', 'arm_ax_min', 'arm_ax_max', 'arm_ax_range', 'arm_ax_rms',
    'arm_ay_mean', 'arm_ay_std', 'arm_ay_min', 'arm_ay_max', 'arm_ay_range', 'arm_ay_rms',
    'arm_az_mean', 'arm_az_std', 'arm_az_min', 'arm_az_max', 'arm_az_range', 'arm_az_rms',
    'arm_gx_mean', 'arm_gx_std', 'arm_gx_min', 'arm_gx_max', 'arm_gx_range', 'arm_gx_rms',
    'arm_gy_mean', 'arm_gy_std', 'arm_gy_min', 'arm_gy_max', 'arm_gy_range', 'arm_gy_rms',
    'arm_gz_mean', 'arm_gz_std', 'arm_gz_min', 'arm_gz_max', 'arm_gz_range', 'arm_gz_rms',
    # Magnitudes — 4
    'palm_accel_mag', 'palm_gyro_mag',
    'arm_accel_mag',   'arm_gyro_mag',
    # Cross-sensor diff — 3
    'diff_ax_mean', 'diff_ay_mean', 'diff_az_mean',
]
# FEATURE_NAMES index → feature value array index  (must total NUM_FEATURES)
assert len(FEATURE_NAMES) == NUM_FEATURES, \
    f"FEATURE_NAMES has {len(FEATURE_NAMES)} entries but NUM_FEATURES={NUM_FEATURES}"

# ── Sensor columns ───────────────────────────────────────────────────────────
SENSORS = ['palm', 'arm']
SENSOR_COLUMNS = {
    'palm': ['palm_ax', 'palm_ay', 'palm_az', 'palm_gx', 'palm_gy', 'palm_gz'],
    'arm':  ['arm_ax',  'arm_ay',  'arm_az',  'arm_gx',  'arm_gy',  'arm_gz'],
}

# ── Labels ───────────────────────────────────────────────────────────────────
LABELS = ['idle', 'up', 'down', 'left', 'right']
NUM_CLASSES = len(LABELS)
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}
IDX_TO_LABEL = {i: lbl for i, lbl in enumerate(LABELS)}

# ── Model architectures ──────────────────────────────────────────────────────
MODEL_MLP     = 'mlp'
MODEL_1DCNN   = '1dcnn'
MODEL_DEPTHWISE = 'depthwise'
ALL_MODELS = [MODEL_MLP, MODEL_1DCNN, MODEL_DEPTHWISE]

# ── Training ─────────────────────────────────────────────────────────────────
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42
EARLY_STOPPING_PATIENCE = 15
EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

# ── Quantization (for TFLite conversion) ─────────────────────────────────────
QUANTIZATION_REPRESENTATIVE_SAMPLES = 100

# ── ESP32 inference smoothing ────────────────────────────────────────────────
SMOOTHING_WINDOW = 5             # moving-average over last N predictions
INFERENCE_RATE_HZ = 5            # 100Hz / STEP_SIZE = 5

# ── Motion threshold detection ─────────────────────────────────────────────────
MOTION_THRESHOLD_VALUE = 1.0     # m/s² — auto-calibrated from training data in 3_preprocess.py
MOTION_WINDOW_SIZE = 20         # samples for RMS computation (200ms @ 100Hz)

# ── Data paths ───────────────────────────────────────────────────────────────
PATH_RAW      = 'data/raw'
PATH_CLEANED  = 'data/cleaned'
PATH_PROCESSED = 'data/processed'
PATH_MODELS   = 'esp32/models'
PATH_FIRMWARE = 'esp32/firmware'

# ── Cleaning thresholds ──────────────────────────────────────────────────────
ACCEL_RANGE_MS2 = 196.2          # ±20 g (m/s²), |accel| beyond this is sensor error
GYRO_RANGE_DEGS = 500.0         # ±500 °/s, beyond this is sensor error
MIN_SAMPLES_PER_CLASS = 50      # warn if class has fewer raw samples
SESSION_GAP_MS = 500             # flag sessions with gaps > 500ms