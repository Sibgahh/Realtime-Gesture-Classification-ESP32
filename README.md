# Realtime Gesture Classification on ESP32

End-to-end pipeline for real-time hand gesture recognition using dual MPU6050
IMUs on an ESP32-S3. Data is recorded from the microcontroller, cleaned and
preprocessed in Python, a small neural network is trained with TensorFlow,
and the resulting model is converted to TensorFlow Lite and deployed back
to the ESP32 for on-device inference.

---

## Table of Contents

1. [Hardware Setup](#hardware-setup)
2. [Movement Guide — Critical](#movement-guide--critical)
3. [Recording Instructions](#recording-instructions)
4. [Pipeline Quick Start](#pipeline-quick-start)
5. [Flashing ESP32](#flashing-esp32)
6. [Troubleshooting](#troubleshooting)
7. [Branch: intentional_movement_train](#branch-intentional_movement_train)

---

## Hardware Setup

### Wiring

```
ESP32-S3 DevKit
├── 3.3V  ──→  VCC (both MPU6050)
├── GND   ──→  GND (both MPU6050)
├── GPIO5  ──→  SDA (both MPU6050)
├── GPIO6  ──→  SCL (both MPU6050)
├── GPIO8  ──→  Buzzer (+)  [optional]
│                    GND  ──→  Buzzer (-)
│   Palm MPU6050: AD0 ──→  3.3V  (address 0x69)
│   Arm  MPU6050: AD0 ──→  NC    (address 0x68)
```

### MPU6050 Addresses

| Sensor | I2C Address | AD0 Pin |
|--------|------------|---------|
| Palm (di telapak) | 0x69 | → 3.3V |
| Arm (di lengan atas) | 0x68 | → floating/NC |

---

## Movement Guide — Critical

**The model learns from statistical patterns, not movement intention.**
If movements are too small or inconsistent, all gestures look the same to the model.

### Correct Movement Format

```
IDLE (diam, posisi awal)     ← tahan 3-5 detik
  ↓
GESTURE (angkat/ayun)        ← gerakan cepat ≤ 0.5 detik
  ↓
HOLD (diam di posisi atas)   ← tahan 3-5 detik ← INI YANG PALING PENTING
  ↓
IDLE (diam di posisi awal)   ← quick return ≤ 0.5 detik
  ↓
IDLE lagi                    ← tahan 2-3 detik sebelum gesture berikutnya
  ↓
GESTURE lagi                 ← mulai lagi dari posisi yang sama
  ... ulangi 3-5 kali per sesi
```

### Per-Gesture Guide

| Gesture | Start Position | Peak Position | Hold Duration |
|---------|---------------|---------------|---------------|
| **idle** | samping tubuh, 0° | samping tubuh, 0° | diam terus |
| **up** | samping, 0° | angkat 45° dari samping | 3-5 detik |
| **down** | samping, 0° | turun 45° dari samping | 3-5 detik |
| **left** | samping, 0° | ayun kiri 45° | 3-5 detik |
| **right** | samping, 0° | ayun kanan 45° | 3-5 detik |

### What to AVOID

```
❌ Gerakan kecil / wiggle
❌ Turun pelan-pelan saat return (ini dibaca sebagai DOWN gesture!)
❌ Hold < 2 detik (tidak cukup data untuk model pelajari)
❌ Gerak dari posisi berbeda (harus selalu dari 0°/samping)
❌ Dua gerakan sekaligus (up+left)
❌ Record sambil jalan / napas dalam / gestur saat ngobrol
❌ Gerak sebelum jeda idle selesai
```

### Quick Return Rule

```
Naik ke atas → boleh PELAN
Turun/return  → harus CEPAT ≤ 0.5 detik

Kenapa?
  Turun pelan = sensor baca "turun" selama 2 detik = model anggap DOWN
  Quick return = spike singkat → tidak dibaca sebagai gesture
```

### Visual Reference

```
Posisi tubuh (depan):

  ↑ UP (angkat 45° dari samping)
  │
  │← 45° →│
  │        │
  │   ○    │  ← Palm sensor (telapak)
  │   │    │
  │   │    │  ← Arm sensor (lengan atas)
  │   │    │
 ──┴────────┴──  ← bahu / tubuh (reference)
```

---

## Recording Instructions

### Step 1: Prepare ESP32 with data_recorder sketch

Flash `esp32/firmware/data_recorder/data_recorder.ino` to ESP32.

### Step 2: Record each session

```
1. Buka serial monitor (baud: 921600)
2. Tekan 1 = idle, 2 = up, 3 = down, 4 = left, 5 = right
3. Tekan r untuk start recording
4. Lakukan gerakan sesuai format di atas
5. Tekan r lagi untuk stop
6. Tekan q untuk quit (atau lanjut record gesture lain)
```

### Step 3: Record multiple sessions

**Minimum: 3 sesi per gesture** (3 file CSV per gesture = 9 file CSV minimum).

```
Session 1: idle + up + down + left + right
Session 2: idle + up + down + left + right
Session 3: idle + up + down + left + right
```

**Format per sesi:**
```
Tekan 1 → idle   → tahan 3-5 detik → r
Tekan 2 → up     → quick move + hold 3-5 detik → quick return → r
Tekan 1 → idle   → tahan 2-3 detik
Tekan 3 → down   → quick move + hold 3-5 detik → quick return → r
Tekan 1 → idle   → tahan 2-3 detik
Tekan 4 → left   → quick move + hold 3-5 detik → quick return → r
Tekan 1 → idle   → tahan 2-3 detik
Tekan 5 → right  → quick move + hold 3-5 detik → quick return → r
```

### Step 4: Check for gaps in 2_clean.py output

```
✅ BAIK: 1 gap > 500ms (antara gesture sessions)
⚠️ BURUK: 15 gaps > 500ms (ada jeda besar di tengah record)
❌ BURUK: max gap = 319260ms (ada jeda 5 menit!)
```

---

## Pipeline Quick Start

### Step 1: Clean raw data

```bash
cd python
python 2_clean.py
```

- Review session summary
- Remove any sessions with bad data
- Press Enter to keep all sessions

### Step 2: Preprocess & extract features

```bash
python 3_preprocess.py
```

Output:
- `data/processed/X_train.npy`, `X_test.npy`
- `data/processed/y_train.npy`, `y_test.npy`
- `data/processed/scaler_params.json`

Check motion score output to verify idle vs gesture separation.

### Step 3: Train model

```bash
python 4_train.py
```

Output:
- `esp32/models/model_mlp.keras` (best checkpoint)
- Training plots in `esp32/models/`

**Minimum requirements for decent accuracy:**
- ≥ 200 windows per class in training set
- Test set has ≥ 10 windows per class

### Step 4: Convert to TFLite

```bash
python 5_convert.py
```

Output:
- `esp32/models/model_mlp.tflite`
- `esp32/firmware/inference/GestureModel_mlp.h`
- `esp32/firmware/inference/inference_config.h`

---

## Flashing ESP32

### 1. Install TFLite Micro

**Option A: Arduino Library Manager**
- Sketch → Include Library → Manage Libraries
- Search: `tflite-micro-arduino-examples`
- Install

**Option B: GitHub**
```bash
cd <sketchbook>/libraries
git clone https://github.com/tensorflow/tflite-micro-arduino-examples
```

### 2. Open & Configure

1. Open `esp32/firmware/inference/inference.ino` in Arduino IDE
2. Tools → Board → ESP32S3 Dev Module
3. Tools → Partition Scheme → Huge APP (3MB No OTA)
4. Upload speed: 921600
5. Flash ESP32

### 3. Select Active Model

In `inference.ino`:

```cpp
#define MODEL_MLP       1
#define MODEL_1DCNN     2
#define MODEL_DEPTHWISE 3

#define ACTIVE_MODEL    MODEL_MLP
```

### 4. Serial Monitor Output

```
======================================================
  ESP32-S3 Gesture Inference
  Active model: MLP
======================================================
[BOOT] Both MPU6050 sensors OK
[BOOT] TFLite Micro ready
[READY] Gesture recognition active at 5Hz

[GESTURE:up] confidence=0.982 inference=10 sample=200
[GESTURE:idle] confidence=0.995 inference=20 sample=400
```

---

## Troubleshooting

### Model predicts idle only

**Cause:** Training data movements are too small or inconsistent.

**Fix:** Record again with:
- Larger movements (45° minimum)
- Longer holds (3-5 seconds)
- Quick returns (≤ 0.5 second)

### Random predictions

**Cause:** Data leakage (overlapping train/test windows).

**Fix:** Session-level split is already implemented. If still happening, check:
- Are you recording with inconsistent pause times?
- Are idle windows captured during movement transitions?

### Test accuracy drops after adding more data

**Cause:** New sessions added to different session-level split groups.

**Fix:** This is expected with session-level split. New sessions may land entirely in train OR test depending on random split. More sessions overall = better metrics.

### "No-Motion" never appears

**Cause:** `MOTION_THRESHOLD` too low for your sensor noise.

**Fix:** After running `3_preprocess.py`, check the motion score output and manually adjust `MOTION_THRESHOLD_VALUE` in `config.py`, then re-run `5_convert.py`.

### val_accuracy stuck at 25% / 0%

**Cause:** Model cannot learn from data (too few windows, overlapping classes).

**Fix:** Record more data. Minimum: 200+ windows total across all classes.

### classification_report error

**Cause:** Test set missing one or more classes (session split put all sessions of a class in train).

**Fix:** This is automatically handled in the updated `4_train.py`. If using old version, add `labels=list(range(config.NUM_CLASSES))` to `classification_report()` call.

---

## Branch: intentional_movement_train

A separate pipeline with **motion threshold detection** that automatically ignores
unintentional movements during inference.

### What it does

```
Sensor data → compute motion_score (RMS)
                 ↓
           motion_score < threshold?
                 ↓         ↓
              YES          NO
        (diam)          (bergerak)
           ↓               ↓
      No output      Run TFLite inference
      [NO-MOTION]     Classify gesture
```

### Key difference from main pipeline

- ESP32 **skips inference** when no motion is detected
- Threshold is **auto-calibrated** from training data (`mean(idle_scores) + std(idle_scores)`)
- Reduces spurious predictions when user is not intentionally gesturing

### How to use

```bash
# Copy data to new branch
mklink /J "intentional_movement_train\data" "python\data"

# Run pipeline from new branch
cd intentional_movement_train
python 3_preprocess.py   # auto-calibrates motion threshold
python 4_train.py
python 5_convert.py

# Flash new firmware
# Upload esp32/firmware/inference/inference.ino from intentional_movement_train
```

---

## Model Architecture

```
Input (79 features)
  ↓
Dense(64) + BatchNorm + Dropout(0.3)
  ↓
Dense(32) + BatchNorm + Dropout(0.2)
  ↓
Dense(5, softmax) → [idle, up, down, left, right]

Total params: ~7,700
Size: ~30 KB (Float32)
```

### Feature Extraction (79 features per 1-second window)

| Group | Count | Description |
|-------|-------|-------------|
| Palm per-axis stats | 36 | mean/std/min/max/range/rms × 6 axes |
| Arm per-axis stats | 36 | mean/std/min/max/range/rms × 6 axes |
| Palm magnitudes | 2 | accel magnitude + gyro magnitude |
| Arm magnitudes | 2 | accel magnitude + gyro magnitude |
| Cross-sensor diff | 3 | palm - arm mean accel (x, y, z) |
| **Total** | **79** | |

### Feature Names

```
palm_ax_mean, palm_ax_std, palm_ax_min, palm_ax_max, palm_ax_range, palm_ax_rms,
palm_ay_mean, ... (6 axes × 6 stats)
palm_az_mean, ...
palm_gx_mean, ... (6 axes × 6 stats)
palm_gy_mean, ...
palm_gz_mean, ...
arm_ax_mean, ... (same 36 features)
...
arm_gz_rms,
palm_accel_mag, palm_gyro_mag,
arm_accel_mag, arm_gyro_mag,
diff_ax_mean, diff_ay_mean, diff_az_mean
```

---

## Configuration Reference

See `python/config.py` for all constants. Key values:

| Constant | Default | Description |
|----------|---------|-------------|
| `WINDOW_SIZE` | 100 | Samples per window (1 sec @ 100Hz) |
| `STEP_SIZE` | 20 | Advance per inference (200ms → 5Hz) |
| `NUM_FEATURES` | 79 | Feature vector size |
| `EPOCHS` | 150 | Max training epochs |
| `BATCH_SIZE` | 32 | Batch size |
| `TRAIN_SPLIT` | 0.8 | Session-level train/test ratio |
| `SESSION_GAP_MS` | 500 | Gap threshold for session detection |
