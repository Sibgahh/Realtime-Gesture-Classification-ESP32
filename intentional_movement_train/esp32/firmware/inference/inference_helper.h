/**
 * inference_helper.h — feature extraction, normalization, and circular buffer
 * for gesture inference on ESP32-S3.
 *
 * Feature order MUST match FEATURE_NAMES in config.py exactly.
 * The 79 features are:
 *   0-35  palm:  mean/std/min/max/range/rms per axis (6 stats × 6 axes)
 *   36-71 arm:   same
 *   72-73 palm_accel_mag, palm_gyro_mag  (mean magnitude over window)
 *   74-75 arm_accel_mag,  arm_gyro_mag
 *   76-78 diff_ax_mean, diff_ay_mean, diff_az_mean  (palm - arm mean accel)
 */

#ifndef INFERENCE_HELPER_H
#define INFERENCE_HELPER_H

#include <Arduino.h>
#include <inference_config.h>

// ── Circular buffer ─────────────────────────────────────────────────────────

#define CIRCULAR_BUFFER_SIZE  WINDOW_SIZE   // 100 samples

struct CircularBuffer {
    // Each sample: 12 floats (palm[6] + arm[6])
    float samples[CIRCULAR_BUFFER_SIZE][12];
    uint16_t head = 0;
    uint16_t count = 0;

    inline void push(const float palm[6], const float arm[6]) {
        for (int i = 0; i < 6; i++) samples[head][i]     = palm[i];
        for (int i = 0; i < 6; i++) samples[head][6 + i] = arm[i];
        head = (head + 1) % CIRCULAR_BUFFER_SIZE;
        if (count < CIRCULAR_BUFFER_SIZE) count++;
    }

    // Read N samples back from newest (oldest at (head - N) mod size)
    // Fills win[N][12]. Returns actual count filled (≤ N).
    uint16_t read_last(float win[][12], uint16_t n) {
        n = min(n, count);
        for (uint16_t i = 0; i < n; i++) {
            uint16_t idx = (head - n + i) % CIRCULAR_BUFFER_SIZE;
            for (int j = 0; j < 12; j++) win[n - 1 - i][j] = samples[idx][j];
        }
        return n;
    }

    inline void reset() { head = 0; count = 0; }
    inline uint16_t available() const { return count; }
};

struct FeatureBuffer {
    float features[NUM_FEATURES];
    bool valid = false;
};

/**
 * extract_features — extract 79 features from a WINDOW_SIZE × 12 sample window.
 * Must exactly match 3_preprocess.py::extract_features().
 *
 * win: WINDOW_SIZE × 12 array (palm[0..5]=ax,ay,az,gx,gy,gz; arm[6..11]=same)
 * Returns number of features filled (79).
 */
uint16_t extract_features(const float win[][12], float feat[NUM_FEATURES]) {
    float palm_sum[6] = {0}, palm_ss[6] = {0};
    float arm_sum[6]  = {0}, arm_ss[6]  = {0};
    float palm_accel_mags[CIRCULAR_BUFFER_SIZE];
    float arm_accel_mags[CIRCULAR_BUFFER_SIZE];
    float palm_gyro_mags[CIRCULAR_BUFFER_SIZE];
    float arm_gyro_mags[CIRCULAR_BUFFER_SIZE];
    float palm_min[6], palm_max[6];
    float arm_min[6],  arm_max[6];

    uint16_t N = WINDOW_SIZE;

    // Init
    for (int i = 0; i < 6; i++) {
        palm_min[i] = palm_max[i] = win[0][i];
        arm_min[i]  = arm_max[i]  = win[0][6 + i];
    }

    for (uint16_t t = 0; t < N; t++) {
        // Palm
        for (int i = 0; i < 6; i++) {
            float v = win[t][i];
            palm_sum[i] += v;
            palm_ss[i]  += v * v;
            if (v < palm_min[i]) palm_min[i] = v;
            if (v > palm_max[i]) palm_max[i] = v;
        }
        float ax = win[t][0], ay = win[t][1], az = win[t][2];
        float gx = win[t][3], gy = win[t][4], gz = win[t][5];
        palm_accel_mags[t] = sqrtf(ax*ax + ay*ay + az*az);
        palm_gyro_mags[t]  = sqrtf(gx*gx + gy*gy + gz*gz);

        // Arm
        for (int i = 0; i < 6; i++) {
            float v = win[t][6 + i];
            arm_sum[i] += v;
            arm_ss[i]  += v * v;
            if (v < arm_min[i]) arm_min[i] = v;
            if (v > arm_max[i]) arm_max[i] = v;
        }
        float ax_a = win[t][6], ay_a = win[t][7], az_a = win[t][8];
        float gx_a = win[t][9], gy_a = win[t][10], gz_a = win[t][11];
        arm_accel_mags[t] = sqrtf(ax_a*ax_a + ay_a*ay_a + az_a*az_a);
        arm_gyro_mags[t]  = sqrtf(gx_a*gx_a + gy_a*gy_a + gz_a*gz_a);
    }

    uint16_t f = 0;

    // Palm per-axis: mean, std, min, max, range, rms (6 stats × 6 axes = 36)
    for (int i = 0; i < 6; i++) {
        float mean = palm_sum[i] / N;
        float var  = palm_ss[i] / N - mean * mean;
        float std  = (var > 0) ? sqrtf(var) : 0.0f;
        feat[f++] = mean;
        feat[f++] = std;
        feat[f++] = palm_min[i];
        feat[f++] = palm_max[i];
        feat[f++] = palm_max[i] - palm_min[i];
        feat[f++] = sqrtf(palm_ss[i] / N); // RMS
    }

    // Arm per-axis (36)
    for (int i = 0; i < 6; i++) {
        float mean = arm_sum[i] / N;
        float var  = arm_ss[i] / N - mean * mean;
        float std  = (var > 0) ? sqrtf(var) : 0.0f;
        feat[f++] = mean;
        feat[f++] = std;
        feat[f++] = arm_min[i];
        feat[f++] = arm_max[i];
        feat[f++] = arm_max[i] - arm_min[i];
        feat[f++] = sqrtf(arm_ss[i] / N); // RMS
    }

    // Palm magnitudes (2)
    float palm_accel_sum = 0, palm_gyro_sum = 0;
    for (uint16_t t = 0; t < N; t++) {
        palm_accel_sum += palm_accel_mags[t];
        palm_gyro_sum  += palm_gyro_mags[t];
    }
    feat[f++] = palm_accel_sum / N;
    feat[f++] = palm_gyro_sum  / N;

    // Arm magnitudes (2)
    float arm_accel_sum = 0, arm_gyro_sum = 0;
    for (uint16_t t = 0; t < N; t++) {
        arm_accel_sum += arm_accel_mags[t];
        arm_gyro_sum  += arm_gyro_mags[t];
    }
    feat[f++] = arm_accel_sum / N;
    feat[f++] = arm_gyro_sum  / N;

    // Cross-sensor accel diff (palm - arm mean, 3 values)
    feat[f++] = palm_sum[0] / N - arm_sum[0] / N;  // ax diff
    feat[f++] = palm_sum[1] / N - arm_sum[1] / N;  // ay diff
    feat[f++] = palm_sum[2] / N - arm_sum[2] / N;  // az diff

    return f;  // should equal NUM_FEATURES
}

// ── Normalization ───────────────────────────────────────────────────────────

/**
 * normalize — z-score normalize feat[] in-place using scaler params.
 * feat[i] = (feat[i] - SCALER_MEAN[i]) / SCALER_STD[i]
 */
inline void normalize_features(float feat[NUM_FEATURES]) {
    for (int i = 0; i < NUM_FEATURES; i++) {
        float std = SCALER_STD[i];
        if (std > 1e-6f) {
            feat[i] = (feat[i] - SCALER_MEAN[i]) / std;
        } else {
            feat[i] = 0.0f;
        }
    }
}

// ── Argmax ────────────────────────────────────────────────────────────────────

inline int argmax_float(const float arr[], int n) {
    int idx = 0;
    float best = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] > best) {
            best = arr[i];
            idx = i;
        }
    }
    return idx;
}

// ── Motion score ──────────────────────────────────────────────────────────────

/**
 * compute_motion_score — RMS of all 12 sensor values over a window.
 *
 * Higher = more motion. If motion_score is below MOTION_THRESHOLD,
 * the ESP32 skips inference and assumes the user is idle.
 *
 * win: pointer to start of WINDOW_SIZE × 12 sample buffer
 * Returns scalar RMS motion score in m/s²-equivalent units.
 */
inline float compute_motion_score(const float win[][12]) {
    float sum_sq = 0.0f;
    uint16_t N = WINDOW_SIZE;  // use full window for stability
    for (uint16_t t = 0; t < N; t++) {
        for (int j = 0; j < 12; j++) {
            float v = win[t][j];
            sum_sq += v * v;
        }
    }
    return sqrtf(sum_sq / (N * 12.0f));
}


// ── LED helpers ──────────────────────────────────────────────────────────────

#if defined(CONFIG_IDF_TARGET_ESP32S3)
    // ESP32-S3 DevKit boards often have an RGB LED on GPIO 48
    // If using a custom board, adjust pin numbers here.
    #define LED_RED    48
    #define LED_GREEN  45
    #define LED_BLUE   21
    // Or set to -1 if using external LEDs
#else
    // Fallback GPIO pins (adjust for your hardware)
    #define LED_RED    1
    #define LED_GREEN  2
    #define LED_BLUE   3
#endif

void led_init() {
    pinMode(LED_RED,    OUTPUT);
    pinMode(LED_GREEN,  OUTPUT);
    pinMode(LED_BLUE,   OUTPUT);
    digitalWrite(LED_RED,   LOW);
    digitalWrite(LED_GREEN, LOW);
    digitalWrite(LED_BLUE,  LOW);
}

void led_show_class(int class_idx) {
    // idle=0, up=1, down=2, left=3, right=4
    digitalWrite(LED_RED,   (class_idx == 1) ? HIGH : LOW);
    digitalWrite(LED_GREEN, (class_idx == 2) ? HIGH : LOW);
    digitalWrite(LED_BLUE,  (class_idx == 3 || class_idx == 4) ? HIGH : LOW);
}

void led_off() {
    digitalWrite(LED_RED,   LOW);
    digitalWrite(LED_GREEN, LOW);
    digitalWrite(LED_BLUE,  LOW);
}

// Non-blocking blink (call in loop())
void blink_led(uint8_t pin, unsigned long duration_ms = 150) {
    static unsigned long blink_start = 0;
    static bool blink_state = false;
    static uint8_t blink_pin = 0xFF;

    if (pin != blink_pin) {
        blink_pin = pin;
        blink_start = millis();
        blink_state = true;
        digitalWrite(pin, HIGH);
        return;
    }

    if (blink_state && (millis() - blink_start >= duration_ms)) {
        digitalWrite(pin, LOW);
        blink_state = false;
    }
}

#endif  // INFERENCE_HELPER_H
