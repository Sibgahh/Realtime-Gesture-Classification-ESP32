/**
 * data_recorder.ino — ESP32-S3 dual MPU6050 data streamer.
 *
 * Firmware for Stage 1 of the pipeline. Connects to Python (1_record.py)
 * via USB Serial at 921600 baud and streams labeled sensor data as JSON.
 *
 * Protocol:
 *   ESP32 → Python:  {"t":<ms>,"p":[ax,ay,az,gx,gy,gz],"a":[ax,ay,az,gx,gy,gz]}
 *   Python → ESP32:  <LABEL:gesture>   (set current label)
 *   Python → ESP32:  <RECORD:START>    (start streaming with label prefix)
 *   Python → ESP32:  <RECORD:STOP>     (stop recording)
 *
 * Install libraries via Arduino Library Manager:
 *   - MPU6050 by Electronic Cats (or compatible)
 *
 * Board: ESP32S3 Dev Module
 * Partition: Huge APP (to fit TensorFlow Lite if added later)
 */

#include <Arduino.h>
#include <Wire.h>
#include <MPU6050.h>

// ── Config ──────────────────────────────────────────────────────────────────
#define SERIAL_BAUD        921600
#define READ_INTERVAL_MS   10      // 100Hz = every 10ms
#define CMD_BUFFER_SIZE    32
#define BUZZER_PIN         8      // GPIO8

// ── Buzzer helper ──────────────────────────────────────────────────────────

void beep(int times, int duration_ms = 100) {
    for (int i = 0; i < times; i++) {
        digitalWrite(BUZZER_PIN, HIGH);
        delay(duration_ms);
        digitalWrite(BUZZER_PIN, LOW);
        delay(100);
    }
}

// ── Sensors ─────────────────────────────────────────────────────────────────
MPU6050 mpu_palm(0x69);  // AD0 → 3V3
MPU6050 mpu_arm(0x68);   // AD0 floating (unconnected)

// ── State ───────────────────────────────────────────────────────────────────
static uint32_t last_read_ms = 0;
static bool recording = false;
static char current_label[16] = "idle";
static char cmd_buffer[CMD_BUFFER_SIZE];
static uint8_t cmd_len = 0;

// Accel/Gyro readings
static int16_t palm_raw[6];  // ax, ay, az, gx, gy, gz (raw int16)
static int16_t arm_raw[6];
static float palm_data[6];   // converted to m/s² and °/s
static float arm_data[6];

// ── Command handling ─────────────────────────────────────────────────────────

void handleCommand(const char* cmd) {
    // Strip optional angle brackets < >
    const char* p = cmd;
    while (*p == ' ') p++;  // skip leading spaces
    if (*p == '<') {
        p++;
        size_t len = strlen(p);
        if (len > 0 && p[len - 1] == '>') {
            ((char*)p)[len - 1] = '\0';  // strip trailing >
        }
    }

    if (strncmp(p, "LABEL:", 6) == 0) {
        strncpy(current_label, p + 6, sizeof(current_label) - 1);
        current_label[sizeof(current_label) - 1] = '\0';
        Serial.print("[ACK] LABEL:");
        Serial.println(current_label);
    } else if (strcmp(p, "RECORD:START") == 0) {
        recording = true;
        Serial.println("[ACK] RECORD:START");
        beep(2, 80);   // 2 short beeps = recording started
    } else if (strcmp(p, "RECORD:STOP") == 0) {
        recording = false;
        Serial.println("[ACK] RECORD:STOP");
        beep(1, 200);  // 1 long beep = recording stopped
    } else if (strcmp(p, "PING") == 0) {
        Serial.println("[PONG]");
    } else if (strcmp(p, "STATUS") == 0) {
        Serial.print("[STATUS] sensors=");
        Serial.print(mpu_palm.testConnection() ? "palm_ok" : "palm_fail");
        Serial.print(",");
        Serial.print(mpu_arm.testConnection() ? "arm_ok" : "arm_fail");
        Serial.print(", label=");
        Serial.print(current_label);
        Serial.print(", recording=");
        Serial.println(recording ? "yes" : "no");
    } else {
        Serial.print("[UNKNOWN] ");
        Serial.println(cmd);
    }
}

void readCommands() {
    while (Serial.available()) {
        char c = Serial.read();
        if (c == '\n' || c == '\r') {
            if (cmd_len > 0) {
                cmd_buffer[cmd_len] = '\0';
                handleCommand(cmd_buffer);
                cmd_len = 0;
            }
        } else {
            if (cmd_len < CMD_BUFFER_SIZE - 1) {
                cmd_buffer[cmd_len++] = c;
            } else {
                cmd_len = 0;  // overflow — discard
            }
        }
    }
}

// ── JSON output ──────────────────────────────────────────────────────────────

void sendSensorJSON() {
    // Format: {"t":<ms>,"p":[ax,ay,az,gx,gy,gz],"a":[ax,ay,az,gx,gy,gz]}
    Serial.print("{\"t\":");
    Serial.print(millis());
    Serial.print(",\"p\":[");
    Serial.print(palm_data[0], 4); Serial.print(",");
    Serial.print(palm_data[1], 4); Serial.print(",");
    Serial.print(palm_data[2], 4); Serial.print(",");
    Serial.print(palm_data[3], 4); Serial.print(",");
    Serial.print(palm_data[4], 4); Serial.print(",");
    Serial.print(palm_data[5], 4);
    Serial.print("],\"a\":[");
    Serial.print(arm_data[0], 4); Serial.print(",");
    Serial.print(arm_data[1], 4); Serial.print(",");
    Serial.print(arm_data[2], 4); Serial.print(",");
    Serial.print(arm_data[3], 4); Serial.print(",");
    Serial.print(arm_data[4], 4); Serial.print(",");
    Serial.print(arm_data[5], 4);
    Serial.println("]}");
}

// ── Setup / Loop ─────────────────────────────────────────────────────────────

void setup() {
    Serial.begin(SERIAL_BAUD);
    Wire.begin(5, 6);   // SDA=GPIO5, SCL=GPIO6

    // Init buzzer
    pinMode(BUZZER_PIN, OUTPUT);
    digitalWrite(BUZZER_PIN, LOW);

    delay(1000);  // wait for Serial monitor

    Serial.println("[BOOT] data_recorder.ino starting...");
    Serial.print("[BOOT] Firmware build time: ");
    Serial.println(__TIMESTAMP__);

    // Initialize MPU6050 sensors
    mpu_palm.initialize();
    mpu_arm.initialize();

    bool palm_ok = mpu_palm.testConnection();
    bool arm_ok = mpu_arm.testConnection();

    if (!palm_ok || !arm_ok) {
        Serial.println("[ERROR] MPU6050 init failed. Check wiring.");
        if (!palm_ok) Serial.println("  → Palm sensor (0x69) not responding");
        if (!arm_ok)  Serial.println("  → Arm sensor (0x68) not responding");
        beep(3, 200);  // 3 short beeps = error
    } else {
        Serial.println("[BOOT] Both MPU6050 sensors OK");
        beep(1, 100);  // 1 short beep = OK
    }

    // Set accelerometer range to ±8g (ACCEL_FS_SEL=2)
    mpu_palm.setFullScaleAccelRange(MPU6050_ACCEL_FS_8);
    mpu_arm.setFullScaleAccelRange(MPU6050_ACCEL_FS_8);

    // Set gyro range to ±500°/s (GYRO_FS_SEL=1)
    mpu_palm.setFullScaleGyroRange(MPU6050_GYRO_FS_500);
    mpu_arm.setFullScaleGyroRange(MPU6050_GYRO_FS_500);

    Serial.println("[READY] Send <LABEL:up> <RECORD:START> from Python to begin.");
}

void loop() {
    readCommands();

    uint32_t now = millis();
    if (now - last_read_ms < READ_INTERVAL_MS) return;
    last_read_ms = now;

    // Read sensors (raw int16 values)
    mpu_palm.getMotion6(&palm_raw[0], &palm_raw[1], &palm_raw[2],
                        &palm_raw[3], &palm_raw[4], &palm_raw[5]);
    mpu_arm.getMotion6(&arm_raw[0], &arm_raw[1], &arm_raw[2],
                       &arm_raw[3], &arm_raw[4], &arm_raw[5]);

    // Convert to physical units
    // Accel: ±8g range → 4096 LSB/g → m/s² = raw * 9.81 / 4096
    // Gyro: ±500°/s range → 65.5 LSB/(°/s) → °/s = raw / 65.5
    const float accel_scale = 9.81f / 4096.0f;
    const float gyro_scale = 1.0f / 65.5f;

    for (int i = 0; i < 3; i++) {
        palm_data[i] = palm_raw[i] * accel_scale;  // accel → m/s²
        arm_data[i] = arm_raw[i] * accel_scale;
    }
    for (int i = 3; i < 6; i++) {
        palm_data[i] = palm_raw[i] * gyro_scale;   // gyro → °/s
        arm_data[i] = arm_raw[i] * gyro_scale;
    }

    // Send JSON
    sendSensorJSON();
}
