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
 *   - Adafruit MPU6050 by Adafruit
 *
 * Board: ESP32S3 Dev Module
 * Partition: Huge APP (to fit TensorFlow Lite if added later)
 */

#include <Arduino.h>
#include <Wire.h>
#include <MPU6050Manager.h>

// ── Config ──────────────────────────────────────────────────────────────────
#define SERIAL_BAUD        921600
#define READ_INTERVAL_MS   10      // 100Hz = every 10ms
#define CMD_BUFFER_SIZE    32

// ── State ───────────────────────────────────────────────────────────────────
static MPU6050Manager mpu;
static uint32_t last_read_ms = 0;
static bool recording = false;
static char current_label[16] = "idle";
static char cmd_buffer[CMD_BUFFER_SIZE];
static uint8_t cmd_len = 0;

// Accel/Gyro readings
static float palm_data[6];
static float arm_data[6];

// ── Command handling ─────────────────────────────────────────────────────────

void handleCommand(const char* cmd) {
    if (strncmp(cmd, "LABEL:", 6) == 0) {
        strncpy(current_label, cmd + 6, sizeof(current_label) - 1);
        current_label[sizeof(current_label) - 1] = '\0';
        Serial.print("[ACK] LABEL:");
        Serial.println(current_label);
    } else if (strcmp(cmd, "RECORD:START") == 0) {
        recording = true;
        Serial.println("[ACK] RECORD:START");
    } else if (strcmp(cmd, "RECORD:STOP") == 0) {
        recording = false;
        Serial.println("[ACK] RECORD:STOP");
    } else if (strcmp(cmd, "PING") == 0) {
        Serial.println("[PONG]");
    } else if (strcmp(cmd, "STATUS") == 0) {
        Serial.print("[STATUS] sensors=");
        Serial.print(mpu.isPalmOK() ? "palm_ok" : "palm_fail");
        Serial.print(",");
        Serial.print(mpu.isArmOK() ? "arm_ok" : "arm_fail");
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
    Wire.begin(1, 2);   // ESP32-S3 default I2C: SDA=GPIO1, SCL=GPIO2

    delay(1000);  // wait for Serial monitor

    Serial.println("[BOOT] data_recorder.ino starting...");
    Serial.print("[BOOT] Firmware build time: ");
    Serial.println(__TIMESTAMP__);

    bool ok = mpu.begin();
    if (!ok) {
        Serial.println("[ERROR] MPU6050 init failed. Check wiring.");
        if (!mpu.isPalmOK()) Serial.println("  → Palm sensor (0x68) not responding");
        if (!mpu.isArmOK())  Serial.println("  → Arm sensor (0x69) not responding");
    } else {
        Serial.println("[BOOT] Both MPU6050 sensors OK");
    }

    Serial.println("[READY] Send <LABEL:up> <RECORD:START> from Python to begin.");
}

void loop() {
    readCommands();

    uint32_t now = millis();
    if (now - last_read_ms < READ_INTERVAL_MS) return;
    last_read_ms = now;

    // Read sensors
    bool p_ok = mpu.readPalm(palm_data);
    bool a_ok = mpu.readArm(arm_data);

    if (!p_ok || !a_ok) {
        // Only print error once per second to avoid spam
        static uint32_t last_err = 0;
        if (now - last_err > 1000) {
            if (!p_ok) Serial.println("[WARN] Palm read failed");
            if (!a_ok) Serial.println("[WARN] Arm read failed");
            last_err = now;
        }
        return;
    }

    // Send JSON if recording (or always when debugging)
    sendSensorJSON();
}
