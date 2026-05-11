/**
 * MPU6050Manager.cpp — implementation of MPU6050Manager class.
 */

#include "MPU6050Manager.h"

// ── Constructor ───────────────────────────────────────────────────────────

MPU6050Manager::MPU6050Manager()
    : _palm_ok(false), _arm_ok(false) {}

// ── begin() — init both sensors ─────────────────────────────────────────────

bool MPU6050Manager::begin() {
    _palm_ok = false;
    _arm_ok  = false;

    // Check WHO_AM_I for each sensor
    uint8_t who_palm = 0, who_arm = 0;
    bool palm_who = readRegisters(MPU6050_ADDR_PALM, 0x75, 1, &who_palm);
    bool arm_who  = readRegisters(MPU6050_ADDR_ARM,  0x75, 1, &who_arm);

    if (palm_who && who_palm == 0x68) {
        _palm_ok = true;
    }
    if (arm_who && who_arm == 0x68) {
        // MPU6050 WHO_AM_I is always 0x68
        _arm_ok = true;
    }

    if (!_palm_ok || !_arm_ok) {
        return false;
    }

    // Configure both sensors identically
    uint8_t ok_count = 0;

    // PWR_MGMT_1: wake up, use best available clock (auto-select)
    ok_count += writeRegister(MPU6050_ADDR_PALM, MPU6050_REG_PWR_MGMT_1, 0x01);
    ok_count += writeRegister(MPU6050_ADDR_ARM,  MPU6050_REG_PWR_MGMT_1, 0x01);

    // SMPLRT_DIV: sample rate = 1kHz / (9+1) = 100Hz
    ok_count += writeRegister(MPU6050_ADDR_PALM, MPU6050_REG_SMPLRT_DIV, 0x09);
    ok_count += writeRegister(MPU6050_ADDR_ARM,  MPU6050_REG_SMPLRT_DIV, 0x09);

    // CONFIG: DLPF ~44Hz bandwidth (register = 3)
    ok_count += writeRegister(MPU6050_ADDR_PALM, MPU6050_REG_CONFIG, 0x03);
    ok_count += writeRegister(MPU6050_ADDR_ARM,  MPU6050_REG_CONFIG, 0x03);

    // ACCEL_CONFIG: ±8g (ACCEL_FS=2 → bits 0b10)
    ok_count += writeRegister(MPU6050_ADDR_PALM, MPU6050_REG_ACCEL_CONFIG, 0x10);
    ok_count += writeRegister(MPU6050_ADDR_ARM,  MPU6050_REG_ACCEL_CONFIG, 0x10);

    // GYRO_CONFIG: ±500 °/s (GYRO_FS=1 → bits 0b01, in register 0x1B)
    ok_count += writeRegister(MPU6050_ADDR_PALM, 0x1B, 0x08);
    ok_count += writeRegister(MPU6050_ADDR_ARM,  0x1B, 0x08);

    return (ok_count == 12);  // 6 writes × 2 sensors = 12
}

// ── readSensor ──────────────────────────────────────────────────────────────

bool MPU6050Manager::readSensor(uint8_t addr, float arr[6]) {
    uint8_t raw[14];  // 6 accel + 2 temp + 6 gyro = 14 bytes

    // Read starting from ACCEL_XOUT_H (0x3B) — all 14 registers at once
    if (!readRegisters(addr, MPU6050_REG_ACCEL_XOUT_H, 14, raw)) {
        return false;
    }

    // Convert big-endian to host byte order
    int16_t ax = (int16_t)(raw[0]  << 8 | raw[1]);
    int16_t ay = (int16_t)(raw[2]  << 8 | raw[3]);
    int16_t az = (int16_t)(raw[4]  << 8 | raw[5]);
    // raw[6:7] = temperature — skip
    int16_t gx = (int16_t)(raw[8]  << 8 | raw[9]);
    int16_t gy = (int16_t)(raw[10] << 8 | raw[11]);
    int16_t gz = (int16_t)(raw[12] << 8 | raw[13]);

    float a_scale = accelScale();
    float g_scale = gyroScale();

    arr[0] = (float)ax / a_scale;   // ax  in m/s²
    arr[1] = (float)ay / a_scale;   // ay
    arr[2] = (float)az / a_scale;   // az
    arr[3] = (float)gx / g_scale;   // gx  in °/s
    arr[4] = (float)gy / g_scale;   // gy
    arr[5] = (float)gz / g_scale;   // gz

    return true;
}

// ── Private helpers ──────────────────────────────���──────────────────────────

bool MPU6050Manager::writeRegister(uint8_t addr, uint8_t reg, uint8_t value) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    Wire.write(value);
    uint8_t error = Wire.endTransmission();
    return (error == 0);
}

bool MPU6050Manager::readRegisters(uint8_t addr, uint8_t reg, uint8_t count, uint8_t* dest) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    uint8_t error = Wire.endTransmission(false);
    if (error != 0) return false;

    uint8_t received = Wire.requestFrom((uint8_t)addr, (uint8_t)count, (uint8_t)true);
    if (received != count) return false;

    for (uint8_t i = 0; i < count; i++) {
        dest[i] = Wire.read();
    }
    return true;
}