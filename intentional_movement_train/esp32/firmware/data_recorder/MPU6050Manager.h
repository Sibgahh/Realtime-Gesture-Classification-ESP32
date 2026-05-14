/**
 * MPU6050Manager.h — manages two MPU6050 sensors on a shared I2C bus.
 *
 * Hardware:
 *   Palm sensor: AD0 LOW  → I2C address 0x68
 *   Arm  sensor: AD0 HIGH → I2C address 0x69
 *   Bus: ESP32-S3 default I2C (SDA=GPIO1, SCL=GPIO2)
 *
 * Setup:
 *   MPU6050Manager mgr;
 *   mgr.begin();          // init both sensors
 *   mgr.readPalm(data);   // fill 6 floats: ax, ay, az, gx, gy, gz
 *   mgr.readArm(data);
 *   bool ok = mgr.isAllOK(); // true if both sensors respond
 */

#ifndef MPU6050_MANAGER_H
#define MPU6050_MANAGER_H

#include <Arduino.h>
#include <Wire.h>

// I2C addresses
#define MPU6050_ADDR_PALM  0x68   // AD0 LOW
#define MPU6050_ADDR_ARM   0x69   // AD0 HIGH

// MPU6050 registers
#define MPU6050_REG_PWR_MGMT_1   0x6B
#define MPU6050_REG_SMPLRT_DIV   0x19
#define MPU6050_REG_CONFIG       0x1A
#define MPU6050_REG_ACCEL_CONFIG  0x1C
#define MPU6050_REG_ACCEL_XOUT_H  0x3B
#define MPU6050_REG_GYRO_XOUT_H   0x43

// Full-scale range: 0 = ±2g, 1 = ±4g, 2 = ±8g, 3 = ±16g  (accel)
//                  0 = ±250, 1 = ±500, 2 = ±1000, 3 = ±2000 °/s (gyro)
#define ACCEL_FS  2   // ±8g
#define GYRO_FS   1   // ±500 °/s

// Scale factors (for raw → m/s² and °/s)
#define ACCEL_SCALE_2G   16384.0f
#define ACCEL_SCALE_4G   8192.0f
#define ACCEL_SCALE_8G   4096.0f
#define ACCEL_SCALE_16G  2048.0f
#define GYRO_SCALE_250   131.0f
#define GYRO_SCALE_500   65.5f
#define GYRO_SCALE_1000  32.8f
#define GYRO_SCALE_2000  16.4f

class MPU6050Manager {
public:
    MPU6050Manager();

    // Init both sensors. Call once in setup().
    bool begin();

    // Read one sensor. Fills arr[6] = {ax, ay, az, gx, gy, gz} in m/s² and °/s.
    // Returns true on success.
    bool readSensor(uint8_t addr, float arr[6]);

    // Convenience wrappers
    inline bool readPalm(float arr[6]) { return readSensor(MPU6050_ADDR_PALM, arr); }
    inline bool readArm(float arr[6])  { return readSensor(MPU6050_ADDR_ARM,  arr); }

    // True if both sensors responded to WHO_AM_I at init
    inline bool isAllOK() const { return _palm_ok && _arm_ok; }
    inline bool isPalmOK() const { return _palm_ok; }
    inline bool isArmOK()  const { return _arm_ok; }

private:
    bool _palm_ok;
    bool _arm_ok;

    bool writeRegister(uint8_t addr, uint8_t reg, uint8_t value);
    bool readRegisters(uint8_t addr, uint8_t reg, uint8_t count, uint8_t* dest);

    // Returns float scale for current ACCEL_FS / GYRO_FS
    static inline float accelScale() {
        switch (ACCEL_FS) {
            case 0: return ACCEL_SCALE_2G;
            case 1: return ACCEL_SCALE_4G;
            case 2: return ACCEL_SCALE_8G;
            default: return ACCEL_SCALE_16G;
        }
    }
    static inline float gyroScale() {
        switch (GYRO_FS) {
            case 0: return GYRO_SCALE_250;
            case 1: return GYRO_SCALE_500;
            case 2: return GYRO_SCALE_1000;
            default: return GYRO_SCALE_2000;
        }
    }
};

#endif  // MPU6050_MANAGER_H
