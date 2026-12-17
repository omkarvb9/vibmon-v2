// mpu6050.h - minimal, FIFO-based MPU6050 accelerometer driver (ESP-IDF i2c_master API)
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "driver/i2c_master.h"

#define MPU6050_ADDR_DEFAULT   0x68   // AD0 pin low (GY-521 default)
#define MPU6050_FIFO_MAX_SAMPLES 170  // 1024-byte FIFO / 6 bytes per accel sample

// One accelerometer sample, raw counts. 6 bytes, same layout as the FIFO.
typedef struct {
    int16_t x, y, z;
} mpu6050_sample_t;

typedef enum {
    MPU6050_ACCEL_2G  = 0,
    MPU6050_ACCEL_4G  = 1,
    MPU6050_ACCEL_8G  = 2,
    MPU6050_ACCEL_16G = 3,
} mpu6050_accel_range_t;

typedef struct {
    i2c_master_dev_handle_t dev;
    float lsb_per_g;          // counts per g for the selected range
} mpu6050_t;

// Configure for 1 kHz accelerometer sampling into the on-chip FIFO.
esp_err_t mpu6050_init(mpu6050_t *m, i2c_master_bus_handle_t bus, uint8_t addr,
                       uint32_t scl_hz, mpu6050_accel_range_t range);

// Empty the FIFO and restart filling it.
esp_err_t mpu6050_fifo_reset(mpu6050_t *m);

// Read every complete sample currently in the FIFO (at most `max`).
// *n receives the number of samples written to `out`.
// *overflow is set if the FIFO overflowed (samples were lost);
// the FIFO is reset automatically and *n is 0.
// On an I2C error the caller should call mpu6050_fifo_reset() before reading again.
esp_err_t mpu6050_fifo_read(mpu6050_t *m, mpu6050_sample_t *out, size_t max,
                            size_t *n, bool *overflow);
