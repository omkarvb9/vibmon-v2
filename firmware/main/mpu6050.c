// mpu6050.c - see mpu6050.h
//
// Why the FIFO?  With delay()-based polling the MCU decides *when* a sample is
// taken, so jitter from other code ends up in your data and smears the FFT.
// Here the sensor's own clock fills the FIFO at exactly 1 kHz and we just
// collect the samples in bursts. Uniform sampling for free, and far fewer
// I2C transactions (one burst every 20 ms instead of 1000 reads per second).

#include "mpu6050.h"

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "mpu6050";

// Register map (MPU-6000/6050 Register Map, rev 4.2)
#define REG_SMPLRT_DIV   0x19
#define REG_CONFIG       0x1A
#define REG_GYRO_CONFIG  0x1B
#define REG_ACCEL_CONFIG 0x1C
#define REG_FIFO_EN      0x23
#define REG_INT_ENABLE   0x38
#define REG_INT_STATUS   0x3A
#define REG_USER_CTRL    0x6A
#define REG_PWR_MGMT_1   0x6B
#define REG_FIFO_COUNTH  0x72
#define REG_FIFO_R_W     0x74
#define REG_WHO_AM_I     0x75

#define BIT_FIFO_OFLOW_INT 0x10   // INT_STATUS
#define BIT_ACCEL_FIFO_EN  0x08   // FIFO_EN
#define BIT_USER_FIFO_EN   0x40   // USER_CTRL
#define BIT_USER_FIFO_RST  0x04   // USER_CTRL

#define FIFO_BYTES       1024
#define BYTES_PER_SAMPLE 6
#define I2C_TIMEOUT_MS   50

static esp_err_t wr(mpu6050_t *m, uint8_t reg, uint8_t val)
{
    const uint8_t buf[2] = {reg, val};
    return i2c_master_transmit(m->dev, buf, sizeof(buf), I2C_TIMEOUT_MS);
}

static esp_err_t rd(mpu6050_t *m, uint8_t reg, uint8_t *dst, size_t len)
{
    // Write register address, repeated START, read `len` bytes.
    return i2c_master_transmit_receive(m->dev, &reg, 1, dst, len, I2C_TIMEOUT_MS);
}

esp_err_t mpu6050_init(mpu6050_t *m, i2c_master_bus_handle_t bus, uint8_t addr,
                       uint32_t scl_hz, mpu6050_accel_range_t range)
{
    const i2c_device_config_t cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address  = addr,
        .scl_speed_hz    = scl_hz,
    };
    ESP_RETURN_ON_ERROR(i2c_master_bus_add_device(bus, &cfg, &m->dev), TAG, "add device");

    uint8_t who = 0;
    ESP_RETURN_ON_ERROR(rd(m, REG_WHO_AM_I, &who, 1), TAG,
                        "no answer at 0x%02x: check wiring/pins", addr);
    if (who != 0x68) {
        // Many cheap boards carry clones (0x70, 0x72, 0x98...). Usually fine.
        ESP_LOGW(TAG, "WHO_AM_I = 0x%02x (expected 0x68), continuing", who);
    }

    ESP_RETURN_ON_ERROR(wr(m, REG_PWR_MGMT_1, 0x80), TAG, "reset");     // full device reset
    vTaskDelay(pdMS_TO_TICKS(100));
    ESP_RETURN_ON_ERROR(wr(m, REG_PWR_MGMT_1, 0x01), TAG, "wake");      // wake up, PLL clock (X gyro)
    vTaskDelay(pdMS_TO_TICKS(10));

    // DLPF_CFG = 0 -> accel bandwidth 260 Hz, internal rate 8 kHz.
    // Sample rate = 8 kHz / (1 + SMPLRT_DIV) = 8 kHz / 8 = 1 kHz.
    ESP_RETURN_ON_ERROR(wr(m, REG_CONFIG, 0x00), TAG, "config");
    ESP_RETURN_ON_ERROR(wr(m, REG_SMPLRT_DIV, 7), TAG, "smplrt");
    ESP_RETURN_ON_ERROR(wr(m, REG_GYRO_CONFIG, 0x00), TAG, "gyro cfg");
    ESP_RETURN_ON_ERROR(wr(m, REG_ACCEL_CONFIG, (uint8_t)(range << 3)), TAG, "accel cfg");
    ESP_RETURN_ON_ERROR(wr(m, REG_INT_ENABLE, 0x00), TAG, "int"); // we poll, no INT pin needed

    m->lsb_per_g = 16384.0f / (float)(1 << range);   // 2g:16384, 4g:8192, 8g:4096, 16g:2048
    return mpu6050_fifo_reset(m);
}

esp_err_t mpu6050_fifo_reset(mpu6050_t *m)
{
    uint8_t dummy;
    ESP_RETURN_ON_ERROR(wr(m, REG_FIFO_EN, 0x00), TAG, "fifo off");
    ESP_RETURN_ON_ERROR(wr(m, REG_USER_CTRL, BIT_USER_FIFO_RST), TAG, "fifo rst");
    ESP_RETURN_ON_ERROR(wr(m, REG_USER_CTRL, BIT_USER_FIFO_EN), TAG, "fifo en");
    ESP_RETURN_ON_ERROR(wr(m, REG_FIFO_EN, BIT_ACCEL_FIFO_EN), TAG, "accel->fifo");
    return rd(m, REG_INT_STATUS, &dummy, 1);           // clear any stale overflow flag
}

esp_err_t mpu6050_fifo_read(mpu6050_t *m, mpu6050_sample_t *out, size_t max,
                            size_t *n, bool *overflow)
{
    uint8_t status, cnt[2];
    *n = 0;
    *overflow = false;

    ESP_RETURN_ON_ERROR(rd(m, REG_INT_STATUS, &status, 1), TAG, "status");  // read clears flags
    ESP_RETURN_ON_ERROR(rd(m, REG_FIFO_COUNTH, cnt, 2), TAG, "count");
    const uint16_t count = (uint16_t)((cnt[0] << 8) | cnt[1]);

    // 1024 is not a multiple of 6: after an overflow the sample boundaries are
    // lost, so the only safe recovery is a reset.
    // (A count that is momentarily not a multiple of 6 is normal: the chip may be
    // writing a sample right now. We just read the complete samples. Misalignment
    // from a failed read is handled by the caller resetting the FIFO.)
    if ((status & BIT_FIFO_OFLOW_INT) || count >= FIFO_BYTES - (FIFO_BYTES % BYTES_PER_SAMPLE)) {
        *overflow = true;
        return mpu6050_fifo_reset(m);
    }

    size_t avail = count / BYTES_PER_SAMPLE;
    if (avail > max) avail = max;
    if (avail == 0) return ESP_OK;

    // One burst read straight into the caller's buffer (FIFO_R_W does not auto-increment,
    // the chip streams consecutive FIFO bytes).
    ESP_RETURN_ON_ERROR(rd(m, REG_FIFO_R_W, (uint8_t *)out, avail * BYTES_PER_SAMPLE), TAG, "fifo");

    // Sensor sends big-endian, ESP32 is little-endian: swap in place (1 instruction each).
    uint16_t *w = (uint16_t *)out;
    for (size_t i = 0; i < avail * 3; i++) w[i] = __builtin_bswap16(w[i]);

    *n = avail;
    return ESP_OK;
}
