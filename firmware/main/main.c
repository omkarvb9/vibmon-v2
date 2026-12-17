// main.c - Vibration Monitor v2
//
// Two FreeRTOS tasks connected by a pool of two frame buffers (ping-pong):
//
//   acq_task  (core 1, high priority)          proc_task (core 0, lower priority)
//   every 20 ms: burst-read MPU6050 FIFO  -->  FFT features  -->  stream to PC
//   fill a 1024-sample frame              full     or TinyML inference
//                                         queue
//                     <-- free queue  <--  give the buffer back
//
// While proc_task works on one buffer, acq_task fills the other, so slow
// processing never stalls sampling. If processing ever falls behind, the
// acquisition side drops a whole frame and flags it (no silent gaps).

#include <stdio.h>
#include <string.h>

#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#include "spectral_features.h"
#include "ml.h"
#include "mpu6050.h"
#include "stream.h"

static const char *TAG = "vibmon";

#define POLL_MS     20          // FIFO holds 170 ms of data; 20 ms polling = big safety margin
#define NUM_BUFS    2

typedef struct {
    int16_t  xyz[FEAT_N * 3];   // 6 KB of interleaved raw samples
    uint32_t seq;               // frame number
    bool     discont;           // samples were lost right before this frame
} frame_t;

static frame_t       s_frames[NUM_BUFS];
static QueueHandle_t s_free_q;  // indices of empty buffers
static QueueHandle_t s_full_q;  // indices of filled buffers
static mpu6050_t     s_mpu;

// Health counters (written by acq_task, read by proc_task; 32-bit reads are atomic on ESP32)
static volatile uint32_t s_samples, s_overflows, s_dropped_frames, s_i2c_errors;

// Samples were lost: start the current frame again from scratch and make sure
// whichever frame comes next is flagged as discontinuous.
static void restart_frame(int cur, size_t *fill, bool *discont)
{
    *fill = 0;
    if (cur >= 0) {
        s_frames[cur].discont = true;   // buffer is already ours: flag it directly
    } else {
        *discont = true;                // flag the next buffer we take
    }
}

// ---------------------------------------------------------------------------
static void acq_task(void *arg)
{
    static mpu6050_sample_t chunk[MPU6050_FIFO_MAX_SAMPLES];
    int cur = -1;               // buffer being filled (-1 = none)
    size_t fill = 0;
    uint32_t seq = 0;
    bool discont = true;        // first frame starts a new segment

    mpu6050_fifo_reset(&s_mpu);
    TickType_t last_wake = xTaskGetTickCount();

    for (;;) {
        // vTaskDelayUntil: fixed period, no drift (unlike vTaskDelay, which waits
        // 20 ms *after* the work, so the period becomes 20 ms + work time).
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(POLL_MS));

        size_t n;
        bool ovf;
        if (mpu6050_fifo_read(&s_mpu, chunk, MPU6050_FIFO_MAX_SAMPLES, &n, &ovf) != ESP_OK) {
            // A failed burst read may have consumed part of a sample from the FIFO.
            // Resynchronise: empty the FIFO and drop the partial frame.
            s_i2c_errors++;
            mpu6050_fifo_reset(&s_mpu);
            restart_frame(cur, &fill, &discont);
            continue;
        }
        if (ovf) {                       // lost samples: current frame is no longer continuous
            s_overflows++;
            restart_frame(cur, &fill, &discont);
            continue;
        }
        s_samples += n;

        for (size_t i = 0; i < n;) {
            if (cur < 0) {               // need a fresh buffer
                if (xQueueReceive(s_free_q, &cur, 0) != pdTRUE) {
                    cur = -1;            // processing is behind: drop the rest of this chunk
                    s_dropped_frames++;
                    discont = true;
                    break;
                }
                s_frames[cur].discont = discont;
                discont = false;
            }
            size_t take = n - i;
            if (take > FEAT_N - fill) take = FEAT_N - fill;
            memcpy(&s_frames[cur].xyz[fill * 3], &chunk[i], take * sizeof(mpu6050_sample_t));
            fill += take;
            i += take;

            if (fill == FEAT_N) {        // frame complete -> hand over
                s_frames[cur].seq = seq++;
                xQueueSend(s_full_q, &cur, 0);
                cur = -1;
                fill = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
static void proc_task(void *arg)
{
    static float feats[FEAT_DIM];
    float rms[3];

#if CONFIG_VM_MODE_INFER
    const bool have_model = (ml_init() == 0);
    float probs[16], smooth[16] = {0};
    const int nc = have_model ? ml_num_classes() : 0;
    const int64_t t_start = esp_timer_get_time();
#endif

    for (;;) {
        int idx;
        xQueueReceive(s_full_q, &idx, portMAX_DELAY);   // sleeps until a frame is ready
        frame_t *f = &s_frames[idx];

        const int64_t t0 = esp_timer_get_time();
        features_compute(f->xyz, s_mpu.lsb_per_g, feats, rms);
        const int64_t t1 = esp_timer_get_time();

#if CONFIG_VM_MODE_STREAM
        stream_send(f->seq, f->discont ? STREAM_FLAG_DISCONT : 0, f->xyz, FEAT_N,
                    (uint16_t)s_mpu.lsb_per_g, feats);
        (void)t0; (void)t1; (void)rms;
#else
        if (have_model) {
            const int64_t t2 = esp_timer_get_time();
            ml_predict(feats, probs);
            const int64_t t3 = esp_timer_get_time();

            // Exponential smoothing over frames: removes single-frame flicker
            int best = 0;
            for (int c = 0; c < nc && c < 16; c++) {
                smooth[c] = 0.6f * smooth[c] + 0.4f * probs[c];
                if (smooth[c] > smooth[best]) best = c;
            }
            printf("[%5lu] %-10s %3.0f%%  rms(g) %.3f %.3f %.3f  fft %lld us  nn %lld us\n",
                   (unsigned long)f->seq, ml_class_name(best), 100.0f * smooth[best],
                   rms[0], rms[1], rms[2], t1 - t0, t3 - t2);
        } else {
            printf("[%5lu] no model  rms(g) %.3f %.3f %.3f  fft %lld us\n",
                   (unsigned long)f->seq, rms[0], rms[1], rms[2], t1 - t0);
        }

        if (f->seq % 10 == 9) {          // health report every ~10 s
            const float secs = (float)(esp_timer_get_time() - t_start) / 1e6f;
            ESP_LOGI(TAG, "fs=%.1f Hz  overflows=%lu  dropped=%lu  i2c_err=%lu  arena=%u B  free heap=%lu B",
                     (float)s_samples / secs, (unsigned long)s_overflows,
                     (unsigned long)s_dropped_frames, (unsigned long)s_i2c_errors,
                     (unsigned)ml_arena_used(), (unsigned long)esp_get_free_heap_size());
        }
#endif
        xQueueSend(s_free_q, &idx, 0);   // buffer can be reused
    }
}

// ---------------------------------------------------------------------------
void app_main(void)   // app_main itself runs inside a FreeRTOS task created by ESP-IDF
{
    i2c_master_bus_handle_t bus;
    const i2c_master_bus_config_t bus_cfg = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = CONFIG_VM_I2C_SDA,
        .scl_io_num = CONFIG_VM_I2C_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,   // GY-521 has its own pull-ups too
    };
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_cfg, &bus));
    ESP_ERROR_CHECK(mpu6050_init(&s_mpu, bus, MPU6050_ADDR_DEFAULT, CONFIG_VM_I2C_FREQ_HZ,
                                 MPU6050_ACCEL_4G));
    ESP_ERROR_CHECK(features_init() == 0 ? ESP_OK : ESP_FAIL);

    s_free_q = xQueueCreate(NUM_BUFS, sizeof(int));
    s_full_q = xQueueCreate(NUM_BUFS, sizeof(int));
    for (int i = 0; i < NUM_BUFS; i++) xQueueSend(s_free_q, &i, 0);

#if CONFIG_VM_MODE_STREAM
    ESP_LOGI(TAG, "Stream mode: switching UART0 to %d baud, logs off. Run tools/logger.py.",
             CONFIG_VM_STREAM_BAUD);
    vTaskDelay(pdMS_TO_TICKS(50));                    // let the log line drain
    ESP_ERROR_CHECK(stream_init(CONFIG_VM_STREAM_BAUD) == 0 ? ESP_OK : ESP_FAIL);
#endif

    // Pin sampling to core 1 and processing to core 0 so they never compete.
    xTaskCreatePinnedToCore(acq_task, "acq", 4096, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(proc_task, "proc", 8192, NULL, 5, NULL, 0);
    // app_main returns; its task is deleted, the two tasks keep running.
}
