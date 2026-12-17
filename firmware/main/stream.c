// stream.c - see stream.h
//
// Why binary instead of printf("%d,%d,%d\n")?  Text needs ~18 bytes per sample
// and costs CPU for formatting; binary needs 6. The magic bytes let the PC
// re-synchronise anywhere in the stream, and the CRC catches corrupted frames
// instead of silently feeding garbage into your training data.

#include "stream.h"

#include <string.h>
#include "driver/uart.h"
#include "esp_log.h"
#include "spectral_features.h"

#define UART_PORT   UART_NUM_0
#define HDR_BYTES   12
#define MAX_FRAME   (HDR_BYTES + FEAT_N * 6 + FEAT_DIM * 4 + 2)

static uint16_t s_crc_tab[256];
static uint8_t  s_frame[MAX_FRAME];

static uint16_t crc16(const uint8_t *d, size_t n)
{
    uint16_t c = 0xFFFF;                                   // CRC-16/CCITT-FALSE
    while (n--) c = (uint16_t)((c << 8) ^ s_crc_tab[((c >> 8) ^ *d++) & 0xFF]);
    return c;                                              // == Python binascii.crc_hqx(data, 0xFFFF)
}

int stream_init(int baud)
{
    for (int i = 0; i < 256; i++) {                        // table: 8x faster than bit-by-bit
        uint16_t c = (uint16_t)(i << 8);
        for (int j = 0; j < 8; j++) c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
        s_crc_tab[i] = c;
    }
    esp_log_level_set("*", ESP_LOG_NONE);                  // logs would corrupt the binary stream
    if (uart_driver_install(UART_PORT, 256, 0, 0, NULL, 0) != ESP_OK) return -1;
    return uart_set_baudrate(UART_PORT, (uint32_t)baud) == ESP_OK ? 0 : -1;
}

void stream_send(uint32_t seq, uint8_t flags, const int16_t *xyz, uint16_t n,
                 uint16_t lsb_per_g, const float *features)
{
    if (n > FEAT_N) return;
    uint8_t *p = s_frame;
    *p++ = 0xA5; *p++ = 0x5A;
    *p++ = 1;                                              // protocol version
    *p++ = flags | (features ? STREAM_FLAG_FEATURES : 0);
    memcpy(p, &seq, 4);       p += 4;                      // ESP32 is little-endian: memcpy is enough
    memcpy(p, &n, 2);         p += 2;
    memcpy(p, &lsb_per_g, 2); p += 2;
    memcpy(p, xyz, (size_t)n * 6); p += (size_t)n * 6;
    if (features) { memcpy(p, features, FEAT_DIM * 4); p += FEAT_DIM * 4; }
    const uint16_t crc = crc16(s_frame + 2, (size_t)(p - s_frame - 2));
    memcpy(p, &crc, 2); p += 2;
    uart_write_bytes(UART_PORT, s_frame, (size_t)(p - s_frame));   // blocks until queued (~70 ms @ 921600)
}
