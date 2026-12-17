// stream.h - binary, CRC-protected frames over UART0 (USB) for data logging
#pragma once

#include <stdint.h>

#define STREAM_FLAG_FEATURES 0x01   // frame carries FEAT_DIM float features
#define STREAM_FLAG_DISCONT  0x02   // samples were lost before this frame

// Takes over UART0: silences ESP_LOG output and switches to `baud`.
int stream_init(int baud);

// Frame layout (little-endian):
//   A5 5A | ver u8 | flags u8 | seq u32 | n u16 | lsb_per_g u16
//   | n*3 int16 samples | [FEAT_DIM float32] | crc16 (CCITT-FALSE over ver..payload)
void stream_send(uint32_t seq, uint8_t flags, const int16_t *xyz, uint16_t n,
                 uint16_t lsb_per_g, const float *features);
