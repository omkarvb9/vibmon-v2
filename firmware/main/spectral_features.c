// spectral_features.c - see spectral_features.h
//
// Pipeline per window, per axis:
//   counts -> g -> remove mean (gravity) -> Hann window -> FFT -> |X[k]|^2
//   -> sum into 16 log-spaced bands (1..500 Hz) -> log10
//
// Why log-spaced bands? Equal 31.25 Hz bands put everything below 31 Hz (hand
// tremor, slow machines) into ONE number per axis. Log spacing gives the low
// frequencies 9 bands while the wide high bands still catch the ~200 Hz motor.
//
// Optimisation: "two real FFTs for the price of one complex FFT".
// The FFT is a complex transform but our signals are real, so half its work is
// wasted. We put axis X in the real part and axis Y in the imaginary part,
// do ONE complex FFT, and separate the two spectra afterwards using symmetry:
//     X[k] = ( Z[k] + conj(Z[N-k]) ) / 2
//     Y[k] = ( Z[k] - conj(Z[N-k]) ) / 2j
// Axis Z gets its own FFT with a zero imaginary part. 2 FFTs instead of 3.

#include "spectral_features.h"

#include <math.h>
#include <stddef.h>
#include "dsps_fft2r.h"

#define LOG_EPS       1e-6f

// Band b covers FFT bins [k_edges[b], k_edges[b+1]); bin k = k * 1000/1024 Hz.
// round(geomspace(1, 512, 17)), forced to grow by >= 1 bin. Bin 0 (DC) is excluded.
// MUST match BAND_EDGES["log"] in tools/features.py (logger.py checks this live).
static const uint16_t k_edges[FEAT_BANDS + 1] = {
    1, 2, 3, 4, 5, 7, 10, 15, 23, 33, 49, 73, 108, 159, 235, 347, 512
};

static float s_win[FEAT_N];
static float s_buf[2 * FEAT_N] __attribute__((aligned(16)));   // interleaved re,im

int features_init(void)
{
    if (dsps_fft2r_init_fc32(NULL, FEAT_N) != ESP_OK) return -1;   // builds twiddle table once
    // Symmetric Hann window, identical to numpy.hanning(N)
    for (int i = 0; i < FEAT_N; i++) {
        s_win[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)(FEAT_N - 1));
    }
    return 0;
}

// Fill s_buf with (axis_re + j*axis_im), mean removed, scaled to g, windowed.
// axis_im < 0 -> imaginary part is zero. Accumulates sum of squares for RMS.
static void load(const int16_t *xyz, const float *mean, float k, int axis_re, int axis_im, float *sq)
{
    for (int i = 0; i < FEAT_N; i++) {
        const float re = ((float)xyz[3 * i + axis_re] - mean[axis_re]) * k;
        sq[axis_re] += re * re;
        s_buf[2 * i] = re * s_win[i];
        if (axis_im >= 0) {
            const float im = ((float)xyz[3 * i + axis_im] - mean[axis_im]) * k;
            sq[axis_im] += im * im;
            s_buf[2 * i + 1] = im * s_win[i];
        } else {
            s_buf[2 * i + 1] = 0.0f;
        }
    }
}

static void fft(void)
{
    dsps_fft2r_fc32(s_buf, FEAT_N);    // radix-2 FFT (assembly-optimised on ESP32)
    dsps_bit_rev_fc32(s_buf, FEAT_N);  // reorder output to natural bin order
}

void features_compute(const int16_t *xyz, float lsb_per_g, float *out, float *rms_g)
{
    const float k = 1.0f / lsb_per_g;

    // Mean per axis. int32 sum is exact (1024 * 32767 fits easily).
    int32_t sum[3] = {0, 0, 0};
    for (int i = 0; i < FEAT_N; i++) {
        sum[0] += xyz[3 * i];
        sum[1] += xyz[3 * i + 1];
        sum[2] += xyz[3 * i + 2];
    }
    const float mean[3] = {(float)sum[0] / FEAT_N, (float)sum[1] / FEAT_N, (float)sum[2] / FEAT_N};
    float sq[3] = {0.0f, 0.0f, 0.0f};

    // ---- Pass 1: X (real) + Y (imag) in one FFT --------------------------------
    load(xyz, mean, k, 0, 1, sq);
    fft();
    for (int b = 0; b < FEAT_BANDS; b++) {
        float ex = 0.0f, ey = 0.0f;
        for (int i = k_edges[b]; i < k_edges[b + 1]; i++) {
            const int j = FEAT_N - i;                         // mirror bin N-k (i >= 1)
            const float zr = s_buf[2 * i], zi = s_buf[2 * i + 1];
            const float wr = s_buf[2 * j], wi = s_buf[2 * j + 1];
            const float xr = zr + wr, xi = zi - wi;            // 2*X[k]
            const float yr = zi + wi, yi = wr - zr;            // 2*Y[k]
            ex += xr * xr + xi * xi;
            ey += yr * yr + yi * yi;
        }
        out[0 * FEAT_BANDS + b] = log10f(0.25f * ex + LOG_EPS);   // 0.25 undoes the factor 2
        out[1 * FEAT_BANDS + b] = log10f(0.25f * ey + LOG_EPS);
    }

    // ---- Pass 2: Z alone ----------------------------------------------------------
    load(xyz, mean, k, 2, -1, sq);
    fft();
    for (int b = 0; b < FEAT_BANDS; b++) {
        float ez = 0.0f;
        for (int i = k_edges[b]; i < k_edges[b + 1]; i++) {
            const float zr = s_buf[2 * i], zi = s_buf[2 * i + 1];
            ez += zr * zr + zi * zi;
        }
        out[2 * FEAT_BANDS + b] = log10f(ez + LOG_EPS);
    }

    if (rms_g) {
        for (int a = 0; a < 3; a++) rms_g[a] = sqrtf(sq[a] / FEAT_N);
    }
}
