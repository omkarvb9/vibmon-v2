// spectral_features.h - spectral feature extraction (must match tools/features.py exactly)
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FEAT_N       1024                       // samples per window (1.024 s at 1 kHz)
#define FEAT_AXES    3
#define FEAT_BANDS   16                         // 16 bands x 31.25 Hz = 0..500 Hz
#define FEAT_DIM     (FEAT_AXES * FEAT_BANDS)   // 48 features per window

// Call once at start-up. Returns 0 on success.
int features_init(void);

// xyz:    FEAT_N interleaved samples (x0,y0,z0,x1,...) in raw counts
// out:    FEAT_DIM log10 band energies, ordered [x bands | y bands | z bands]
// rms_g:  optional (may be NULL), 3 values, RMS of each axis in g (mean removed)
void features_compute(const int16_t *xyz, float lsb_per_g, float *out, float *rms_g);

#ifdef __cplusplus
}
#endif
