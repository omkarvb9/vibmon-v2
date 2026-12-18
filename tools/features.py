"""features.py - the SAME feature pipeline as firmware/main/spectral_features.c, in NumPy.

If these two ever disagree, the model is trained on one thing and runs on
another ("training/serving skew"). logger.py checks the device's features
against this file on every frame, so you will know immediately.

Two band layouts are available, so experiments can compare them on the same data:
  "log"    (default, matches the firmware): 16 log-spaced bands from 1 to 500 Hz,
           narrow at low frequencies, wide at high ones (like octave bands).
  "linear" (the original layout): 16 equal bands of 31.25 Hz from 0 to 500 Hz.
"""
import numpy as np

N = 1024          # samples per window (1.024 s at 1 kHz)
FS = 1000.0       # sample rate in Hz
AXES = 3
BANDS = 16
FEAT_DIM = AXES * BANDS
EPS = 1e-6

# Band edges as FFT bin indices (bin k = k * FS / N Hz). Band b covers bins [edges[b], edges[b+1]).
# "log": round(geomspace(1, 512, 17)), forced to grow by at least one bin. Bin 0 (DC) is excluded.
BAND_EDGES = {
    "log":    np.array([1, 2, 3, 4, 5, 7, 10, 15, 23, 33, 49, 73, 108, 159, 235, 347, 512]),
    "linear": np.arange(0, N // 2 + 1, N // 2 // BANDS),
}
DEFAULT_BANDS = "log"          # must match firmware/main/spectral_features.c

_WINDOW = np.hanning(N)   # 0.5 - 0.5*cos(2*pi*n/(N-1)), same formula as the C code


def compute_features(windows: np.ndarray, lsb_per_g: float, bands: str = DEFAULT_BANDS) -> np.ndarray:
    """windows: (N, 3) or (B, N, 3) raw int16 counts -> (48,) or (B, 48) features."""
    edges = BAND_EDGES[bands]
    single = windows.ndim == 2
    w = windows[None] if single else windows
    x = w.astype(np.float64)
    x = (x - x.mean(axis=1, keepdims=True)) / lsb_per_g          # remove gravity, counts -> g
    X = np.fft.rfft(x * _WINDOW[None, :, None], axis=1)[:, : N // 2, :]   # bins 0..511
    power = X.real ** 2 + X.imag ** 2                             # (B, 512, 3)
    cum = np.concatenate([np.zeros_like(power[:, :1]), np.cumsum(power, axis=1)], axis=1)
    band_e = cum[:, edges[1:], :] - cum[:, edges[:-1], :]         # (B, 16, 3) sum of bins per band
    feats = np.log10(band_e + EPS).transpose(0, 2, 1).reshape(power.shape[0], FEAT_DIM)
    return feats[0] if single else feats


def sliding_windows(samples: np.ndarray, hop: int) -> np.ndarray:
    """(M, 3) -> (B, N, 3) overlapping windows (a view, no copy)."""
    if len(samples) < N:
        return np.empty((0, N, AXES), dtype=samples.dtype)
    v = np.lib.stride_tricks.sliding_window_view(samples, (N, AXES))[:, 0]   # (M-N+1, N, 3)
    return v[::hop]


def band_labels(bands: str = DEFAULT_BANDS) -> list[str]:
    hz = BAND_EDGES[bands] * FS / N
    return [f"{ax}:{hz[b]:.0f}-{hz[b + 1]:.0f}Hz" for ax in "xyz" for b in range(BANDS)]
