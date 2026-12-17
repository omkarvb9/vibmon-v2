"""features.py - the SAME feature pipeline as firmware/main/spectral_features.c, in NumPy.

If these two ever disagree, the model is trained on one thing and runs on
another ("training/serving skew"). logger.py checks the device's features
against this file on every frame, so you will know immediately.
"""
import numpy as np

N = 1024          # samples per window (1.024 s at 1 kHz)
FS = 1000.0       # sample rate in Hz
AXES = 3
BANDS = 16        # 16 bands x 31.25 Hz
FEAT_DIM = AXES * BANDS
EPS = 1e-6

_WINDOW = np.hanning(N)   # 0.5 - 0.5*cos(2*pi*n/(N-1)), same formula as the C code


def compute_features(windows: np.ndarray, lsb_per_g: float) -> np.ndarray:
    """windows: (N, 3) or (B, N, 3) raw int16 counts -> (48,) or (B, 48) features."""
    single = windows.ndim == 2
    w = windows[None] if single else windows
    x = w.astype(np.float64)
    x = (x - x.mean(axis=1, keepdims=True)) / lsb_per_g          # remove gravity, counts -> g
    X = np.fft.rfft(x * _WINDOW[None, :, None], axis=1)[:, : N // 2, :]   # bins 0..511
    power = X.real ** 2 + X.imag ** 2                             # (B, 512, 3)
    bands = power.reshape(power.shape[0], BANDS, N // 2 // BANDS, AXES).sum(axis=2)   # (B, 16, 3)
    feats = np.log10(bands + EPS).transpose(0, 2, 1).reshape(power.shape[0], FEAT_DIM)
    return feats[0] if single else feats


def sliding_windows(samples: np.ndarray, hop: int) -> np.ndarray:
    """(M, 3) -> (B, N, 3) overlapping windows (a view, no copy)."""
    if len(samples) < N:
        return np.empty((0, N, AXES), dtype=samples.dtype)
    v = np.lib.stride_tricks.sliding_window_view(samples, (N, AXES))[:, 0]   # (M-N+1, N, 3)
    return v[::hop]


def band_labels() -> list[str]:
    step = FS / 2 / BANDS
    return [f"{ax}:{int(b * step)}-{int((b + 1) * step)}Hz" for ax in "xyz" for b in range(BANDS)]
