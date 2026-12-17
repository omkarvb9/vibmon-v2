"""plot_spectra.py - average vibration spectrum per class, one panel per axis.

Usage (from the tools folder, venv active):
    pip install matplotlib
    python plot_spectra.py                # all data/*.npz
    python plot_spectra.py --show         # also open a window

Saves artifacts/spectra.png and prints the strongest frequency of every class.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from features import FS, N, sliding_windows

AXES = "xyz"
SENSOR_BW_HZ = 260          # MPU6050 accelerometer bandwidth at DLPF_CFG = 0


def class_psd(files):
    """Mean power spectrum (Hann window, 1024 samples, 50 % overlap) per axis, in g^2/Hz."""
    win = np.hanning(N)
    scale = 1.0 / (FS * np.sum(win ** 2))          # one-sided PSD normalisation
    acc, count = None, 0
    for f in files:
        d = np.load(f)
        x, breaks = d["samples"], list(d["breaks"]) + [len(d["samples"])]
        lsb = float(d["lsb_per_g"])
        for a, b in zip(breaks[:-1], breaks[1:]):
            w = sliding_windows(x[a:b], N // 2).astype(np.float64) / lsb    # (B, N, 3) in g
            if not len(w):
                continue
            w = w - w.mean(axis=1, keepdims=True)                          # remove gravity
            P = np.abs(np.fft.rfft(w * win[None, :, None], axis=1)) ** 2 * scale
            P[:, 1:-1] *= 2                                                 # one-sided
            acc = P.sum(0) if acc is None else acc + P.sum(0)
            count += len(w)
    return acc / count if count else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for f in sorted(Path(args.data).glob("*.npz")):
        groups[str(np.load(f)["label"])].append(f)
    if not groups:
        raise SystemExit(f"No recordings in {args.data}/")

    freqs = np.fft.rfftfreq(N, 1 / FS)
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    print(f"{'class':12s} {'files':>5s}   strongest frequency per axis (excluding < 2 Hz)")
    for label, files in groups.items():
        psd = class_psd(files)
        if psd is None:
            continue
        valid = freqs >= 2
        peaks = [freqs[valid][np.argmax(psd[valid, i])] for i in range(3)]
        print(f"{label:12s} {len(files):5d}   " + "  ".join(f"{ax}: {p:6.1f} Hz" for ax, p in zip(AXES, peaks)))
        for i, ax in enumerate(axs):
            ax.semilogy(freqs[1:], psd[1:, i], label=f"{label} ({len(files)} file{'s' * (len(files) > 1)})", lw=1.2)

    for i, ax in enumerate(axs):
        ax.axvline(SENSOR_BW_HZ, color="0.5", ls="--", lw=1)
        ax.set_ylabel(f"{AXES[i]}-axis PSD\n[g²/Hz]")
        ax.grid(True, which="both", alpha=0.25)
    axs[0].text(SENSOR_BW_HZ + 3, axs[0].get_ylim()[1], "sensor bandwidth", va="top", fontsize=8, color="0.4")
    axs[0].legend(loc="upper right")
    axs[0].set_title("Average vibration spectrum per class (MPU6050 @ 1 kHz, Hann, 1024-pt)")
    axs[-1].set_xlabel("Frequency [Hz]")
    axs[-1].set_xlim(0, FS / 2)

    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "spectra.png", dpi=150)
    print(f"Saved {out / 'spectra.png'}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
