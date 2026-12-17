"""inspect_rms.py - data quality check: vibration strength over time for every recording.

Usage (from the tools folder, venv active):
    python inspect_rms.py            # all data/*.npz, saves artifacts/rms_timeline.png
    python inspect_rms.py --show     # also open a window

One panel per class, one line per recording (session). Each point is the RMS of one
1.024 s window (all three axes combined). Look for recordings that do not match
their label: a "vibrate" recording with quiet stretches, an "idle" one with bumps.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from features import FS, N


def rms_timeline(samples: np.ndarray, lsb: float):
    n = len(samples) // N
    w = samples[: n * N].reshape(n, N, 3).astype(np.float64) / lsb
    w -= w.mean(axis=1, keepdims=True)                       # remove gravity per window
    rms = np.sqrt((w ** 2).mean(axis=(1, 2)) * 3)            # combined RMS of x, y, z
    t = (np.arange(n) + 0.5) * N / FS
    return t, rms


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

    fig, axs = plt.subplots(len(groups), 1, figsize=(11, 2.6 * len(groups)), sharex=True,
                            constrained_layout=True, squeeze=False)
    print(f"{'recording':40s} {'median rms':>10s} {'min':>8s} {'max':>8s}   quiet windows (< 30 % of median)")
    for ax, (label, files) in zip(axs[:, 0], sorted(groups.items())):
        for s, f in enumerate(files):
            d = np.load(f)
            t, rms = rms_timeline(d["samples"], float(d["lsb_per_g"]))
            end = len(d["samples"]) / FS
            ax.axvspan(max(end - 2, 0), end, color="0.85", zorder=0)   # trimmed end of this recording
            med = np.median(rms)
            quiet = np.flatnonzero(rms < 0.3 * med)
            where = (", at " + ", ".join(f"{t[i]:.0f}s" for i in quiet[:8]) + (" ..." if len(quiet) > 8 else "")) if len(quiet) else ""
            print(f"{f.name:40s} {med:10.4f} {rms.min():8.4f} {rms.max():8.4f}   {len(quiet)}{where}")
            ax.semilogy(t, rms, marker=".", lw=1, label=f"session {s + 1}: {f.stem}")
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("RMS [g]")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")
    axs[-1, 0].set_xlabel("Time in recording [s]  (grey: the 2 s trimmed by train.py)")
    for ax in axs[:, 0]:
        ax.axvspan(0, 2, color="0.85", zorder=0)                       # trimmed start

    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "rms_timeline.png", dpi=130)
    print(f"Saved {out / 'rms_timeline.png'}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
