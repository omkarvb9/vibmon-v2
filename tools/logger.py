"""logger.py - record labelled vibration data from the ESP32 (stream mode).

Usage:
    python logger.py --port COM5 --label healthy --seconds 120
    python logger.py --port /dev/ttyUSB0 --label imbalance --seconds 120

Writes data/<label>_<timestamp>.npz containing:
    samples  (M, 3) int16   raw counts, continuous within each segment
    breaks   (K,)   int64   start index of every continuous segment
    lsb_per_g, fs, label
"""
import argparse
import binascii
import struct
import sys
import time
from pathlib import Path

import numpy as np
import serial

from features import FEAT_DIM, FS, N, compute_features

MAGIC = b"\xa5\x5a"
HDR = struct.Struct("<BBIHH")      # version, flags, seq, n, lsb_per_g
FLAG_FEATURES, FLAG_DISCONT = 0x01, 0x02


def frames(ser, stats):
    """Generator: yields decoded, CRC-checked frames from the serial port.
    Yields None whenever a read returns nothing, so the caller can check its timers
    even if the device sends no frames at all."""
    buf = bytearray()
    while True:
        chunk = ser.read(8192)
        if not chunk:
            yield None
            continue
        buf += chunk
        while True:
            i = buf.find(MAGIC)
            if i < 0:                       # keep last byte: magic may be split across reads
                del buf[:-1]
                break
            del buf[:i]
            if len(buf) < 2 + HDR.size:
                break
            ver, flags, seq, n, lsb = HDR.unpack_from(buf, 2)
            if ver != 1 or not 0 < n <= 4096:
                del buf[:2]                 # false magic inside data, skip it
                continue
            nfeat = FEAT_DIM if flags & FLAG_FEATURES else 0
            total = 2 + HDR.size + n * 6 + nfeat * 4 + 2
            if len(buf) < total:
                break                       # wait for the rest of the frame
            body = bytes(buf[2: total - 2])
            (crc,) = struct.unpack_from("<H", buf, total - 2)
            if binascii.crc_hqx(body, 0xFFFF) != crc:
                stats["crc_errors"] += 1
                del buf[:2]
                continue
            del buf[:total]
            samples = np.frombuffer(body, "<i2", n * 3, HDR.size).reshape(n, 3)
            feats = np.frombuffer(body, "<f4", nfeat, HDR.size + n * 6) if nfeat else None
            yield seq, flags, lsb, samples, feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--label", required=True, help="class name, e.g. healthy / imbalance / loose")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"crc_errors": 0}
    chunks, breaks, total, last_seq, lsb_g = [], [], 0, None, None
    worst_parity = 0.0

    with serial.Serial(args.port, args.baud, timeout=0.2) as ser:
        ser.reset_input_buffer()
        print(f"Recording '{args.label}' for {args.seconds:.0f} s ... (Ctrl+C to stop early)")
        t_start = time.time()
        t_end = t_start + args.seconds
        try:
            for frame in frames(ser, stats):
                if frame is None:                       # nothing received in the last read
                    if not chunks and time.time() - t_start > 5:
                        print("No frames after 5 s. Is the firmware in STREAM mode, flashed, and is no "
                              "monitor or other program using the port?")
                        break
                    if time.time() >= t_end:
                        break
                    continue
                seq, flags, lsb, samples, feats = frame
                lsb_g = lsb
                gap = last_seq is not None and seq != last_seq + 1
                if last_seq is None or gap or flags & FLAG_DISCONT:
                    breaks.append(total)    # new continuous segment starts here
                last_seq = seq
                chunks.append(samples.copy())
                total += len(samples)

                parity = ""
                if feats is not None and len(samples) == N:
                    err = float(np.max(np.abs(compute_features(samples, lsb) - feats)))
                    worst_parity = max(worst_parity, err)
                    parity = f"parity err {err:.1e}"
                rms = (samples - samples.mean(0)).std(0) / lsb
                print(f"\rframe {seq:6d}  rms(g) x {rms[0]:.3f} y {rms[1]:.3f} z {rms[2]:.3f}  "
                      f"{parity}  crc_err {stats['crc_errors']}  segments {len(breaks)}   ", end="")
                if time.time() >= t_end:
                    break
        except KeyboardInterrupt:
            pass
    print()

    if not chunks:
        sys.exit("No frames received. Is the firmware in STREAM mode and the baud rate right?")
    samples = np.concatenate(chunks)
    path = out_dir / f"{args.label}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    np.savez_compressed(path, samples=samples, breaks=np.array(breaks, dtype=np.int64),
                        lsb_per_g=lsb_g, fs=FS, label=args.label)
    print(f"Saved {len(samples)} samples ({len(samples) / FS:.0f} s, {len(breaks)} segment(s)) -> {path}")
    print(f"Worst C-vs-Python feature difference: {worst_parity:.2e} "
          f"({'OK' if worst_parity < 1e-2 else 'CHECK spectral_features.c / features.py!'})")


if __name__ == "__main__":
    main()
