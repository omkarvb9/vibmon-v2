"""train.py - train a tiny classifier, quantise it to int8, export it to the firmware.

Usage:
    python train.py                       # uses every data/*.npz file
    python train.py --data data --epochs 80

Steps:
  1. Trim the first/last --trim seconds of each recording (you were starting or
     stopping things then), cut the rest into 1024-sample windows (75 % overlap)
     -> 48 features each.
  2. Split by TIME (first 70 % train, next 15 % val, last 15 % test of every
     recording). A random split would put overlapping windows into both train
     and test and report a fake, too-good accuracy.
  3. Train a small dense network (48 -> 32 -> 16 -> classes).
  4. Convert to a fully int8 TFLite model and re-measure accuracy on the test set.
  5. Write ../firmware/main/model_data.cc (model bytes + normalisation + class names).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from features import FEAT_DIM, FS, N, compute_features, sliding_windows

HOP = N // 4
SPLITS = (0.70, 0.85)          # train | val | test boundaries in time


def load_dataset(data_dir: Path, trim_s: float = 0.0):
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files in {data_dir}. Record data with logger.py first.")
    classes = sorted({str(np.load(f)["label"]) for f in files})
    parts = {"train": ([], []), "val": ([], []), "test": ([], [])}

    for f in files:
        d = np.load(f)
        samples, breaks, lsb = d["samples"], list(d["breaks"]) + [len(d["samples"])], float(d["lsb_per_g"])
        y = classes.index(str(d["label"]))
        t = int(trim_s * FS)
        for start, end in zip(breaks[:-1], breaks[1:]):           # each continuous segment
            if end - start > 2 * t + N:                           # cut start/stop moments (impure labels)
                start, end = start + t, end - t
            seg = samples[start:end]
            a, b = int(len(seg) * SPLITS[0]), int(len(seg) * SPLITS[1])
            for name, piece in (("train", seg[:a]), ("val", seg[a:b]), ("test", seg[b:])):
                w = sliding_windows(piece, HOP)
                if len(w):
                    parts[name][0].append(compute_features(w, lsb).astype(np.float32))
                    parts[name][1].append(np.full(len(w), y, dtype=np.int64))
        print(f"  {f.name:40s} {len(samples) / 1000:6.0f} s  -> class '{d['label']}'")

    out = {}
    for name, (xs, ys) in parts.items():
        out[name] = (np.concatenate(xs) if xs else np.empty((0, FEAT_DIM), np.float32),
                     np.concatenate(ys) if ys else np.empty(0, np.int64))
    return out, classes


def build_model(n_classes: int) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.Input(shape=(FEAT_DIM,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])


def to_int8_tflite(model, rep_x: np.ndarray, workdir: Path) -> bytes:
    export_dir = workdir / "saved_model"
    model.export(str(export_dir))               # SavedModel: robust path across TF/Keras versions

    def representative():                       # calibrates the int8 value ranges
        for i in np.random.default_rng(0).permutation(len(rep_x))[:500]:
            yield [rep_x[i: i + 1]]

    conv = tf.lite.TFLiteConverter.from_saved_model(str(export_dir))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def eval_tflite(tfl: bytes, x: np.ndarray, y: np.ndarray) -> float:
    try:                                        # newer stacks: LiteRT package
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_content=tfl)
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    s, zp = i["quantization"]
    correct = 0
    for xi, yi in zip(x, y):
        q = np.clip(np.round(xi / s + zp), -128, 127).astype(np.int8)[None]
        interp.set_tensor(i["index"], q)
        interp.invoke()
        correct += int(np.argmax(interp.get_tensor(o["index"])[0]) == yi)
    return correct / max(len(y), 1)


def confusion(y_true, y_pred, classes):
    m = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    w = max(len(c) for c in classes) + 2
    print(" " * w + "".join(f"{c[:8]:>9s}" for c in classes) + "   <- predicted")
    for c, row in zip(classes, m):
        print(f"{c:>{w}s}" + "".join(f"{v:9d}" for v in row))


def write_c_model(path: Path, tfl: bytes, mean, std, classes):
    def arr(vals, fmt):
        return ",\n".join("    " + ", ".join(fmt(v) for v in vals[i: i + 12]) for i in range(0, len(vals), 12))
    names = ", ".join(json.dumps(c) for c in classes)
    path.write_text(f"""// GENERATED by tools/train.py - do not edit by hand.
#include "model_data.h"

alignas(16) const uint8_t g_model_data[] = {{
{arr(list(tfl), lambda b: f"0x{b:02x}")}
}};
const size_t g_model_data_len = {len(tfl)};

const float g_feat_mean[{FEAT_DIM}] = {{
{arr(list(mean), lambda v: f"{v:.7g}f")}
}};
const float g_feat_std[{FEAT_DIM}] = {{
{arr(list(std), lambda v: f"{v:.7g}f")}
}};

const int g_num_classes = {len(classes)};
const char *const g_class_names[] = {{{names}}};
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--trim", type=float, default=2.0,
                    help="seconds cut from the start and end of every recording (default 2)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "firmware" / "main" / "model_data.cc"))
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(42)
    print("Loading recordings:")
    ds, classes = load_dataset(Path(args.data), args.trim)
    print(f"Trimmed {args.trim:g} s from the start and end of every recording")
    (xtr, ytr), (xva, yva), (xte, yte) = ds["train"], ds["val"], ds["test"]
    print(f"Classes: {classes}   windows: train {len(xtr)}, val {len(xva)}, test {len(xte)}")
    if len(classes) < 2:
        raise SystemExit("Need at least two classes (e.g. healthy + imbalance).")

    mean, std = xtr.mean(0), xtr.std(0) + 1e-6          # z-score using TRAIN statistics only
    norm = lambda x: ((x - mean) / std).astype(np.float32)

    model = build_model(len(classes))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(norm(xtr), ytr, validation_data=(norm(xva), yva), epochs=args.epochs, batch_size=32,
              verbose=2, callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=10, restore_best_weights=True)])

    pred = np.argmax(model.predict(norm(xte), verbose=0), axis=1)
    acc_f = float(np.mean(pred == yte))
    print(f"\nFloat32 test accuracy: {acc_f:.3f}")
    confusion(yte, pred, classes)

    art = Path("artifacts")
    art.mkdir(exist_ok=True)
    tfl = to_int8_tflite(model, norm(xtr), art)
    acc_q = eval_tflite(tfl, norm(xte), yte)
    print(f"Int8    test accuracy: {acc_q:.3f}   (model size {len(tfl)} bytes)")

    (art / "model_int8.tflite").write_bytes(tfl)
    (art / "metrics.json").write_text(json.dumps(
        {"classes": classes, "float_acc": acc_f, "int8_acc": acc_q, "model_bytes": len(tfl),
         "windows": {"train": len(xtr), "val": len(xva), "test": len(xte)}}, indent=2))
    write_c_model(Path(args.out), tfl, mean, std, classes)
    print(f"Wrote {args.out}\nNext: idf.py menuconfig -> Operating mode -> On-device inference, then build & flash.")


if __name__ == "__main__":
    main()
