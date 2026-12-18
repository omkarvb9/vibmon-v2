"""train.py - train a tiny classifier, quantise it to int8, export it to the firmware.

Usage:
    python train.py              # train the deployment model, write firmware/main/model_data.cc
    python train.py --cv         # evaluate only: leave-one-session-out cross-validation
    python train.py --trim 0     # keep the first/last seconds of every recording
    python train.py --cv --bands linear --repeats 3   # compare band layouts on the same data

Deployment mode (default):
  1. Trim the first/last --trim seconds of each recording (you were starting or
     stopping things then), cut the rest into 1024-sample windows (75 % overlap)
     -> 48 features each.
  2. Split by TIME (first 70 % train, next 15 % val, last 15 % test of every
     recording). A random split would put overlapping windows into both train
     and test and report a fake, too-good accuracy.
  3. Train a small dense network (48 -> 32 -> 16 -> classes).
  4. Convert to a fully int8 TFLite model and re-measure accuracy on the test set.
  5. Write ../firmware/main/model_data.cc (model bytes + normalisation + class names).

Cross-validation mode (--cv):
  The k-th recording of every class (in time order) forms "session k". For each
  session: train on all OTHER sessions, test on this one, which the model has never
  seen. Report accuracy per fold, mean +- std and one confusion matrix summed over all
  folds. This is a much more honest estimate than a split inside each recording.
  Nothing is written to the firmware in this mode.
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's C++ info/warning spam
import numpy as np
import tensorflow as tf

from features import BAND_EDGES, DEFAULT_BANDS, FEAT_DIM, FS, N, compute_features, sliding_windows

HOP = N // 4
SPLITS = (0.70, 0.85)          # deployment mode: train | val | test boundaries in time
CV_VAL = 0.85                  # cv mode: last 15 % of each TRAINING recording = validation


# ---------------------------------------------------------------- data ----
def load_recordings(data_dir: Path, trim_s: float):
    """Read every recording, trim it, and number the recordings of each class as sessions."""
    files = sorted(data_dir.glob("*.npz"))      # names are <label>_<YYYYmmdd_HHMMSS>: time order per class
    if not files:
        raise SystemExit(f"No .npz files in {data_dir}. Record data with logger.py first.")
    recs, session_counter = [], defaultdict(int)
    t = int(trim_s * FS)
    for f in files:
        d = np.load(f)
        samples, breaks = d["samples"], list(d["breaks"]) + [len(d["samples"])]
        segs = []
        for start, end in zip(breaks[:-1], breaks[1:]):           # each continuous segment
            if end - start > 2 * t + N:                           # cut start/stop moments (impure labels)
                start, end = start + t, end - t
            segs.append(samples[start:end])
        label = str(d["label"])
        recs.append({"name": f.name, "label": label, "lsb": float(d["lsb_per_g"]),
                     "segs": segs, "session": session_counter[label], "seconds": len(samples) / FS})
        session_counter[label] += 1
    classes = sorted(session_counter)
    for r in recs:
        r["y"] = classes.index(r["label"])
    return recs, classes


def split_features(rec, bounds, bands):
    """Cut every segment of a recording at the given time fractions -> features per part."""
    parts = [[] for _ in range(len(bounds) + 1)]
    for seg in rec["segs"]:
        cuts = [0] + [int(len(seg) * b) for b in bounds] + [len(seg)]
        for i in range(len(cuts) - 1):
            w = sliding_windows(seg[cuts[i]:cuts[i + 1]], HOP)      # windows never cross a cut
            if len(w):
                parts[i].append(compute_features(w, rec["lsb"], bands).astype(np.float32))
    return [np.concatenate(p) if p else np.empty((0, FEAT_DIM), np.float32) for p in parts]


def stack(pairs):
    """[(x, y_scalar), ...] -> X, Y"""
    xs = [x for x, _ in pairs if len(x)]
    ys = [np.full(len(x), y, np.int64) for x, y in pairs if len(x)]
    if not xs:
        return np.empty((0, FEAT_DIM), np.float32), np.empty(0, np.int64)
    return np.concatenate(xs), np.concatenate(ys)


# --------------------------------------------------------------- model ----
def build_model(n_classes: int) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.Input(shape=(FEAT_DIM,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])


def train_model(xtr, ytr, xva, yva, n_classes, epochs, verbose):
    mean, std = xtr.mean(0), xtr.std(0) + 1e-6          # z-score using TRAIN statistics only
    norm = lambda x: ((x - mean) / std).astype(np.float32)
    model = build_model(n_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    if verbose:
        model.summary()
    model.fit(norm(xtr), ytr, validation_data=(norm(xva), yva), epochs=epochs, batch_size=32,
              verbose=2 if verbose else 0, callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=10, restore_best_weights=True)])
    return model, mean, std, norm


def to_int8_tflite(model, rep_x: np.ndarray, workdir: Path) -> bytes:
    export_dir = workdir / "saved_model"
    model.export(str(export_dir), verbose=False)  # SavedModel: robust path across TF/Keras versions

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


def predict_tflite(tfl: bytes, x: np.ndarray) -> np.ndarray:
    try:                                        # newer stacks: LiteRT package
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_content=tfl)
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    s, zp = i["quantization"]
    pred = np.empty(len(x), np.int64)
    for k, xi in enumerate(x):
        interp.set_tensor(i["index"], np.clip(np.round(xi / s + zp), -128, 127).astype(np.int8)[None])
        interp.invoke()
        pred[k] = np.argmax(interp.get_tensor(o["index"])[0])
    return pred


# ------------------------------------------------------------- reports ----
def confusion_matrix(y_true, y_pred, n):
    m = np.zeros((n, n), int)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def print_confusion(m, classes):
    w = max(len(c) for c in classes) + 2
    print(" " * w + "".join(f"{c[:8]:>9s}" for c in classes) + "   <- predicted")
    for c, row in zip(classes, m):
        print(f"{c:>{w}s}" + "".join(f"{v:9d}" for v in row))
    recall = np.diag(m) / np.maximum(m.sum(1), 1)
    print("recall: " + "  ".join(f"{c} {r:.1%}" for c, r in zip(classes, recall)))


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


# ---------------------------------------------------------------- modes ----
def run_deploy(recs, classes, args, art: Path):
    tr, va, te = [], [], []
    for r in recs:
        a, b, c = split_features(r, SPLITS, args.bands)
        tr.append((a, r["y"])); va.append((b, r["y"])); te.append((c, r["y"]))
    (xtr, ytr), (xva, yva), (xte, yte) = stack(tr), stack(va), stack(te)
    print(f"Windows: train {len(xtr)}, val {len(xva)}, test {len(xte)}")

    model, mean, std, norm = train_model(xtr, ytr, xva, yva, len(classes), args.epochs, verbose=True)
    pred = np.argmax(model.predict(norm(xte), verbose=0), axis=1)
    acc_f = float(np.mean(pred == yte))
    print(f"\nFloat32 test accuracy: {acc_f:.3f}")
    print_confusion(confusion_matrix(yte, pred, len(classes)), classes)

    tfl = to_int8_tflite(model, norm(xtr), art)
    pred_q = predict_tflite(tfl, norm(xte))
    acc_q = float(np.mean(pred_q == yte))
    print(f"\nInt8    test accuracy: {acc_q:.3f}   (model size {len(tfl)} bytes)")
    print_confusion(confusion_matrix(yte, pred_q, len(classes)), classes)

    (art / "model_int8.tflite").write_bytes(tfl)
    (art / "metrics.json").write_text(json.dumps(
        {"mode": "deploy", "bands": args.bands, "trim_s": args.trim, "classes": classes, "float_acc": acc_f, "int8_acc": acc_q,
         "model_bytes": len(tfl), "windows": {"train": len(xtr), "val": len(xva), "test": len(xte)}}, indent=2))
    write_c_model(Path(args.out), tfl, mean, std, classes)
    print(f"Wrote {args.out}\nNext: idf.py menuconfig -> Operating mode -> On-device inference, then build & flash.")


def run_cv(recs, classes, args, art: Path):
    per_class = defaultdict(int)
    for r in recs:
        per_class[r["label"]] += 1
    n_folds = min(per_class.values())
    if n_folds < 2:
        raise SystemExit("Cross-validation needs at least 2 recordings per class.")
    if len(set(per_class.values())) > 1:
        print(f"Note: classes have different numbers of recordings {dict(per_class)}; "
              f"using {n_folds} folds, extra recordings are always in training.")

    feats = {id(r): split_features(r, (CV_VAL,), args.bands) for r in recs}  # [first 85 %, last 15 %]
    full = {id(r): np.concatenate(feats[id(r)]) for r in recs}            # whole recording, for testing
    n = len(classes)
    sum_f, sum_q, folds = np.zeros((n, n), int), np.zeros((n, n), int), []

    for rep in range(args.repeats):
        for k in range(n_folds):
            tf.keras.utils.set_random_seed(42 + 100 * rep + k)
            test = [r for r in recs if r["session"] == k]
            train = [r for r in recs if r["session"] != k]
            xtr, ytr = stack([(feats[id(r)][0], r["y"]) for r in train])
            xva, yva = stack([(feats[id(r)][1], r["y"]) for r in train])
            xte, yte = stack([(full[id(r)], r["y"]) for r in test])

            model, mean, std, norm = train_model(xtr, ytr, xva, yva, n, args.epochs, verbose=False)
            pred_f = np.argmax(model.predict(norm(xte), verbose=0), axis=1)
            pred_q = predict_tflite(to_int8_tflite(model, norm(xtr), art), norm(xte))
            acc_f, acc_q = float(np.mean(pred_f == yte)), float(np.mean(pred_q == yte))
            sum_f += confusion_matrix(yte, pred_f, n)
            sum_q += confusion_matrix(yte, pred_q, n)
            folds.append({"repeat": rep + 1, "held_out_session": k + 1, "test_files": [r["name"] for r in test],
                          "test_windows": int(len(yte)), "float_acc": acc_f, "int8_acc": acc_q})
            tag = f"Repeat {rep + 1}/{args.repeats}, fold" if args.repeats > 1 else "Fold"
            print(f"{tag} {k + 1}/{n_folds}: test on session {k + 1} ({len(yte)} windows, never seen in training)"
                  f"  float {acc_f:.1%}  int8 {acc_q:.1%}")

    af = np.array([f["float_acc"] for f in folds])
    aq = np.array([f["int8_acc"] for f in folds])
    runs = f"{n_folds} folds" + (f" x {args.repeats} repeats" if args.repeats > 1 else "")
    print(f"\nLeave-one-session-out accuracy, {args.bands} bands, over {runs}:")
    print(f"  float32: {af.mean():.1%} +- {af.std():.1%}   (min {af.min():.1%}, max {af.max():.1%})")
    print(f"  int8:    {aq.mean():.1%} +- {aq.std():.1%}   (min {aq.min():.1%}, max {aq.max():.1%})")
    print("\nInt8 confusion matrix, summed over all runs:")
    print_confusion(sum_q, classes)

    out = art / f"cv_metrics_{args.bands}.json"
    out.write_text(json.dumps(
        {"mode": "leave-one-session-out", "bands": args.bands, "repeats": args.repeats, "trim_s": args.trim,
         "classes": classes, "folds": folds,
         "float_acc_mean": af.mean(), "float_acc_std": af.std(),
         "int8_acc_mean": aq.mean(), "int8_acc_std": aq.std(),
         "confusion_int8_summed": sum_q.tolist(), "confusion_float_summed": sum_f.tolist()}, indent=2))
    print(f"\nSaved {out}  (evaluation only: firmware model unchanged)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--trim", type=float, default=2.0,
                    help="seconds cut from the start and end of every recording (default 2)")
    ap.add_argument("--cv", action="store_true",
                    help="leave-one-session-out cross-validation (evaluation only, writes no firmware)")
    ap.add_argument("--bands", choices=sorted(BAND_EDGES), default=DEFAULT_BANDS,
                    help=f"frequency band layout (default {DEFAULT_BANDS}, the one the firmware uses)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="cv mode: repeat all folds with different random seeds and average")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "firmware" / "main" / "model_data.cc"))
    args = ap.parse_args()
    if not args.cv and args.bands != DEFAULT_BANDS:
        raise SystemExit(f"The firmware computes '{DEFAULT_BANDS}' bands; a deployment model must use them too. "
                         f"Use --bands {args.bands} only together with --cv.")

    tf.keras.utils.set_random_seed(42)
    print("Loading recordings:")
    recs, classes = load_recordings(Path(args.data), args.trim)
    for r in recs:
        print(f"  {r['name']:40s} {r['seconds']:6.0f} s  -> class '{r['label']}', session {r['session'] + 1}")
    print(f"Classes: {classes}   bands: {args.bands}   (trimmed {args.trim:g} s at the start and end of every recording)")
    if len(classes) < 2:
        raise SystemExit("Need at least two classes (e.g. healthy + imbalance).")

    art = Path("artifacts")
    art.mkdir(exist_ok=True)
    if args.cv:
        run_cv(recs, classes, args, art)
    else:
        run_deploy(recs, classes, args, art)


if __name__ == "__main__":
    main()
