"""
train_crack_model.py  (NEW FILE - run once, offline)

Trains a CNN to classify 227x227 concrete patches as  Negative (no crack) / Positive (crack).
Dataset folder layout expected (this is exactly what the downloaded archive.zip contains):

    <DATASET_DIR>/Negative/*.jpg
    <DATASET_DIR>/Positive/*.jpg

Usage:
    python train_crack_model.py --data "C:/path/to/archive" --epochs 8

Quick smoke test (small subset, minutes instead of hours):
    python train_crack_model.py --data "C:/path/to/archive" --epochs 2 --max_per_class 1000

Output (written next to this script):
    crack_model.keras      <- loaded by crack_detector.py
    crack_model_meta.json  <- image size + test metrics
"""
import argparse
import json
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "crack_model.keras")
META_PATH = os.path.join(HERE, "crack_model_meta.json")

# Class mapping:  Negative -> 0,  Positive (crack) -> 1.  Model output = P(crack).
CLASSES = ["Negative", "Positive"]


def list_files(data_dir, max_per_class, seed):
    rng = random.Random(seed)
    paths, labels = [], []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            raise SystemExit(f"Folder not found: {folder}  (expected Positive/ and Negative/ inside --data)")
        files = sorted(
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        rng.shuffle(files)
        if max_per_class:
            files = files[:max_per_class]
        paths += files
        labels += [label] * len(files)
    idx = list(range(len(paths)))
    rng.shuffle(idx)
    return [paths[i] for i in idx], [labels[i] for i in idx]


def split(paths, labels, val=0.15, test=0.15):
    n = len(paths)
    n_test, n_val = int(n * test), int(n * val)
    test_s = (paths[:n_test], labels[:n_test])
    val_s = (paths[n_test:n_test + n_val], labels[n_test:n_test + n_val])
    train_s = (paths[n_test + n_val:], labels[n_test + n_val:])
    return train_s, val_s, test_s


def make_ds(paths, labels, img_size, batch, training):
    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        img.set_shape((img_size, img_size, 3))
        return img, tf.cast(label, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model(img_size):
    aug = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
    ], name="augmentation")

    inp = layers.Input((img_size, img_size, 3))
    x = aug(inp)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inp, out, name="crack_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "kaggledataset"),
                    help="folder containing Positive/ and Negative/ (default: ../kaggledataset)")
    ap.add_argument("--extra", default="", help="optional folder with your own beam photos (Positive/ and Negative/)")
    ap.add_argument("--extra_repeat", type=int, default=10, help="times to repeat your own training photos")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=128, help="patches are resized to this (native is 227)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max_per_class", type=int, default=0, help="0 = use all 20000 per class")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    paths, labels = list_files(args.data, args.max_per_class, args.seed)
    (trp, trl), (vap, val), (tep, tel) = split(paths, labels)

    if args.extra:
        ep, el = list_files(args.extra, 0, args.seed)
        (etrp, etrl), (evap, eval_), (etep, etel) = split(ep, el)
        trp += etrp * args.extra_repeat      # only training photos are repeated
        trl += etrl * args.extra_repeat
        vap += evap; val += eval_
        tep += etep; tel += etel
        print(f"Extra beam photos -> train {len(etrp)} (x{args.extra_repeat}) | val {len(evap)} | test {len(etep)}")
    print(f"Images -> train {len(trp)} | val {len(vap)} | test {len(tep)}")

    train_ds = make_ds(trp, trl, args.img_size, args.batch, True)
    val_ds = make_ds(vap, val, args.img_size, args.batch, False)
    test_ds = make_ds(tep, tel, args.img_size, args.batch, False)

    model = build_model(args.img_size)
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=cbs, verbose=2)

    # ---- evaluate on the untouched test split ----
    probs = model.predict(test_ds, verbose=0).ravel()
    y_true = np.array(tel)
    y_pred = (probs >= 0.5).astype(int)
    print("\nConfusion matrix [rows=true, cols=pred] (Negative, Positive):")
    print(confusion_matrix(y_true, y_pred))
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    model.save(MODEL_PATH)
    with open(META_PATH, "w") as f:
        json.dump({
            "img_size": args.img_size,
            "classes": CLASSES,
            "test_accuracy": report["accuracy"],
            "test_crack_precision": report["Positive"]["precision"],
            "test_crack_recall": report["Positive"]["recall"],
            "trained_on_images": len(trp),
        }, f, indent=2)
    print(f"\nSaved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
