"""Background-only vs foreground-only shortcut diagnostic for RiceLens v3.

Trains a lightweight MobileNetV3Small probe (linear head over frozen ImageNet features,
using the same train/val/test split with zero leakage) under three input views:
  1. `full`            — unmasked RGB image
  2. `foreground_only` — background pixels zeroed out using the ground-truth/derived mask
  3. `background_only` — rice foreground pixels filled with border mean color

Interpretation:
  - A healthy model has high `foreground_only` accuracy and near-chance (`~1/5 = 0.20`)
    `background_only` accuracy.
  - High `background_only` accuracy (`>> 0.20`) exposes a severe background shortcut.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from augment import mask_out_background, mask_out_foreground
from dataset import CLASSES, load_pair, validate
from vision import SIZE, letterbox


def _build_views(root: Path, rows: list[dict], split: str, max_per_class: int | None = None) -> dict:
    subset = [r for r in rows if r["split"] == split and r["label"] in CLASSES]
    if max_per_class is not None:
        kept = []
        counts = {c: 0 for c in CLASSES}
        for r in subset:
            if counts[r["label"]] < max_per_class:
                kept.append(r)
                counts[r["label"]] += 1
        subset = kept

    full, fg, bg, labels = [], [], [], []
    for r in subset:
        rgb, mask = load_pair(root, r)
        rgb_l = letterbox(rgb, SIZE)
        msk_l = (letterbox(mask, SIZE, mask=True) > 0).astype(np.uint8) * 255
        full.append(rgb_l)
        fg.append(mask_out_background(rgb_l, msk_l))
        bg.append(mask_out_foreground(rgb_l, msk_l, fill_mode="mean"))
        labels.append(CLASSES.index(r["label"]))

    return {
        "full": np.stack(full).astype(np.float32) / 255.0,
        "foreground_only": np.stack(fg).astype(np.float32) / 255.0,
        "background_only": np.stack(bg).astype(np.float32) / 255.0,
        "y": np.asarray(labels, dtype=np.int32),
    }


def _extract_features(backbone: tf.keras.Model, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    feats = []
    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size] * 255.0
        feats.append(backbone(chunk, training=False).numpy())
    return np.concatenate(feats, axis=0)


def run_diagnostic(root: Path, manifest: Path, *, max_train_per_class: int = 80, seed: int = 42) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    tf.keras.utils.set_random_seed(seed)
    rows, _ = validate(root, manifest, require_complete=True)
    tr = _build_views(root, rows, "train", max_per_class=max_train_per_class)
    te = _build_views(root, rows, "test", max_per_class=None)

    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=(SIZE, SIZE, 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
        include_preprocessing=True,
    )

    results = {}
    for view in ("full", "foreground_only", "background_only"):
        x_tr = _extract_features(backbone, tr[view])
        x_te = _extract_features(backbone, te[view])
        probe = LogisticRegression(max_iter=1000, random_state=seed)
        probe.fit(x_tr, tr["y"])
        pred = probe.predict(x_te)
        results[view] = {
            "train_n": int(len(tr["y"])),
            "test_n": int(len(te["y"])),
            "test_accuracy": float(accuracy_score(te["y"], pred)),
            "test_macro_f1": float(f1_score(te["y"], pred, average="macro")),
        }

    chance = 1.0 / len(CLASSES)
    bg_acc = results["background_only"]["test_accuracy"]
    fg_acc = results["foreground_only"]["test_accuracy"]
    return {
        "manifest": str(manifest),
        "classes": list(CLASSES),
        "random_chance": chance,
        "views": results,
        "background_shortcut_excess_over_chance": float(bg_acc - chance),
        "fg_minus_bg_accuracy_gap": float(fg_acc - bg_acc),
        "note": "Auxiliary linear-probe shortcut diagnostic (NOT a production classifier or field validation).",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--max-train-per-class", type=int, default=80)
    args = p.parse_args()
    res = run_diagnostic(args.root, args.manifest, max_train_per_class=args.max_train_per_class)
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
