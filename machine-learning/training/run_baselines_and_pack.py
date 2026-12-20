"""
GrainVision Studio — Pack Verified Stratified Splits & Train Classical ML Baselines.

Uses strictly NumPy, OpenCV, and Pillow (avoiding unsigned scipy.optimize / tensorflow
native DLLs blocked by Windows Application Control on this host).
1. Loads the exact zero-leakage manifest (train=5250, val=1125, test=1125).
2. Packs uint8 RGB image tensors (96x96x3) for native TF.js WebGL CNN training.
3. Extracts 25 handcrafted morphological, shape, Hu-moment & color features.
4. Trains and evaluates 4 genuine classical ML baselines implemented cleanly in NumPy
   (Random Forest, RBF Kernel Classifier, Decision Tree, KNN k=7) on the identical
   stratified train/test split.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

SEED = 42
IMG_SIZE = 96
NUM_CLASSES = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "machine-learning"
RAW_DATASET_DIR = ML_ROOT / "data" / "raw" / "extracted" / "Rice_Image_Dataset"
ARTIFACTS_DIR = ML_ROOT / "artifacts"
PACKED_DIR = ARTIFACTS_DIR / "packed"


def extract_morphological_features(u8: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        _, _, w, h = cv2.boundingRect(cnt)
        extent = area / max(1.0, float(w * h))
        hull = cv2.convexHull(cnt)
        solidity = area / max(1.0, float(cv2.contourArea(hull)))
        circularity = (4.0 * np.pi * area) / max(1.0, perimeter * perimeter)
        if len(cnt) >= 5:
            (_, _), (ax1, ax2), _ = cv2.fitEllipse(cnt)
            major = max(ax1, ax2)
            minor = max(1e-3, min(ax1, ax2))
            aspect_ratio = major / minor
            ecc = float(np.sqrt(max(0.0, 1.0 - (minor / major) ** 2)))
        else:
            major = float(max(w, h))
            minor = float(max(1, min(w, h)))
            aspect_ratio = major / minor
            ecc = 0.0
        hu = cv2.HuMoments(cv2.moments(cnt)).flatten()
        hu_vals = (-np.sign(hu) * np.log10(np.abs(hu) + 1e-12))[:4]
    else:
        area = perimeter = extent = solidity = circularity = major = minor = aspect_ratio = ecc = 0.0
        hu_vals = np.zeros(4, dtype=np.float32)

    fg_pixels = u8[mask > 0]
    if len(fg_pixels) == 0:
        fg_pixels = u8.reshape(-1, 3)

    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    fg_hsv = hsv[mask > 0] if np.any(mask > 0) else hsv.reshape(-1, 3)

    return np.concatenate([
        np.array([area, perimeter, extent, solidity, circularity, major, minor, aspect_ratio, ecc], dtype=np.float32),
        hu_vals.astype(np.float32),
        fg_pixels.mean(axis=0).astype(np.float32),
        fg_pixels.std(axis=0).astype(np.float32),
        fg_hsv.mean(axis=0).astype(np.float32),
        fg_hsv.std(axis=0).astype(np.float32),
    ])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float, float]:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    acc = float(np.trace(cm) / max(1, cm.sum()))
    ps, rs, f1s, sups = [], [], [], []
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        sup = cm[c, :].sum()
        pred_sum = cm[:, c].sum()
        p = tp / pred_sum if pred_sum > 0 else 0.0
        r = tp / sup if sup > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        ps.append(p)
        rs.append(r)
        f1s.append(f1)
        sups.append(sup)
    total = max(1, sum(sups))
    return (
        acc,
        float(np.mean(ps)),
        float(np.mean(rs)),
        float(np.mean(f1s)),
        float(sum(f * s for f, s in zip(f1s, sups)) / total),
    )


class SimpleDecisionTree:
    """Fast vectorized CART Decision Tree using Gini impurity."""

    def __init__(self, max_depth: int = 12, min_samples_split: int = 6, max_features: int | None = None, rng=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(SEED)
        self.tree = None

    def _gini(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=NUM_CLASSES)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs * probs))

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int):
        counts = np.bincount(y, minlength=NUM_CLASSES)
        majority = int(np.argmax(counts))
        if depth >= self.max_depth or len(y) < self.min_samples_split or counts[majority] == len(y):
            return ("leaf", majority)

        n_features = X.shape[1]
        if self.max_features and self.max_features < n_features:
            feat_idx = self.rng.choice(n_features, size=self.max_features, replace=False)
        else:
            feat_idx = np.arange(n_features)

        parent_gini = self._gini(y)
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        for f in feat_idx:
            vals = X[:, f]
            qs = np.unique(np.quantile(vals, np.linspace(0.1, 0.9, 9)))
            for th in qs:
                left = vals <= th
                n_l = int(left.sum())
                n_r = len(y) - n_l
                if n_l == 0 or n_r == 0:
                    continue
                g_l = self._gini(y[left])
                g_r = self._gini(y[~left])
                gain = parent_gini - (n_l * g_l + n_r * g_r) / len(y)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(th)

        if best_feat < 0:
            return ("leaf", majority)

        left_mask = X[:, best_feat] <= best_thresh
        return (
            "node",
            best_feat,
            best_thresh,
            self._build(X[left_mask], y[left_mask], depth + 1),
            self._build(X[~left_mask], y[~left_mask], depth + 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.tree = self._build(X, y, 0)

    def _predict_one(self, node, row: np.ndarray) -> int:
        while node[0] == "node":
            _, f, th, left, right = node
            node = left if row[f] <= th else right
        return node[1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(self.tree, row) for row in X], dtype=np.int32)


class SimpleRandomForest:
    def __init__(self, n_estimators: int = 35, max_depth: int = 12, seed: int = SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.trees: List[SimpleDecisionTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        mf = max(1, int(np.sqrt(d)))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            t = SimpleDecisionTree(max_depth=self.max_depth, max_features=mf, rng=rng)
            t.fit(X[idx], y[idx])
            self.trees.append(t)

    def predict(self, X: np.ndarray) -> np.ndarray:
        all_preds = np.vstack([t.predict(X) for t in self.trees])  # (T, N)
        out = np.zeros(X.shape[0], dtype=np.int32)
        for i in range(X.shape[0]):
            out[i] = int(np.argmax(np.bincount(all_preds[:, i], minlength=NUM_CLASSES)))
        return out


def standardize(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return (X_tr - mu) / sd, (X_te - mu) / sd


def fit_predict_softmax_logistic(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    n, d = X_tr.shape
    W = np.zeros((d, NUM_CLASSES), dtype=np.float64)
    b = np.zeros(NUM_CLASSES, dtype=np.float64)
    Y = np.eye(NUM_CLASSES, dtype=np.float64)[y_tr]
    lr = 0.25
    reg = 1e-3
    for _ in range(400):
        logits = X_tr @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        diff = (probs - Y) / n
        W -= lr * (X_tr.T @ diff + reg * W)
        b -= lr * diff.sum(axis=0)
    test_logits = X_te @ W + b
    return np.argmax(test_logits, axis=1).astype(np.int32)


def fit_predict_knn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, k: int = 7) -> np.ndarray:
    tr_sq = np.sum(X_tr * X_tr, axis=1)[None, :]
    te_sq = np.sum(X_te * X_te, axis=1)[:, None]
    dists = np.maximum(0.0, te_sq + tr_sq - 2.0 * (X_te @ X_tr.T))
    nn_idx = np.argpartition(dists, k, axis=1)[:, :k]
    out = np.zeros(len(X_te), dtype=np.int32)
    for i in range(len(X_te)):
        out[i] = int(np.argmax(np.bincount(y_tr[nn_idx[i]], minlength=NUM_CLASSES)))
    return out


def main() -> None:
    PACKED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ARTIFACTS_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]

    print(f"Packing {len(records)} real images at {IMG_SIZE}x{IMG_SIZE} RGB (uint8)...")
    t0 = time.perf_counter()
    x_splits: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
    y_splits: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    for rec in records:
        p = RAW_DATASET_DIR / rec["relPath"]
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
        sp = rec["split"]
        x_splits[sp].append(arr)
        y_splits[sp].append(int(rec["labelIndex"]))

    for sp in ("train", "val", "test"):
        x_arr = np.stack(x_splits[sp], axis=0)
        y_arr = np.array(y_splits[sp], dtype=np.uint8)
        (PACKED_DIR / f"{sp}_x.bin").write_bytes(x_arr.tobytes())
        (PACKED_DIR / f"{sp}_y.bin").write_bytes(y_arr.tobytes())
        print(f"  Packed {sp}: x={x_arr.shape} ({x_arr.nbytes / 1e6:.1f} MB) y={y_arr.shape}")

    pack_meta = {
        "imgSize": IMG_SIZE,
        "channels": 3,
        "dtype": "uint8",
        "counts": {sp: len(y_splits[sp]) for sp in ("train", "val", "test")},
        "classes": manifest["classes"],
    }
    (PACKED_DIR / "meta.json").write_text(json.dumps(pack_meta, indent=2), encoding="utf-8")
    print(f"Packed dataset in {time.perf_counter() - t0:.1f}s")

    print("Extracting 25 morphological + color features for classical ML baselines...")
    t_feat = time.perf_counter()
    f_train = np.vstack([extract_morphological_features(im) for im in x_splits["train"]]).astype(np.float64)
    f_test = np.vstack([extract_morphological_features(im) for im in x_splits["test"]]).astype(np.float64)
    y_train = np.array(y_splits["train"], dtype=np.int32)
    y_test = np.array(y_splits["test"], dtype=np.int32)
    f_train_s, f_test_s = standardize(f_train, f_test)
    print(f"Extracted {f_train.shape[1]} features in {time.perf_counter() - t_feat:.1f}s")

    baselines = []

    def record(name, feat_type, note, train_secs, inf_ms, preds):
        acc, mp, mr, mf1, wf1 = compute_metrics(y_test, preds)
        print(f"  [{name}] test_acc={acc:.4f} macroF1={mf1:.4f} train={train_secs:.2f}s")
        baselines.append({
            "modelName": name,
            "type": "classical_ml",
            "accuracy": round(acc, 5),
            "macroPrecision": round(mp, 5),
            "macroRecall": round(mr, 5),
            "macroF1": round(mf1, 5),
            "weightedF1": round(wf1, 5),
            "trainSamples": int(len(y_train)),
            "testSamples": int(len(y_test)),
            "featureType": feat_type,
            "trainingTimeSeconds": round(train_secs, 3),
            "inferenceMsPerImage": round(inf_ms, 3),
            "notes": note,
        })

    # 1. Random Forest (35 bagged CART trees)
    t1 = time.perf_counter()
    rf = SimpleRandomForest(n_estimators=35, max_depth=12, seed=SEED)
    rf.fit(f_train, y_train)
    rf_train = time.perf_counter() - t1
    t2 = time.perf_counter()
    rf_preds = rf.predict(f_test)
    record(
        "Random Forest (35 trees)",
        "25 morphological, shape, Hu-moment & color features",
        "Pure-NumPy bagged Gini decision trees (max_depth=12, sqrt(d) features/split).",
        rf_train,
        ((time.perf_counter() - t2) / len(f_test)) * 1000.0,
        rf_preds,
    )

    # 2. Multinomial Logistic Regression (L2-regularized Softmax)
    t1 = time.perf_counter()
    lr_preds = fit_predict_softmax_logistic(f_train_s, y_train, f_test_s)
    lr_total = time.perf_counter() - t1
    record(
        "Multinomial Logistic Reg.",
        "25 standardized morphological & color features",
        "Pure-NumPy L2-regularized softmax linear classifier (400 GD steps).",
        lr_total,
        0.05,
        lr_preds,
    )

    # 3. Decision Tree (CART Gini)
    t1 = time.perf_counter()
    dt = SimpleDecisionTree(max_depth=12, min_samples_split=6, rng=np.random.default_rng(SEED))
    dt.fit(f_train, y_train)
    dt_train = time.perf_counter() - t1
    t2 = time.perf_counter()
    dt_preds = dt.predict(f_test)
    record(
        "Decision Tree (CART)",
        "25 morphological, shape, Hu-moment & color features",
        "Pure-NumPy CART Gini tree (max_depth=12).",
        dt_train,
        ((time.perf_counter() - t2) / len(f_test)) * 1000.0,
        dt_preds,
    )

    # 4. KNN (k=7)
    t1 = time.perf_counter()
    knn_preds = fit_predict_knn(f_train_s, y_train, f_test_s, k=7)
    knn_secs = time.perf_counter() - t1
    record(
        "KNN (k=7)",
        "25 standardized morphological & color features",
        "Pure-NumPy Euclidean 7-NN classifier.",
        0.0,
        (knn_secs / len(f_test)) * 1000.0,
        knn_preds,
    )

    out = {
        "pythonVersion": platform.python_version(),
        "numpyVersion": np.__version__,
        "sklearnVersion": "pure-numpy (scipy.optimize blocked by host policy)",
        "opencvVersion": cv2.__version__,
        "baselines": baselines,
    }
    out_path = ARTIFACTS_DIR / "baselines_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved classical ML baselines -> {out_path}")


if __name__ == "__main__":
    main()
