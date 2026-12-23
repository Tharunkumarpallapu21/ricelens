"""Quality, provenance, leakage, and background-confounder audit for RiceLens v3 datasets.

Runs existing strict manifest validation (`dataset.validate`) and additionally measures:
  - Per-image blur (Laplacian variance), brightness, and dynamic range flags.
  - Per-label border brightness distribution (flags severe background shortcuts, e.g.,
    when known rice is exclusively on black backgrounds while negatives/unknowns are gray/bright).
  - Source/license provenance breakdown and split-by-class counts.
  - Near-duplicate perceptual hash (dHash) check across splits (warning if hamming <= 4).

Never fabricates labels or modifies input files.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from dataset import CLASSES, validate


def dhash(rgb: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def image_quality(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_lum = float(gray.mean())
    std_lum = float(gray.std())
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    return {
        "blur_laplacian_var": lap_var,
        "mean_brightness": mean_lum,
        "std_brightness": std_lum,
        "border_brightness": float(border.mean()),
    }


def audit_dataset(
    root: Path,
    manifest: Path,
    *,
    require_complete: bool = True,
    min_blur_var: float = 20.0,
    min_brightness: float = 10.0,
    max_brightness: float = 245.0,
    max_border_gap: float = 35.0,
) -> dict:
    root = Path(root)
    rows, counts = validate(root, manifest, require_complete=require_complete)

    quality_flags = Counter()
    provenance = Counter()
    border_by_group: dict[str, list[float]] = defaultdict(list)
    hashes_by_split: dict[str, list[tuple[str, int]]] = defaultdict(list)
    fg_areas: dict[str, list[float]] = defaultdict(list)

    for r in rows:
        img_path = (root / r["image"]).resolve()
        msk_path = (root / r["mask"]).resolve()
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        q = image_quality(rgb)

        if q["blur_laplacian_var"] < min_blur_var:
            quality_flags["low_sharpness"] += 1
        if q["mean_brightness"] < min_brightness:
            quality_flags["too_dark"] += 1
        if q["mean_brightness"] > max_brightness:
            quality_flags["overexposed"] += 1

        group = "known_rice" if r["label"] in CLASSES else r["label"]
        border_by_group[group].append(q["border_brightness"])
        fg_areas[group].append(float((mask > 0).mean()))
        provenance[(r["source"], r["license"])] += 1
        hashes_by_split[r["split"]].append((r["image"], dhash(rgb)))

    # Border-brightness shortcut check
    border_stats = {
        g: {
            "count": len(vals),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
        for g, vals in sorted(border_by_group.items())
    }
    border_means = [s["mean"] for s in border_stats.values()]
    border_gap = float(max(border_means) - min(border_means)) if len(border_means) >= 2 else 0.0
    bg_shortcut_warning = border_gap > max_border_gap

    # Cross-split near-duplicate audit (dHash Hamming <= 4)
    near_dups = []
    splits = sorted(hashes_by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            for img1, h1 in hashes_by_split[s1]:
                for img2, h2 in hashes_by_split[s2]:
                    dist = hamming(h1, h2)
                    if dist <= 4:
                        near_dups.append({"split_a": s1, "image_a": img1, "split_b": s2, "image_b": img2, "hamming": dist})
                        if len(near_dups) >= 50:
                            break
                if len(near_dups) >= 50:
                    break

    return {
        "manifest": str(manifest),
        "total_images": len(rows),
        "counts": counts,
        "provenance": [
            {"source": s, "license": lic, "count": n}
            for (s, lic), n in sorted(provenance.items())
        ],
        "quality_flags": dict(quality_flags),
        "quality_thresholds": {
            "min_blur_var": min_blur_var,
            "min_brightness": min_brightness,
            "max_brightness": max_brightness,
        },
        "border_brightness_by_group": border_stats,
        "max_border_brightness_gap": border_gap,
        "background_shortcut_warning": bg_shortcut_warning,
        "foreground_area_by_group": {
            g: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
            for g, v in sorted(fg_areas.items())
        },
        "cross_split_near_duplicates_sampled": len(near_dups),
        "near_duplicate_examples": near_dups[:10],
        "ready_for_field_evaluation": (not bg_shortcut_warning) and (len(near_dups) == 0),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--max-border-gap", type=float, default=35.0)
    args = p.parse_args()
    result = audit_dataset(
        args.root,
        args.manifest,
        require_complete=not args.allow_partial,
        max_border_gap=args.max_border_gap,
    )
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
