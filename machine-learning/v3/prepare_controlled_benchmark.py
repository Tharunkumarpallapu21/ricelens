"""Build a reproducible, auxiliary controlled-domain benchmark for RiceLens v3.

WARNING: This script creates a CONTROLLED-DOMAIN benchmark ONLY — NOT a field
validation dataset. It uses:
  - Koklu et al. (2021) single-grain images on uniform black backgrounds (5 targets)
    with Otsu-derived foreground masks (NOT human-annotated masks).
  - Kashmiri-Rice-Seeds (darrayes, CC BY 4.0) distinct non-target cultivars on gray
    backgrounds, split disjointly by cultivar identity across val/test.
  - Project-AgML wheat seeds (CC BY 4.0, disjoint varieties across splits) and
    AI-Lab-Makerere bean leaves (MIT, official train/val/test) as hard non-rice negatives.

Do NOT use outputs from this benchmark to claim smartphone field accuracy or overwrite
production model weights. Lot/session/device tags are explicitly prefixed `aux_` to
indicate missing physical provenance from public archives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dataset import CLASSES, FIELDS, validate

SEED = 42
MIN_DIM = 96


def extract_lab_mask(rgb: np.ndarray) -> np.ndarray:
    """Derive a controlled-lab binary foreground mask (0/255) via Otsu + morphology."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Flip polarity if background was misclassified as foreground on the border
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if (border > 0).mean() > 0.5:
        mask = cv2.bitwise_not(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    clean = np.zeros_like(mask)
    min_area = max(25, int(0.005 * mask.size))
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == idx] = 255
    return clean


def image_digest(rgb: np.ndarray) -> str:
    return hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()


def build_benchmark(
    koklu_root: Path,
    kashmiri_root: Path,
    wheat_parquet: Path,
    beans_dir: Path,
    out_dir: Path,
    train_per_class: int = 250,
    val_per_class: int = 60,
    test_per_class: int = 60,
    unknown_val_per_variety: int = 30,
    unknown_test_per_variety: int = 40,
    neg_train_each: int = 150,
    neg_val_each: int = 50,
    neg_test_each: int = 50,
) -> dict:
    import pyarrow.parquet as pq

    if out_dir.exists():
        raise FileExistsError(f"Output directory exists; refusing to overwrite: {out_dir}")

    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "images").mkdir()
    (out_dir / "masks").mkdir()

    seen_hashes: set[str] = set()
    rows: list[dict] = []
    skipped = Counter()

    def save_record(
        rgb: np.ndarray,
        mask: np.ndarray,
        label: str,
        split: str,
        lot_id: str,
        session_id: str,
        device_id: str,
        source: str,
        license_name: str,
        unknown_variety: str = "",
    ) -> bool:
        if min(rgb.shape[:2]) < MIN_DIM:
            skipped["below_min_dim"] += 1
            return False
        if bool(mask.any()) != (label != "non_rice"):
            skipped["mask_label_mismatch"] += 1
            return False
        digest = image_digest(rgb)
        if digest in seen_hashes:
            skipped["duplicate_decoded_image"] += 1
            return False
        seen_hashes.add(digest)
        img_rel = f"images/{digest}.png"
        msk_rel = f"masks/{digest}.png"
        Image.fromarray(rgb).save(out_dir / img_rel)
        Image.fromarray(mask).save(out_dir / msk_rel)
        rows.append(
            {
                "image": img_rel,
                "mask": msk_rel,
                "label": label,
                "lot_id": lot_id,
                "session_id": session_id,
                "device_id": device_id,
                "split": split,
                "source": source,
                "license": license_name,
                "unknown_variety": unknown_variety,
            }
        )
        return True

    # 1. Koklu et al. (2021) — 5 known classes (black background lab benchmark)
    dataset_root = koklu_root / "files" / "Rice_Image_Dataset"
    for cls in CLASSES:
        paths = sorted((dataset_root / cls).glob("*.jpg"))
        rng.shuffle(paths)
        targets = [
            ("train", train_per_class),
            ("val", val_per_class),
            ("test", test_per_class),
        ]
        cursor = 0
        for split, want in targets:
            added = 0
            while added < want and cursor < len(paths):
                p = paths[cursor]
                cursor += 1
                rgb = np.asarray(Image.open(p).convert("RGB"))
                mask = extract_lab_mask(rgb)
                if save_record(
                    rgb=rgb,
                    mask=mask,
                    label=cls,
                    split=split,
                    lot_id=f"aux_koklu_{cls}_{split}",
                    session_id=f"aux_koklu_{split}",
                    device_id=f"aux_koklu_device_{split}",
                    source="nateraw/rice-image-dataset (Koklu et al., 2021)",
                    license_name="Verify original terms (HF mirror tagged cc0-1.0)",
                ):
                    added += 1

    # 2. Kashmiri-Rice-Seeds (CC BY 4.0) — disjoint unknown cultivars for val/test
    unknown_plan = [
        ("val", "jehlum", "Jehlum", unknown_val_per_variety),
        ("val", "mushkbudji", "Mushkibudji", unknown_val_per_variety),
        ("val", "sr-1", "SR-1", unknown_val_per_variety),
        ("test", "sr-2", "SR-2", unknown_test_per_variety),
        ("test", "sr-4", "SR-4", unknown_test_per_variety),
    ]
    for split, folder, cultivar, want in unknown_plan:
        paths = sorted((kashmiri_root / folder).glob("*.png"))
        rng.shuffle(paths)
        added = 0
        for p in paths:
            if added >= want:
                break
            rgb = np.asarray(Image.open(p).convert("RGB"))
            mask = extract_lab_mask(rgb)
            if save_record(
                rgb=rgb,
                mask=mask,
                label="unknown",
                split=split,
                lot_id=f"aux_kashmiri_{folder}_{split}",
                session_id=f"aux_kashmiri_{split}",
                device_id=f"aux_kashmiri_device_{split}",
                source="darrayes/Kashmiri-Rice-Seeds",
                license_name="CC BY 4.0",
                unknown_variety=cultivar,
            ):
                added += 1

    # 3. Hard non-rice cereal negatives: wheat seeds (disjoint varieties per split)
    wheat_table = pq.read_table(wheat_parquet)
    wheat_map = {
        0: ("train", "Akbar-19", neg_train_each),
        1: ("val", "Dilkash-20", neg_val_each),
        2: ("test", "Urooj-22", neg_test_each),
    }
    by_wheat: dict[int, list[bytes]] = {0: [], 1: [], 2: []}
    img_col = wheat_table.column("image")
    lbl_col = wheat_table.column("label")
    for i in range(wheat_table.num_rows):
        lbl = int(lbl_col[i].as_py())
        by_wheat[lbl].append(img_col[i].as_py()["bytes"])
    for lbl, (split, variety_name, want) in wheat_map.items():
        items = by_wheat[lbl]
        rng.shuffle(items)
        added = 0
        for raw_bytes in items:
            if added >= want:
                break
            rgb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
            empty = np.zeros(rgb.shape[:2], dtype=np.uint8)
            if save_record(
                rgb=rgb,
                mask=empty,
                label="non_rice",
                split=split,
                lot_id=f"aux_wheat_{variety_name}_{split}",
                session_id=f"aux_wheat_{split}",
                device_id=f"aux_wheat_device_{split}",
                source="Project-AgML/wheat_seed_variety_classification",
                license_name="CC BY 4.0",
            ):
                added += 1

    # 4. Non-rice natural negatives: bean leaves (official splits)
    beans_plan = [
        ("train", beans_dir / "beans_train.zip", neg_train_each),
        ("val", beans_dir / "beans_val.zip", neg_val_each),
        ("test", beans_dir / "beans_test.zip", neg_test_each),
    ]
    for split, zpath, want in beans_plan:
        with zipfile.ZipFile(zpath) as zf:
            names = sorted(
                n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            rng.shuffle(names)
            added = 0
            for name in names:
                if added >= want:
                    break
                rgb = np.asarray(Image.open(io.BytesIO(zf.read(name))).convert("RGB"))
                empty = np.zeros(rgb.shape[:2], dtype=np.uint8)
                if save_record(
                    rgb=rgb,
                    mask=empty,
                    label="non_rice",
                    split=split,
                    lot_id=f"aux_beans_{split}",
                    session_id=f"aux_beans_{split}",
                    device_id=f"aux_beans_device_{split}",
                    source="AI-Lab-Makerere/beans",
                    license_name="MIT",
                ):
                    added += 1

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Run the exact v3 dataset validator
    _, counts = validate(out_dir, manifest_path, require_complete=True)
    report = {
        "benchmark_scope": "controlled_domain_auxiliary_only",
        "human_annotated_masks": False,
        "mask_derivation": "Otsu threshold + border-polarity check + 3x3 ellipse open/close + CC min-area filter (positive rice only); empty zeros for non_rice",
        "field_validated": False,
        "known_confounder": (
            "Known classes (Koklu 2021) have uniform black backgrounds (border mean ~0.5), "
            "while unknown rice cultivars (Kashmiri-Rice-Seeds) have uniform gray backgrounds "
            "(border mean ~87-103) and non_rice negatives (wheat seeds, bean leaves) have "
            "gray/natural backgrounds. Segmentation may exploit background brightness."
        ),
        "seed": SEED,
        "total_images": len(rows),
        "counts": counts,
        "skipped": dict(skipped),
        "unknown_cultivar_split": {
            "val": ["Jehlum", "Mushkibudji", "SR-1"],
            "test": ["SR-2", "SR-4"],
        },
        "wheat_variety_split": {
            "train": ["Akbar-19"],
            "val": ["Dilkash-20"],
            "test": ["Urooj-22"],
        },
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--koklu-root", type=Path, default=Path("machine-learning/data/public_sources/koklu2021"))
    p.add_argument("--kashmiri-root", type=Path, default=Path("machine-learning/data/raw_downloads/kashmiri"))
    p.add_argument("--wheat-parquet", type=Path, default=Path("machine-learning/data/raw_downloads/wheat_seed_train.parquet"))
    p.add_argument("--beans-dir", type=Path, default=Path("machine-learning/data/raw_downloads"))
    p.add_argument("--out", type=Path, default=Path("machine-learning/data/controlled_bench_v3"))
    args = p.parse_args()
    try:
        report = build_benchmark(
            koklu_root=args.koklu_root,
            kashmiri_root=args.kashmiri_root,
            wheat_parquet=args.wheat_parquet,
            beans_dir=args.beans_dir,
            out_dir=args.out,
        )
    except Exception:
        if args.out.exists() and not (args.out / "benchmark_report.json").exists():
            shutil.rmtree(args.out)
        raise
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
