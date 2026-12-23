"""Deduplicate the verified Sethy Milled Rice archive into unique unknown-rice samples.

Audit findings (2026-12-23, commit 103d913):
  - All 5 target classes in Sethy (Arborio, Basmati, Ipsala, Jasmine, Karacadag) are
    100% byte-for-byte identical copies of Koklu et al. (2021) (74,703 unique overlaps).
  - The 3 additional cultivars (Jhili, Massori, SonaMasoori) contain 44,524 exact
    duplicate copies across 45,000 files, leaving 476 unique files total.
  - Of those 476 unique images, only 115 meet the v3 minimum dimension (>= 96 px).

This script copies ONLY genuinely new, unique (both file-bytes SHA-256 and decoded
pixel SHA-256), non-Koklu, >= 96 px images from `Jhili`, `Massori`, and `SonaMasoori`
into an auxiliary unknown-rice directory with a full provenance manifest. It does NOT
modify `public_sources/sethy/` or `public_sources/koklu2021/` and marks all outputs
`field_split_eligible: false`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TARGET_CLASSES = ("Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag")
UNKNOWN_CULTIVARS = {
    "Jhili": "Jhili",
    "Massori": "Massori",
    "SonaMasoori": "Sona Masoori (Sethy: SonaMasoori)",
}
MIN_DIM = 96


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def pixel_sha256(rgb: np.ndarray) -> str:
    return hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()


def deduplicate_sethy_unknowns(
    sethy_root: Path,
    koklu_root: Path,
    output_dir: Path,
    min_dim: int = MIN_DIM,
) -> dict:
    sethy_images = sethy_root / "files" / "image_Dataset"
    koklu_images = koklu_root / "files" / "Rice_Image_Dataset"
    if not sethy_images.is_dir():
        raise FileNotFoundError(f"Sethy staged directory not found: {sethy_images}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    # Build Koklu file-SHA256 exclusion set across all 5 target classes
    koklu_file_hashes: set[str] = set()
    if koklu_images.is_dir():
        for cls in TARGET_CLASSES:
            cls_dir = koklu_images / cls
            if cls_dir.is_dir():
                for f in cls_dir.glob("*"):
                    if f.is_file():
                        koklu_file_hashes.add(file_sha256(f))

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".sethy-dedup-", dir=output_dir.parent))
    try:
        (tmp / "images").mkdir()
        seen_file: set[str] = set()
        seen_pixel: set[str] = set()
        records: list[dict] = []
        stats: dict[str, Counter] = {}

        for folder, cultivar_label in sorted(UNKNOWN_CULTIVARS.items()):
            cdir = sethy_images / folder
            st = Counter()
            stats[folder] = st
            if not cdir.is_dir():
                continue
            for p in sorted(cdir.iterdir()):
                if not p.is_file():
                    continue
                st["total_files"] += 1
                fhash = file_sha256(p)
                if fhash in koklu_file_hashes:
                    st["koklu_overlap"] += 1
                    continue
                if fhash in seen_file:
                    st["internal_file_dup"] += 1
                    continue
                seen_file.add(fhash)
                try:
                    with Image.open(p) as im:
                        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                except Exception:
                    st["undecodable"] += 1
                    continue
                phash = pixel_sha256(rgb)
                if phash in seen_pixel:
                    st["internal_pixel_dup"] += 1
                    continue
                seen_pixel.add(phash)
                h, w = rgb.shape[:2]
                if min(h, w) < min_dim:
                    st["below_min_dim"] += 1
                    continue
                out_rel = f"images/{folder}_{phash[:16]}.png"
                Image.fromarray(rgb).save(tmp / out_rel)
                border = np.concatenate([rgb[0].ravel(), rgb[-1].ravel(), rgb[:, 0].ravel(), rgb[:, -1].ravel()])
                records.append(
                    {
                        "image": out_rel,
                        "source_relative_path": f"{folder}/{p.name}",
                        "label": "unknown",
                        "unknown_variety": cultivar_label,
                        "width": int(w),
                        "height": int(h),
                        "border_mean": round(float(border.mean()), 2),
                        "source_file_sha256": fhash,
                        "decoded_pixel_sha256": phash,
                        "source": "P. Sethy, Milled Rice Grain (10.17632/c5y6gjwdzh.1)",
                        "license": "CC BY 4.0",
                        "role": "auxiliary_unknown_rice_only",
                        "field_split_eligible": "false",
                    }
                )
                st["retained"] += 1

        fields = [
            "image", "source_relative_path", "label", "unknown_variety",
            "width", "height", "border_mean", "source_file_sha256",
            "decoded_pixel_sha256", "source", "license", "role", "field_split_eligible",
        ]
        with (tmp / "manifest_auxiliary_unknown.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(records)

        report = {
            "source": "sethy-milled",
            "doi": "10.17632/c5y6gjwdzh.1",
            "license": "CC BY 4.0",
            "role": "auxiliary_unknown_rice_only",
            "field_split_eligible": False,
            "human_annotated_masks": False,
            "min_dim_px": min_dim,
            "koklu_exclusion_hashes": len(koklu_file_hashes),
            "retained_total": len(records),
            "by_folder": {k: dict(v) for k, v in stats.items()},
            "note": (
                "Target 5 classes excluded (100% byte-for-byte overlap with Koklu et al. 2021). "
                "Dark background (border_mean ~5-9); apply split-isolated background randomization "
                "before any auxiliary unknown evaluation."
            ),
        }
        (tmp / "dedup_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.rename(output_dir)
        return report
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sethy-root", type=Path, default=Path("machine-learning/data/public_sources/sethy"))
    p.add_argument("--koklu-root", type=Path, default=Path("machine-learning/data/public_sources/koklu2021"))
    p.add_argument("--out", type=Path, default=Path("machine-learning/data/public_sources/sethy_dedup_unknown"))
    p.add_argument("--min-dim", type=int, default=MIN_DIM)
    args = p.parse_args()
    print(json.dumps(deduplicate_sethy_unknowns(args.sethy_root, args.koklu_root, args.out, args.min_dim), indent=2))


if __name__ == "__main__":
    main()
