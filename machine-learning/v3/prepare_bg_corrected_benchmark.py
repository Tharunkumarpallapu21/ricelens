"""Build a background-bias-corrected auxiliary benchmark for RiceLens v3.

IMPORTANT:
  - Synthetic foreground-preserving background compositing is NOT genuine smartphone
    field evidence. Production weights (`public/models/`) must remain untouched.
  - ALL background textures, hands, ceramic surfaces, unknown cultivars, and negative
    sources are partitioned into disjoint train / val / test splits BEFORE compositing
    so NO background texture or negative image ever leaks across splits.
  - Both known rice (Koklu 2021) AND unknown rice (Kashmiri-Rice-Seeds) are composited
    onto the exact same split-specific shared background pool (CC0 wood/stone/sand/gravel/
    fabric/tile/metal/marble/floor/concrete + CC-BY hands + CC-BY ceramic surfaces) so the
    Stage-1 segmenter cannot exploit background brightness or texture as a class shortcut.
  - Expanded non-rice negatives cover: wheat grains, pea seeds/pulses, coffee beans,
    empty human hands, natural bean leaves, and empty stone/sand/wood/ceramic/fabric surfaces.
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

import numpy as np
from PIL import Image, ImageOps

from augment import composite_foreground, split_background_pool
from dataset import CLASSES, FIELDS, validate
from prepare_controlled_benchmark import extract_lab_mask
from vision import SIZE, letterbox

SEED = 42
TEXTURE_KEYWORDS = (
    "wood", "stone", "sand", "gravel", "rock", "fabric",
    "cloth", "tile", "metal", "concrete", "marble", "table",
    "floor", "soil", "dirt",
)


def _digest(arr: np.ndarray) -> str:
    return hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def _load_rgb_bytes(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def build_bg_corrected_benchmark(
    koklu_root: Path,
    kashmiri_root: Path,
    wheat_parquet: Path,
    pea_parquet: Path,
    textures_parquet: Path,
    beans_dir: Path,
    hands_dir: Path,
    coffee_dir: Path,
    ceramic_dir: Path,
    out_dir: Path,
    *,
    train_per_class: int = 80,
    val_per_class: int = 30,
    test_per_class: int = 40,
    unknown_val_per_variety: int = 20,
    unknown_test_per_variety: int = 30,
    neg_train_each: int = 40,
    neg_val_each: int = 20,
    neg_test_each: int = 20,
) -> dict:
    import pyarrow.parquet as pq

    if out_dir.exists():
        raise FileExistsError(f"Output exists; refusing to overwrite: {out_dir}")

    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "images").mkdir()
    (out_dir / "masks").mkdir()

    # 1. Split CC0 surface textures strictly BEFORE any compositing
    tex_table = pq.read_table(textures_parquet)
    tex_img_col = tex_table.column("image")
    tex_txt_col = tex_table.column("text")
    tex_indices = [
        i for i in range(tex_table.num_rows)
        if any(kw in str(tex_txt_col[i].as_py()).lower() for kw in TEXTURE_KEYWORDS)
    ]
    # Deduplicate and partition texture indices disjointly (70 / 15 / 15)
    tex_splits = split_background_pool(tex_indices, ratios=(0.70, 0.15, 0.15), seed=SEED)

    # 2. Split external image directories strictly BEFORE any compositing / negatives
    hands_paths = sorted(p for p in hands_dir.iterdir() if p.is_file())
    hands_splits = split_background_pool(hands_paths, ratios=(0.65, 0.175, 0.175), seed=SEED + 1)

    ceramic_paths = sorted(p for p in ceramic_dir.iterdir() if p.is_file())
    ceramic_splits = split_background_pool(ceramic_paths, ratios=(0.65, 0.175, 0.175), seed=SEED + 2)

    coffee_paths = sorted(p for p in coffee_dir.iterdir() if p.is_file())
    coffee_splits = split_background_pool(coffee_paths, ratios=(0.65, 0.175, 0.175), seed=SEED + 3)

    skipped = Counter()
    # Pre-build per-split shared background cache (textures + hands + ceramic)
    bg_pools: dict[str, list[tuple[str, np.ndarray, str]]] = {"train": [], "val": [], "test": []}
    bg_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split in ("train", "val", "test"):
        # Cap in-memory texture cache per split to keep RAM modest & fast
        max_tex = 160 if split == "train" else 50
        t_list = list(tex_splits[split])
        rng.shuffle(t_list)
        added_tex = 0
        for ti in t_list:
            if added_tex >= max_tex:
                break
            raw_tex = tex_img_col[ti].as_py()["bytes"]
            try:
                rgb = _load_rgb_bytes(raw_tex)
            except Exception:
                skipped["undecodable_texture"] += 1
                continue
            small = letterbox(rgb, SIZE)
            h = hashlib.sha256(raw_tex).hexdigest()
            bg_pools[split].append(("cc0_texture", small, h))
            bg_hashes[split].add(h)
            added_tex += 1
        # Include empty hands & ceramic in the SHARED positive+negative background pool
        for p in hands_splits[split][:30]:
            small = letterbox(_load_rgb(p), SIZE)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            bg_pools[split].append(("hand_bg", small, h))
            bg_hashes[split].add(h)
        for p in ceramic_splits[split][:25]:
            small = letterbox(_load_rgb(p), SIZE)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            bg_pools[split].append(("ceramic_bg", small, h))
            bg_hashes[split].add(h)

    # Assert strict zero background-hash overlap across splits
    overlap_tv = bg_hashes["train"] & bg_hashes["val"]
    overlap_tt = bg_hashes["train"] & bg_hashes["test"]
    overlap_vt = bg_hashes["val"] & bg_hashes["test"]
    assert not (overlap_tv or overlap_tt or overlap_vt), "Background pool leakage detected!"

    seen_hashes: set[str] = set()
    rows: list[dict] = []
    neg_counts = Counter()

    def save_pair(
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
        if bool(mask.any()) != (label != "non_rice"):
            skipped["mask_label_mismatch"] += 1
            return False
        digest = _digest(rgb)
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

    def sample_bg(split: str) -> tuple[str, np.ndarray]:
        pool = bg_pools[split]
        kind, img, _ = pool[int(np_rng.integers(0, len(pool)))]
        return kind, img

    # 3. Known rice (Koklu 2021) — composited onto split-specific shared background pool
    dataset_root = koklu_root / "files" / "Rice_Image_Dataset"
    for cls in CLASSES:
        paths = sorted((dataset_root / cls).glob("*.jpg"))
        rng.shuffle(paths)
        cursor = 0
        for split, want in (("train", train_per_class), ("val", val_per_class), ("test", test_per_class)):
            added = 0
            while added < want and cursor < len(paths):
                p = paths[cursor]
                cursor += 1
                rgb = _load_rgb(p)
                mask = extract_lab_mask(rgb)
                if not mask.any():
                    skipped["empty_otsu_mask"] += 1
                    continue
                _, bg_rgb = sample_bg(split)
                comp_rgb, comp_mask = composite_foreground(
                    rgb, mask, bg_rgb, np_rng, output_size=SIZE, scale_range=(0.50, 0.98)
                )
                if not comp_mask.any():
                    skipped["empty_composited_mask"] += 1
                    continue
                if save_pair(
                    comp_rgb,
                    comp_mask,
                    cls,
                    split,
                    lot_id=f"aux_bgcomp_koklu_{cls}_{split}",
                    session_id=f"aux_bgcomp_koklu_{split}",
                    device_id=f"aux_bgcomp_koklu_dev_{split}",
                    source="nateraw/rice-image-dataset (Koklu et al., 2021) + split-isolated CC0/hand/ceramic bg",
                    license_name="Verify original Koklu terms; bg: CC0-1.0 / CC BY 4.0",
                ):
                    added += 1

    # 4. Unknown rice (Kashmiri-Rice-Seeds, disjoint cultivars) — SAME shared background pool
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
            rgb = _load_rgb(p)
            mask = extract_lab_mask(rgb)
            if not mask.any():
                continue
            _, bg_rgb = sample_bg(split)
            comp_rgb, comp_mask = composite_foreground(
                rgb, mask, bg_rgb, np_rng, output_size=SIZE, scale_range=(0.50, 0.98)
            )
            if not comp_mask.any():
                continue
            if save_pair(
                comp_rgb,
                comp_mask,
                "unknown",
                split,
                lot_id=f"aux_bgcomp_kashmiri_{folder}_{split}",
                session_id=f"aux_bgcomp_kashmiri_{split}",
                device_id=f"aux_bgcomp_kashmiri_dev_{split}",
                source="darrayes/Kashmiri-Rice-Seeds + split-isolated CC0/hand/ceramic bg",
                license_name="CC BY 4.0; bg: CC0-1.0 / CC BY 4.0",
                unknown_variety=cultivar,
            ):
                added += 1

    empty_mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    split_neg_targets = {"train": neg_train_each, "val": neg_val_each, "test": neg_test_each}

    # 5a. Wheat cereal grains (disjoint varieties per split)
    wheat_table = pq.read_table(wheat_parquet)
    wheat_map = {0: ("train", "Akbar-19"), 1: ("val", "Dilkash-20"), 2: ("test", "Urooj-22")}
    by_wheat: dict[int, list[bytes]] = {0: [], 1: [], 2: []}
    w_img, w_lbl = wheat_table.column("image"), wheat_table.column("label")
    for i in range(wheat_table.num_rows):
        by_wheat[int(w_lbl[i].as_py())].append(w_img[i].as_py()["bytes"])
    for lbl, (split, var_name) in wheat_map.items():
        items = by_wheat[lbl]
        rng.shuffle(items)
        added = 0
        for raw in items:
            if added >= split_neg_targets[split]:
                break
            rgb = letterbox(_load_rgb_bytes(raw), SIZE)
            if save_pair(
                rgb, empty_mask, "non_rice", split,
                f"aux_wheat_{var_name}_{split}", f"aux_wheat_{split}", f"aux_wheat_dev_{split}",
                "Project-AgML/wheat_seed_variety_classification", "CC BY 4.0",
            ):
                added += 1
                neg_counts[f"{split}:wheat"] += 1

    # 5b. Pea seeds / pulses (official train vs independent test sample)
    pea_table = pq.read_table(pea_parquet)
    p_img, p_spl = pea_table.column("image"), pea_table.column("split")
    pea_train_idx = [i for i in range(pea_table.num_rows) if str(p_spl[i].as_py()) == "training sample"]
    pea_test_idx = [i for i in range(pea_table.num_rows) if str(p_spl[i].as_py()) != "training sample"]
    rng.shuffle(pea_train_idx)
    rng.shuffle(pea_test_idx)
    pea_plan = {
        "train": pea_train_idx[: neg_train_each * 2],
        "val": pea_train_idx[neg_train_each * 2 : neg_train_each * 2 + neg_val_each * 2],
        "test": pea_test_idx[: neg_test_each * 2],
    }
    for split, idxs in pea_plan.items():
        added = 0
        for idx in idxs:
            if added >= split_neg_targets[split]:
                break
            rgb = letterbox(_load_rgb_bytes(p_img[idx].as_py()["bytes"]), SIZE)
            if save_pair(
                rgb, empty_mask, "non_rice", split,
                f"aux_pea_{split}", f"aux_pea_{split}", f"aux_pea_dev_{split}",
                "Project-AgML/pea_seed_viability_classification", "CC BY 4.0",
            ):
                added += 1
                neg_counts[f"{split}:pea_pulse"] += 1

    # 5c. Coffee beans / seeds (disjoint pools)
    for split in ("train", "val", "test"):
        added = 0
        for p in coffee_splits[split]:
            if added >= split_neg_targets[split]:
                break
            rgb = letterbox(_load_rgb(p), SIZE)
            if save_pair(
                rgb, empty_mask, "non_rice", split,
                f"aux_coffee_{split}", f"aux_coffee_{split}", f"aux_coffee_dev_{split}",
                "SamruddhK/coffee-bean-grading-dataset", "MIT",
            ):
                added += 1
                neg_counts[f"{split}:coffee_bean"] += 1

    # 5d. Empty human hands (disjoint pools; SAME pool also backs some rice positives!)
    for split in ("train", "val", "test"):
        added = 0
        for p in hands_splits[split]:
            if added >= split_neg_targets[split]:
                break
            rgb = letterbox(_load_rgb(p), SIZE)
            if save_pair(
                rgb, empty_mask, "non_rice", split,
                f"aux_hands_{split}", f"aux_hands_{split}", f"aux_hands_dev_{split}",
                "Xuban/rock-paper-scissors-room", "CC BY 4.0",
            ):
                added += 1
                neg_counts[f"{split}:empty_hand"] += 1

    # 5e. Bean leaves (official splits)
    for split, zname in (("train", "beans_train.zip"), ("val", "beans_val.zip"), ("test", "beans_test.zip")):
        with zipfile.ZipFile(beans_dir / zname) as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
            rng.shuffle(names)
            added = 0
            for name in names:
                if added >= split_neg_targets[split]:
                    break
                rgb = letterbox(_load_rgb_bytes(zf.read(name)), SIZE)
                if save_pair(
                    rgb, empty_mask, "non_rice", split,
                    f"aux_beans_{split}", f"aux_beans_{split}", f"aux_beans_dev_{split}",
                    "AI-Lab-Makerere/beans", "MIT",
                ):
                    added += 1
                    neg_counts[f"{split}:bean_leaf"] += 1

    # 5f. Empty surfaces: CC0 stone/sand/gravel/wood/fabric/tile/metal/floor + CC-BY ceramic
    for split in ("train", "val", "test"):
        added = 0
        pool_half = split_neg_targets[split] // 2
        for ti in tex_splits[split]:
            if added >= pool_half:
                break
            try:
                rgb = letterbox(_load_rgb_bytes(tex_img_col[ti].as_py()["bytes"]), SIZE)
            except Exception:
                skipped["undecodable_texture_neg"] += 1
                continue
            if save_pair(
                rgb, empty_mask, "non_rice", split,
                f"aux_cc0_surface_{split}", f"aux_cc0_surface_{split}", f"aux_cc0_surface_dev_{split}",
                "dream-textures/textures-color-1k", "CC0-1.0",
            ):
                added += 1
                neg_counts[f"{split}:cc0_surface"] += 1
        for p in ceramic_splits[split]:
            if added >= split_neg_targets[split]:
                break
            rgb = letterbox(_load_rgb(p), SIZE)
            if save_pair(
                rgb, empty_mask, "non_rice", split,
                f"aux_ceramic_{split}", f"aux_ceramic_{split}", f"aux_ceramic_dev_{split}",
                "JayLL13/ceramic-pattern-dataset", "CC BY 4.0",
            ):
                added += 1
                neg_counts[f"{split}:ceramic_surface"] += 1

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    _, counts = validate(out_dir, manifest_path, require_complete=True)
    report = {
        "benchmark_scope": "bg_corrected_synthetic_auxiliary_only",
        "synthetic_background_composited": True,
        "human_annotated_masks": False,
        "field_validated": False,
        "seed": SEED,
        "total_images": len(rows),
        "counts": counts,
        "negative_breakdown": dict(sorted(neg_counts.items())),
        "background_pool_sizes": {k: len(v) for k, v in bg_pools.items()},
        "background_hash_overlap_across_splits": 0,
        "skipped": dict(skipped),
        "missing_open_license_negative_categories": [
            "barley_grains (no clean single-grain open image set verified without restricted license)",
            "empty_bowls_and_plates (real smartphone empty dishware required in field collection)",
            "consented_human_faces (intentionally excluded until explicit consent dataset provided)",
        ],
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--koklu-root", type=Path, default=Path("machine-learning/data/public_sources/koklu2021"))
    p.add_argument("--kashmiri-root", type=Path, default=Path("machine-learning/data/raw_downloads/kashmiri"))
    p.add_argument("--wheat-parquet", type=Path, default=Path("machine-learning/data/raw_downloads/wheat_seed_train.parquet"))
    p.add_argument("--pea-parquet", type=Path, default=Path("machine-learning/data/raw_downloads/pea_seed_train.parquet"))
    p.add_argument("--textures-parquet", type=Path, default=Path("machine-learning/data/raw_downloads/cc0_textures_1k.parquet"))
    p.add_argument("--beans-dir", type=Path, default=Path("machine-learning/data/raw_downloads"))
    p.add_argument("--hands-dir", type=Path, default=Path("machine-learning/data/raw_downloads/hands_rps"))
    p.add_argument("--coffee-dir", type=Path, default=Path("machine-learning/data/raw_downloads/coffee_beans"))
    p.add_argument("--ceramic-dir", type=Path, default=Path("machine-learning/data/raw_downloads/ceramic"))
    p.add_argument("--out", type=Path, default=Path("machine-learning/data/bg_corrected_bench_v3"))
    args = p.parse_args()
    try:
        report = build_bg_corrected_benchmark(
            koklu_root=args.koklu_root,
            kashmiri_root=args.kashmiri_root,
            wheat_parquet=args.wheat_parquet,
            pea_parquet=args.pea_parquet,
            textures_parquet=args.textures_parquet,
            beans_dir=args.beans_dir,
            hands_dir=args.hands_dir,
            coffee_dir=args.coffee_dir,
            ceramic_dir=args.ceramic_dir,
            out_dir=args.out,
        )
    except Exception:
        if args.out.exists() and not (args.out / "benchmark_report.json").exists():
            shutil.rmtree(args.out)
        raise
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
