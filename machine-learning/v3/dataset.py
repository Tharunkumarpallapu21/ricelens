"""Validate a locally collected, independently labelled smartphone dataset."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

CLASSES = ("Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag")
LABELS = (*CLASSES, "unknown", "non_rice")
SPLITS = ("train", "val", "test")
FIELDS = ("image", "mask", "label", "lot_id", "session_id", "device_id",
          "split", "source", "license", "unknown_variety")

def under(root, value):
    root = Path(root)
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or out-of-root file: {value}")
    return path

def load_pair(root, row):
    with Image.open(under(root, row["image"])) as raw:
        rgb = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
    with Image.open(under(root, row["mask"])) as raw:
        mask = np.asarray(raw.convert("L"))
    if rgb.shape[:2] != mask.shape or min(mask.shape) < 96:
        raise ValueError(f"Mask/image dimensions invalid: {row['image']}")
    if not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Mask must contain only 0 and 255: {row['mask']}")
    if bool(mask.any()) != (row["label"] != "non_rice"):
        raise ValueError(f"Mask disagrees with label: {row['image']}")
    return rgb, mask

def validate(root, manifest, require_complete=True):
    root = Path(root)
    with Path(manifest).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Manifest columns missing")
        rows = list(reader)
    if not rows:
        raise ValueError("No labelled data: collect images and masks first.")
    owners = {k: {} for k in ("lot_id", "session_id", "device_id", "unknown_variety")}
    hashes = set()
    counts = {s: {label: 0 for label in LABELS} for s in SPLITS}
    for r in rows:
        for k in FIELDS[:-1]:
            if not (r.get(k) or "").strip():
                raise ValueError(f"Missing {k}: {r.get('image')}")
        if r["label"] not in LABELS or r["split"] not in SPLITS:
            raise ValueError(f"Invalid label or split: {r['image']}")
        if r["label"] == "unknown" and not r["unknown_variety"].strip():
            raise ValueError("Unknown rice requires independently verified cultivar identity.")
        if r["label"] != "unknown" and r["unknown_variety"].strip():
            raise ValueError("unknown_variety only applies to unknown rice.")
        for k, seen in owners.items():
            key = r[k].strip().casefold()
            if not key:
                continue
            if key in seen and seen[key] != r["split"]:
                raise ValueError(f"Split leakage via {k}: {key}")
            seen[key] = r["split"]
        rgb, _ = load_pair(root, r)
        digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate decoded image: {r['image']}")
        hashes.add(digest)
        counts[r["split"]][r["label"]] += 1
    if require_complete:
        for split in SPLITS:
            required = (*CLASSES, "non_rice") if split == "train" else LABELS
            for label in required:
                if counts[split][label] == 0:
                    raise ValueError(f"No {label} images in {split}")
    return rows, counts

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--manifest", required=True)
    args = p.parse_args()
    _, counts = validate(args.root, args.manifest)
    print(json.dumps(counts, indent=2))
