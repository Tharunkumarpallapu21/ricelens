"""Stage reviewed local field photos and binary/YOLO masks without inventing labels."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageOps, ImageDraw
from dataset import CLASSES, FIELDS, LABELS, SPLITS, under, validate

INPUT_FIELDS = ("image", "annotation", "annotation_format", "label", "lot_id",
                "session_id", "device_id", "split", "source", "license",
                "unknown_variety", "reviewed")

def polygon_mask(path, size):
    """Convert reviewed YOLO segmentation polygons, ignoring instance IDs.
    Every polygon must be a rice region. Detection boxes are not segmentation.
    """
    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id = int(fields[0])
            points = [float(v) for v in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"Malformed polygon: {path}") from exc
        if class_id < 0 or len(points) < 6 or len(points) % 2 or any(
                not math.isfinite(v) or not 0 <= v <= 1 for v in points):
            raise ValueError(f"Invalid segmentation polygon: {path}")
        vertices = [(min(width-1, round(points[i]*(width-1))),
                     min(height-1, round(points[i+1]*(height-1))))
                    for i in range(0,len(points),2)]
        if len(set(vertices)) < 3:
            raise ValueError(f"Degenerate polygon: {path}")
        draw.polygon(vertices, fill=255)
    return mask

def make_mask(root, row, image):
    fmt = row["annotation_format"]
    positive = row["label"] != "non_rice"
    if fmt == "empty":
        if positive or row["annotation"].strip():
            raise ValueError("Empty masks are only for reviewed non-rice images.")
        mask = Image.new("L", image.size, 0)
    elif fmt == "png":
        with Image.open(under(root, row["annotation"])) as raw:
            mask = raw.convert("L")
    elif fmt == "yolo":
        mask = polygon_mask(under(root, row["annotation"]), image.size)
    else:
        raise ValueError(f"Unsupported annotation format: {fmt}")
    values = np.asarray(mask)
    if mask.size != image.size or not np.isin(values,[0,255]).all():
        raise ValueError("Mask must match oriented image dimensions and use only 0/255.")
    if bool(values.any()) != positive:
        raise ValueError("Mask foreground disagrees with verified rice/non-rice label.")
    return mask

def intake(root, sheet, output, allow_partial=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new output folder; existing data will not be overwritten.")
    with Path(sheet).open(newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream)
        if not set(INPUT_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Intake CSV is missing required columns.")
        rows=list(reader)
    if not rows:
        raise ValueError("No reviewed images have been supplied.")
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".rice-intake-",dir=output.parent))
    seen=set()
    result=[]
    try:
        (staging/"images").mkdir()
        (staging/"masks").mkdir()
        for row in rows:
            if row["reviewed"].strip().casefold() != "yes":
                raise ValueError(f"Image must be manually reviewed: {row['image']}")
            if row["label"] not in LABELS or row["split"] not in SPLITS:
                raise ValueError("Invalid label or split; do not infer cultivar from appearance.")
            for field in ("lot_id","session_id","device_id","source","license"):
                if not row[field].strip():
                    raise ValueError(f"Missing {field}: {row['image']}")
            if row["label"] == "unknown" and row["unknown_variety"].strip().casefold() in {
                    c.casefold() for c in CLASSES}:
                raise ValueError("A supported cultivar cannot be marked unknown.")
            with Image.open(under(root,row["image"])) as raw:
                image=ImageOps.exif_transpose(raw).convert("RGB")
            if min(image.size)<96:
                raise ValueError("Image is below minimum resolution.")
            arr=np.asarray(image)
            digest=hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate image: {row['image']}")
            seen.add(digest)
            mask=make_mask(root,row,image)
            image_rel=f"images/{digest}.png"
            mask_rel=f"masks/{digest}.png"
            image.save(staging/image_rel)
            mask.save(staging/mask_rel)
            record={k:row[k] for k in FIELDS if k not in ("image","mask")}
            record.update(image=image_rel,mask=mask_rel)
            result.append(record)
        with (staging/"manifest.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader();writer.writerows(result)
        _,counts=validate(staging,staging/"manifest.csv",require_complete=not allow_partial)
        missing={s:[label for label in (LABELS if s!="train" else (*CLASSES,"non_rice"))
                    if not counts[s][label]] for s in SPLITS}
        provenance={}
        for row in result:
            key=(row["source"],row["license"])
            provenance[key]=provenance.get(key,0)+1
        report={"images":len(result),"counts":counts,"missing_split_labels":missing,
                "complete_label_coverage":not any(missing.values()),
                "provenance":[{"source":s,"license":l,"images":n} for (s,l),n in provenance.items()],
                "status":"intake_only_not_field_validated"}
        (staging/"intake_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        staging.rename(output)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source-root",required=True)
    p.add_argument("--sheet",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--allow-partial",action="store_true",help="Permit collection batches missing class/split coverage; training still requires full validation.")
    a=p.parse_args()
    print(json.dumps(intake(a.source_root,a.sheet,a.out,a.allow_partial),indent=2))
