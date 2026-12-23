# RiceLens v3 — Field Collection & Annotation Guide

> **Purpose:** Reproducible protocol for collecting, verifying, annotating, and staging genuine smartphone photographs for RiceLens v3. Synthetic background compositing and controlled laboratory datasets are auxiliary pretraining tools only and never substitute for independent smartphone field validation.

## 1. Blocked Public Downloads (Do Not Circumvent)

The two Mendeley Data records below remain **blocked for automated download** by Cloudflare anti-bot challenge (`HTTP 403`, `cf-mitigated: challenge`). Do not attempt to bypass these checks. Download them manually in a standard web browser and verify SHA-256 before staging:

| Source | DOI | Filename | Bytes | Publisher SHA-256 | Format Note |
|---|---|---|---:|---|---|
| Zafar et al. (2026) | `10.17632/jcgmmpbv6g.1` | `Rice Grain Dataset.zip` | `1,360,552,792` | `c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c` | `.zip` — 3 unspecified crop classes; do not map blindly into the 5 targets |
| P. Sethy (2022) | `10.17632/c5y6gjwdzh.1` | `Milled Rice Dataset.7z` | `159,586,235` | `5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5` | **`.7z` (7-Zip), not `.zip`** — verify hash and extract with `7z x` into an isolated folder |

## 2. Target Scope & Verified Specimens

Supported 5-class target set: `Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`.

- Retain supplier invoice, packaging photo, or cultivar certification outside Git.
- Never relabel an unverified local variety into one of the five targets.
- Collect **verified out-of-scope rice cultivars** (`label = unknown`, mandatory `unknown_variety` name) using **disjoint cultivar identities** in `val` vs `test`.

## 3. Capture Protocol & Diversity Matrix

Each **physical lot**, **capture session**, and **smartphone device** belongs to **exactly one split** (`train`, `val`, or `test`). Never split burst photos of the same pile/lot across splits.

| Category | Required Scenarios | Pilot Target | Full Target |
|---|---|---:|---:|
| Known rice (`5` classes) | Loose grains on dark matte surface, light plate/ceramic bowl, wooden table, steel bowl, held in palm/hand; overhead + angled; daylight + warm indoor LED + shadow | `30`/class/split | `150+`/class/split |
| Unknown rice (`unknown`) | Disjoint cultivars across `val` and `test` captured on the **same backgrounds/containers/devices** as known rice | `60` val / `60` test | `150+` val / `150+` test |
| Non-rice negatives (`non_rice`) | Empty hands, consented faces/skin, empty plates/bowls/cups, wooden/marble/metal tables, floors, cloth, wheat, barley, oats, lentils, chickpeas, beans, peas, sesame, stones, sand, gravel, household objects | `150`/split | `350+`/split |

> **Background Shortcut Prevention Rule:** Every container/background type (hand, bowl, plate, dark surface, table, cloth) MUST appear in **both** rice and matched non-rice photographs within every split so background characteristics never correlate with the label.

> **Privacy Rule:** Do not collect identifiable photos of people (hands/faces) without explicit documented consent. Store no personal names or GPS EXIF data in committed files.

## 4. Image Quality & Rejection Criteria

Before annotation, check with `check_field_readiness.py` (automatically flags low-resolution, extreme dark/overexposed, and blurry frames):
- Minimum short side: **`>= 96 px`** (recommended `>= 480 px` raw before export).
- Avoid heavy motion blur, extreme glare/clipping, screenshots with UI overlays, and app predictions used as labels.
- Record **unusable / degraded** frames separately if testing the `low_confidence` rejection path.

## 5. Mask Annotation Standard

Use `machine-learning/v3/annotate.html` (offline browser canvas), CVAT, or Label Studio:
- Export binary single-channel PNG masks matching **EXIF-corrected** image dimensions.
- Pixel value **`255`** = visible raw uncooked rice grain foreground.
- Pixel value **`0`** = everything else (hands, bowls, plates, cloth, table, shadows, wheat/barley/pulses, dust, stones).
- For **every `non_rice` image**, mask MUST be completely zero (`annotation_format = empty`).
- For YOLO polygon exports (`annotation_format = yolo`), verify every polygon represents rice foreground (never bounding boxes!).
- **Touching grains:** Binary semantic masks merge touching kernels; record multi-kernel clusters honestly and do not fabricate instance counts.

## 6. Provenance, Manifest & Intake Workflow

1. Copy `machine-learning/v3/intake.template.csv` into ignored `machine-learning/data/field_raw/intake.csv`.
2. Fill every required column:
   - `image`, `annotation`, `annotation_format` (`png`, `yolo`, or `empty`)
   - `label` (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`, `unknown`, `non_rice`)
   - `lot_id` (unique physical sample lot or negative scene ID)
   - `session_id` (unique capture session ID)
   - `device_id` (camera device identifier, anonymized)
   - `split` (`train`, `val`, or `test`)
   - `source`, `license` (explicit permission / CC license / `own_capture_consented`)
   - `unknown_variety` (required when `label = unknown`, blank otherwise)
   - `reviewed` (`yes` ONLY after manual human verification of label + mask alignment)
3. Stage via `intake.py`:
   ```bash
   python machine-learning/v3/intake.py \
     --source-root machine-learning/data/field_raw \
     --sheet machine-learning/data/field_raw/intake.csv \
     --out machine-learning/data/field_v1
   ```
4. Audit dataset readiness, background-confounder balance, blur/exposure stats, and split leakage:
   ```bash
   python machine-learning/v3/check_field_readiness.py \
     --root machine-learning/data/field_v1 \
     --manifest machine-learning/data/field_v1/manifest.csv \
     --out machine-learning/artifacts/field_v1_readiness.json
   ```
5. Keep all raw photos, masks, and provenance receipts outside Git under `machine-learning/data/`.
