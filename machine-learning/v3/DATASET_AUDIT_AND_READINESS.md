# RiceLens v3 — Dataset Audit, Provenance & GPU Readiness Report

Date: 2026-12-23
Branch: `feat/ricelens-v3-field-recognition` (base commit: `ffc2d1b`, PR #2)
Target Scope: **5 supported rice classes** (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`).

> **GPU & Field Status:** Current VM has **no NVIDIA GPU** (`4 vCPU Intel Xeon @ 2.00 GHz`, `15 GiB RAM`, `85 GiB` free disk). **Zero GPU training runs have occurred**, and **zero genuine smartphone field photographs** have been collected yet. Therefore, no production acceptance gate is marked passed and `public/models/` remains unchanged.

## 1. Complete Dataset Inventory, Licenses & SHA-256 Provenance

### A. Publisher Mendeley Archives (Transferred from Google Drive `My Drive/RiceLens_Datasets/`, 2026-12-23)

| Source Key | DOI | Filename | Expected Bytes | Local SHA-256 | Publisher SHA-256 | License | Status |
|---|---|---|---:|---|---|---|---|
| `zafar-trays` | `10.17632/jcgmmpbv6g.1` | `Rice Grain Dataset.zip` | `1,360,552,792` | `03ce559b7f21129045e00df849277c45052f5116a8ccd6b0d2ee1f56b9a75ac9` | `c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c` | CC BY 4.0 | **SHA-256 mismatch — NOT staged** (`28` corrupt CRC/header entries inside `yolo_dataset/train/images/`; confirmed identical bad hash across 2 independent Drive downloads) |
| `sethy-milled` | `10.17632/c5y6gjwdzh.1` | `Milled Rice Dataset.7z` | `159,586,235` | `5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5` | `5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5` | CC BY 4.0 | **SHA-256 verified & staged** into `public_sources/sethy/` (`120,000` files, `auxiliary_classification`, `field_split_eligible: false`) |

#### Full Exact SHA-256 Audit of `sethy-milled` (`120,000` files — Critical Duplicate Finding)

| Folder | Total Files | Unique SHA-256 | Exact Internal Dup Copies | Exact Overlap w/ Köklü 2021 | Unique `< 96 px` | New Unique `>= 96 px` |
|---|---:|---:|---:|---:|---:|---:|
| `Arborio` | `15,000` | `15,000` | `0` | **`15,000` (100%)** | `0` | **`0`** |
| `Basmati` | `15,000` | `15,000` | `0` | **`15,000` (100%)** | `0` | **`0`** |
| `Ipsala` | `15,000` | `14,703` | `297` | **`14,703` (100%)** | `0` | **`0`** |
| `Jasmine` | `15,000` | `15,000` | `0` | **`15,000` (100%)** | `0` | **`0`** |
| `Karacadag` | `15,000` | `15,000` | `0` | **`15,000` (100%)** | `0` | **`0`** |
| `Jhili` | `15,000` | `144` | **`14,856` (99.0%)** | `0` | `42` | **`102`** |
| `Massori` | `15,000` | `276` | **`14,724` (98.2%)** | `0` | `271` | **`5`** |
| `SonaMasoori` | `15,000` | `56` | **`14,944` (99.6%)** | `0` | `48` | **`8`** |
| **TOTAL** | **`120,000`** | **`75,179`** | **`44,821`** | **`74,703`** | **`361`** | **`115`** |

> **Impact:** Do **NOT** mix Sethy's 5 target folders with Köklü et al. (2021) — they are `100%` byte-for-byte duplicates. Only `115` unique `>= 96 px` out-of-scope images exist across `Jhili` (`102`), `Massori` (`5`), and `SonaMasoori` (`8`), suitable solely as deduplicated `unknown` auxiliary samples (dark background `border_mean ≈ 5.3–9.4`).

#### Read-Only Contents Inspection & Corruption Investigation of `zafar-trays` (Pending Clean Re-Upload)

- **Drive check (2026-12-23):** `My Drive/RiceLens_Datasets/` still contains only the original file `1zQ0YWkX3MJgh5UkCl7oU18Jy_Ob-Uk4U` (`modifiedTime: 2026-12-23T10:42:04.622Z`, single revision, nothing in Trash). No replacement file has arrived on Drive yet.
- **Publisher metadata (`jcgmmpbv6g`):** Only `v1` exists (`publish_date: 2026-06-12T02:45:55.777Z`, `modified_on: 2026-06-11T10:41:15.684Z`), still listing `size: 1,360,552,792` B and `sha256_hash: c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c`.
- **Contiguous corruption signature (`28` members, `272/285` readable train JPGs):**
  - Region 1: `offset 451,023,119 – 475,410,866` (`15` members: `IMG_0169.npy` .. `IMG_0183.npy`)
  - Region 2: `offset 905,582,856 – 927,189,642` (`13` members: `IMG_9904.npy` .. `IMG_9912.npy`)
  - Two ~25 MB regions spaced ~454 MB apart is consistent with resumed/chunked download corruption. Per integrity rules, `public_sources/zafar/` was **not** staged and auxiliary segmentation preparation remains **blocked** until a hash-verified copy arrives.
- **3 non-target cultivars in `cnn_dataset/` (`12,999` JPGs):** `1509` (`3,000` train / `300` val / `383` test), `IRRI-6` (`3,000` train / `300` val / `614` test), `Super White` (`3,000` train / `300` val / `2,102` test). **Do NOT map into the 5 supported classes.**
- **Genuine YOLOv8 instance-segmentation polygons in `yolo_dataset/`:** `285` train + `80` valid + `42` test = `407` label `.txt` files (sample test tray `IMG_0020`: `61` kernel polygon instances, `22–26` normalized coords each).

#### Deduplicated Sethy Auxiliary Unknown-Rice Output (`deduplicate_sethy.py`)

Staged cleanly into `machine-learning/data/public_sources/sethy_dedup_unknown/` (`role: auxiliary_unknown_rice_only`, `field_split_eligible: false`, excluded `74,703` Köklü SHA-256 hashes):
- `Jhili`: **`102`** retained (`14,856` internal dups, `42` `< 96 px`)
- `Massori`: **`5`** retained (`14,724` internal dups, `271` `< 96 px`)
- `SonaMasoori`: **`8`** retained (`14,944` internal dups, `48` `< 96 px`)
- Total: **`115` unique `>= 96 px` unknown-rice images** with full `source_file_sha256` and `decoded_pixel_sha256` provenance (`manifest_auxiliary_unknown.csv`, `dedup_report.json`). Note: dark background (`border_mean ≈ 5–9`); apply split-isolated background randomization before auxiliary evaluation.



### B. Locally Acquired Open-Access Archives & Files (`machine-learning/data/raw_downloads/`, Gitignored)

| File / Folder | Upstream Source | License | Bytes / Files | Verified SHA-256 | Role |
|---|---|---|---:|---|---|
| `rice-image-dataset.zip` | `nateraw/rice-image-dataset` (Köklü et al., 2021) | Verify original terms (HF tagged `cc0-1.0`) | `230,059,472` B (`75,000` JPGs) | `560b0934c38675b241e871c13032aa44871cf122c62dc51f349c741a677ed14d` | Auxiliary 5-class lab rice (`15k`/class, black bg) |
| `kashmiri/` | `darrayes/Kashmiri-Rice-Seeds` | CC BY 4.0 | `500` PNGs (`100`/cultivar) | Per-image hash in manifest | Auxiliary unknown rice (`Jehlum`, `Mushkibudji`, `SR-1`, `SR-2`, `SR-4`) |
| `vietnamese_rice.parquet` | `InriaXagriscienceFM/t_rice_vietnamese_rice_variety_classification` | CC BY 4.0 | `19,435,413` B (`49` imgs) | `08685d76478281780ed3375c63094c73d65e74a9d482b5c694ddede47e7fb164` | **NEW** auxiliary unknown rice (`Bac Thinh`: 18, `Gao Campuchia`: 14, `Tam thom`: 17) |
| `wheat_seed_train.parquet` | `Project-AgML/wheat_seed_variety_classification` | CC BY 4.0 | `31,104,631` B (`1,124` imgs) | `04ae3cc91b52e155d01246f9c98dba69d2be5d0405fca4fcce2ae067051fb61f` | Hard `non_rice` cereal (`Akbar-19`, `Dilkash-20`, `Urooj-22`) |
| `pea_seed_train.parquet` | `Project-AgML/pea_seed_viability_classification` | CC BY 4.0 | `270,022,669` B (`3,000` imgs) | `231692592f6e9f7bc74312eb4baf5b9a17ecb65e2156c298f01e56c4c65413f7` | Hard `non_rice` pulses (official train vs independent test) |
| `pulses_bd.parquet` | `InriaXagriscienceFM/seven_major_pulses_of_bangladesh_d_unlabeled` | CC BY 4.0 | `179,033,901` B (`2,956` imgs) | `ad3ed29854740b7232fb1b83c3d387edacb87cf9d0d7873cce04944cb56c74bc` | **NEW** 16 pulse classes (`Red Lentils`, `Chickpea`, `Pigeon Pea`, `Black/Green/Horse Gram`, `Kidney/Hyacinth Bean`, `Peas`, etc.) |
| `coffee_beans/` | `SamruddhK/coffee-bean-grading-dataset` | MIT | `180` JPGs sampled | Per-image hash in manifest | Hard `non_rice` coffee seeds |
| `hands_rps/` | `Xuban/rock-paper-scissors-room` | CC BY 4.0 | `180` JPGs sampled | Per-image hash in manifest | Empty human hands (shared in positive backgrounds + negatives) |
| `beans_{train,val,test}.zip` | `AI-Lab-Makerere/beans` | MIT | `17.7M / 143.8M / 18.5M` B | `ca67b15d...` / `284fe845...` / `90b7aa1c...` | Natural plant leaves (`non_rice`, official splits) |
| `cc0_textures_1k.parquet` | `dream-textures/textures-color-1k` | CC0-1.0 | `58,351,352` B (`1,426` tex) | `a42fa73e3fa8bff4ce2051edb92d85f847e05edd46572f9711c6cb40be9fc951` | Split-isolated surface textures (wood, stone, sand, gravel, fabric, tile, metal, marble, floor, dirt) |
| `ceramic/` | `JayLL13/ceramic-pattern-dataset` | CC BY 4.0 | `120` PNGs sampled | Per-image hash in manifest | Ceramic patterns (shared in positive backgrounds + negatives) |

### C. Duplicate Mirror & Additional Open-License Findings
- **Duplicate Mirror Flagged (NOT independent data):** `InriaXagriscienceFM/rice_grain_varieties_classification` (`cc0-1.0`, `75,000` images across the exact 5 Köklü classes) is almost certainly a mirror of Köklü et al. (2021) — do not mix with `nateraw/rice-image-dataset` without full decoded SHA-256 deduplication.
- **Additional Open Unknown Rice Pools Discovered (not yet downloaded):** `Project-AgML/rice_variety_classification_bangladesh` (`cc-by-4.0`, 38 cultivars) and `Project-AgML/rice_grain_variety_classification` (`cc-by-4.0`, 20 cultivars; exclude `Bashmoti` to avoid confusion with `Basmati`).
- **Still Missing Clean Open-License Image Categories (Manual Field Capture Required):**
  1. Single-grain **barley** / **oats** (no clean non-restricted single-grain image set found on HF/Zenodo).
  2. Real **empty bowls and plates** (household dishware; HF hits were robot-arm video sets, not clean still photos).
  3. **Consented human faces** (excluded until explicit consent collection).
  4. **Genuine smartphone field photos** of all 5 supported rice varieties with human-annotated binary masks.

## 2. Staged Manifests & Strict Separation

| Manifest | Manifest SHA-256 | Scope Flag | Human Masks | Synthetic BG | Images (`train / val / test`) | `background_shortcut_warning` | `ready_for_field_evaluation` |
|---|---|---|---|---|---:|---|---|
| `controlled_bench_v3/manifest.csv` | `40fe7ad262474b5e...` | `controlled_domain_auxiliary_only` | `false` | `false` | `2,520` (`1,550 / 490 / 480`) | **`true`** (`gap = 109.29`) | **`false`** |
| `bg_corrected_bench_v3/manifest.csv` | `ca0fcb9c62175e32...` | `bg_corrected_synthetic_auxiliary_only` | `false` | `true` | `1,350` (`640 / 330 / 380`) | `false` (`gap = 24.64`) | **`false`** (synthetic + dHash collisions) |

- `intake.py` was **strictly NOT used** to stamp automated Otsu masks or synthetic composites as `reviewed=yes`. Genuine field data goes solely through `machine-learning/data/field_raw/ → intake.py → machine-learning/data/field_v1/`.
- `ricelens_v3_train.ipynb` enforces `BENCHMARK_MODE == 'field'` refusal if `benchmark_report.json` reports `synthetic_background_composited: true` or `human_annotated_masks: false`.

## 3. Failed Acceptance Gates & Remaining Blockers

From the latest measured CPU auxiliary run (`ffc2d1b`, 4 epochs on `bg_corrected_bench_v3`, failed closed as required):
- `FAR = 0.450 > 0.050` (**FAIL**)
- `FRR = 0.143 > 0.100` (**FAIL**)
- `unknown_correct_rej = 0.483 < 0.500` (**FAIL**)
- `known_acc = 0.213 < 0.500` (**FAIL**)
- `coverage = 0.340 < 0.500` (**FAIL**)

**Remaining manual/external steps before GPU training & any release decision:**
1. Replace the corrupt Google Drive copy of Zafar (`10.17632/jcgmmpbv6g.1`, local SHA-256 `03ce559b...` vs expected `c85e586c...`, `28` bad-CRC/header entries) with a fresh browser download verified to match `c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c`, then run `import_mendeley_manual.py --source zafar-trays`. (`sethy-milled` is already verified and staged, though only `115` unique `>= 96 px` non-Köklü images exist.)
2. Collect and manually annotate smartphone field photos following `SMARTPHONE_FIELD_CHECKLIST.md` (`field_raw/` → `intake.py` → `check_field_readiness.py`).
3. Run `ricelens_v3_train.ipynb` on a free GPU runtime (Colab T4 or Kaggle P100/T4) with full epochs and checkpoint recovery, verifying all six joint gates and all four outcome states (`known_rice`, `unknown_rice`, `non_rice`, `low_confidence`).
4. Verify `MobileNetV3Small` TF.js conversion in an isolated `tensorflowjs_converter` environment and test WebGL/WASM browser latency before considering any deployment.
