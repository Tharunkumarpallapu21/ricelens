# RiceLens v3 — Auxiliary Controlled-Domain Execution Report

Date: 2026-12-22
Branch: `feat/ricelens-v3-field-recognition` (PR #2)
Scope: **Auxiliary controlled-domain pipeline validation only — NOT smartphone field evidence.** Production weights in `public/models/` and the frontend remain untouched.

## 1. Environment & Compute Limits

| Resource | Measured Value |
|---|---|
| CPU | 4 vCPU, Intel(R) Xeon(R) @ 2.00 GHz (no GPU / CUDA) |
| RAM | 15 GiB (`8 GiB` swap) |
| Disk | 98 GiB root (`85 GiB` available) |
| Python | `3.12.16` (venv with `tensorflow==2.19.1`, `keras==3.9.2`, `numpy==1.26.4`, `scikit-learn==1.6.1`, `opencv-python-headless==4.11.0.86`, `Pillow==11.3.0`) |
| Node.js | `v22.23.5` (`@tensorflow/tfjs@4.22.0`) |
| Command Timeout | `600 s` (`10 min`) max task wait |
| Measured Segmenter CPU Speed | `~1.3 s/step` (`batch=16`, `192×192×3`); `~139–148 s/epoch` on `1,550` train images |

## 2. Dataset Acquisition & Verification

| Dataset | License | Status | Notes |
|---|---|---|---|
| Zafar et al., `10.17632/jcgmmpbv6g.1` | CC BY 4.0 | **Blocked (file download)** | Public metadata API (`HTTP 200`) verified `Rice Grain Dataset.zip` (`1,360,552,792` B, SHA-256 `c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c`). Publisher describes 407 tray images + 3 unspecified cropped classes. `file_downloaded` endpoint returned `HTTP 403` (`cf-mitigated: challenge`, Cloudflare anti-bot gate). Not bypassed. |
| P. Sethy, `10.17632/c5y6gjwdzh.1` | CC BY 4.0 | **Blocked (file download)** | Public metadata API (`HTTP 200`) verified **`Milled Rice Dataset.7z`** (`159,586,235` B, **7-Zip `.7z`, not `.zip`**, SHA-256 `5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5`). `file_downloaded` endpoint returned `HTTP 403` (`cf-mitigated: challenge`). Not bypassed. |
| Köklü et al. (2021) via HF `nateraw/rice-image-dataset` | Verify original terms (HF tagged `cc0-1.0`) | **Acquired & staged via `acquire.py`** | `rice-image-dataset.zip` (`230,059,472` B, SHA-256 `560b0934c38675b241e871c13032aa44871cf122c62dc51f349c741a677ed14d`), `75,000` `250×250` RGB images (`15,000`/class), uniform black background (`border_mean ≈ 0.5`). |
| `darrayes/Kashmiri-Rice-Seeds` | CC BY 4.0 | **Sampled (`500` PNGs)** | `5` non-target cultivars (`100`/cultivar), uniform gray background (`border_mean ≈ 87–103`). Disjoint cultivar splits: `val` = `{Jehlum, Mushkibudji, SR-1}`, `test` = `{SR-2, SR-4}`. |
| `Project-AgML/wheat_seed_variety_classification` | CC BY 4.0 | **Acquired** | `1,124` `256×256` RGB wheat seeds; disjoint variety splits: `train` = `Akbar-19`, `val` = `Dilkash-20`, `test` = `Urooj-22`. |
| `AI-Lab-Makerere/beans` | MIT | **Acquired** | Official `train` (`1,034`), `val` (`133`), `test` (`128`) leaf ZIPs as natural `non_rice` negatives. |

`prepare_controlled_benchmark.py` built `2,520` validated image/mask pairs (`7` duplicate decoded images caught and skipped; zero cross-split group/cultivar leakage; Otsu-derived masks for positive rice, NOT human-annotated masks). `intake.py` was intentionally not used to stamp automated Otsu masks as `reviewed=yes`.

## 3. Pipeline Bugs Discovered & Fixed

1. **`dataset.under()` `TypeError` on `str` roots:** `train.py` passed `argparse` string `a.root` to `load_split()` → `load_pair()` → `under()`, crashing with `TypeError: unsupported operand type(s) for /: 'str' and 'str'`. Fixed in `dataset.py` with `root = Path(root)` and covered by `test_under_accepts_str_root`.
2. **Unpinned `keras` crash against `numpy==1.26.4`:** `pip`/`uv` resolved `keras==3.16.0`, which crashed in `seg.save()` with `ValueError: NoneType copy mode not allowed`. Fixed by pinning `keras==3.9.2` in `requirements.txt` and verified `.keras` + `SavedModel` export succeed.
3. **`.7z` detection in `acquire.py`:** Sethy's official archive is `.7z`, not `.zip`. Added `koklu-2021` to `SOURCES` and explicit `.7z` magic-byte detection with extraction guidance (covered by `test_archive_7z_message`).
4. **Calibration blind spot in `decisions.py` (documented, not yet changed):** `calibrate()` constrains `detector_FAR <= 0.05` and `unknown_false_identification <= 0.10`, but does **not** constrain `detector_FRR` or `unknown_correct_rejection`. When the Stage-1 segmenter drops every out-of-scope rice grain as `non_rice`, `unknown_false_identification` trivially equals `0.0` even though `unknown_correct_rejection` is also `0.0`.

## 4. Training & Evaluation Results (Controlled-Domain Auxiliary Only)

### Full-size run (interrupted by 600 s timeout)
`1,550` train / `490` val / `480` test, `--epochs 8`:
- Epoch 1: `train_loss 0.5789`, `val_loss 2.1492` (`148 s`)
- Epoch 2: `train_loss 0.3541`, `val_loss 3.9556` (`142 s`)
- Epoch 3: `train_loss 0.1634`, `val_loss 2.5255` (`139 s`)
Timed out at epoch 5 step `92/97`. Immediate divergence of `val_loss` confirms the segmenter exploited the black-vs-gray background shortcut.

### Completed comparison run (`manifest_fast.csv`, `epochs=4`, seed `42`)
Splits: `train=550` (`80×5` Koklu + `150` non-rice), `val=245` (`30×5` Koklu + `45` Kashmiri unknown + `50` non-rice), `test=480` (`60×5` Koklu + `80` Kashmiri unknown + `100` non-rice).

Validation segmentation: `pixel_iou = 0.6351`, `pixel_dice = 0.7768`.
Segmenter loss: train `[0.9790, 0.1928, 0.3300, 0.1159]` vs val `[1.4273, 3.1291, 3.0155, 3.3771]`.

| Candidate (Val) | Area Thr | Conf Thr | Known End-to-End Acc | Known Coverage | Known Selective Acc | Detector FAR | Detector FRR | Unknown False ID | Unknown Correct Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | `0.0533` | `0.50` | `8.67%` (`13/150`) | `12.67%` (`19/150`) | `68.42%` (`13/19`) | `0.0%` (`0/50`) | `23.08%` (`45/195`) | `0.0%` (`0/45`) | `0.0%` (`0/45`) |
| **MobileNetV3Small** (selected) | `0.0533` | `0.50` | `84.00%` (`126/150`) | `84.00%` (`126/150`) | `100.00%` (`126/126`) | `0.0%` (`0/50`) | `23.08%` (`45/195`) | `0.0%` (`0/45`) | `0.0%` (`0/45`) |

Held-out test set (`N = 480`, selected model: `mobilenet`, `status: candidate_only_not_approved_for_deployment`):
- Segmentation: `pixel_iou = 0.6536`, `pixel_dice = 0.7905`
- Detector FAR: `1.00%` (`1/100`)
- Detector FRR: **`21.05%` (`80/380`)** — **all `80/80` Kashmiri unknown rice images dropped as `non_rice`**
- Unknown false identification: `0.00%` (`0/80`) — **spurious; caused by Stage-1 FRR, NOT classifier open-set rejection**
- Unknown correct rejection: **`0.00%` (`0/80`)**
- Non-rice false identification: `0.00%` (`0/100`)
- Known end-to-end accuracy: `81.00%` (`243/300`)
- Known coverage: `86.00%` (`258/300`)
- Known selective accuracy: `94.19%` (`243/258`)
- Per-class F1: `Arborio 0.8624`, `Basmati 0.8947`, `Ipsala 0.8491`, `Jasmine 0.7547`, `Karacadag 0.9756`, `unknown 0.0000`, `non_rice 0.7097`
- Python CPU latency: `18.72 ms/image` (batched segmenter), `150.60 ms/input` (single-image MobileNetV3Small)

Confusion matrix (`rows = true`, `cols = [Arborio, Basmati, Ipsala, Jasmine, Karacadag, unknown, non_rice]`):
```text
Arborio   : [47,  0,  0,  0,  3, 10,  0]
Basmati   : [ 0, 51,  0,  6,  0,  3,  0]
Ipsala    : [ 2,  0, 45,  0,  0, 13,  0]
Jasmine   : [ 0,  3,  1, 40,  0, 16,  0]
Karacadag : [ 0,  0,  0,  0, 60,  0,  0]
unknown   : [ 0,  0,  0,  0,  0,  0, 80]
non_rice  : [ 0,  0,  0,  0,  0,  1, 99]
```

**Critical interpretation:** Do **NOT** deploy this candidate. The model learned the black-background shortcut separating Koklu rice from gray/natural-background images, causing `100%` of out-of-scope rice cultivars (`80/80`) to be misclassified as `non_rice` at Stage 1. Genuine background-diverse segmentation annotations (e.g., Zafar trays + human-annotated smartphone field photos of hands/bowls/plates + matched empty backgrounds) and a `detector_FRR` / `unknown_correct_rejection` constraint in `calibrate()` are required before any release candidate.

## 5. TF.js Conversion & Node.js Parity Verification

Exported freshly constructed v3 Functional graphs (`export_tfjs_v3.py`, Keras `3.9.2` → TF.js LayersModel, `public/` write guard enforced) and verified against `@tensorflow/tfjs@4.22.0` (`cpu` backend) via `verify_tfjs_parity.mjs` on `[3, 192, 192, 3]` deterministic fixtures:

| Model | Shard Size | Layers | Mean Abs Diff | Max Abs Diff | NaNs | Tolerance | Passed | Node CPU Batch-3 ms |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `field_segmenter` (U-Net) | `279,108 B` | 15 | `1.48e-8` | `1.19e-7` | 0 | `1e-4` | **PASS** | `13,066.08 ms` |
| `field_classifier_cnn` | `212,564 B` | 10 | `1.99e-9` | `1.49e-8` | 0 | `1e-4` | **PASS** | `3,703.37 ms` |

`MobileNetV3Small` graph export requires `tensorflowjs_converter` in an isolated environment and remains unverified. Browser WebGL/WASM latency and live-camera parity remain gated by real field-validated candidate weights.

---

## 6. Background Bias Correction, Joint Calibration & Expanded Negatives (Post-`5d93ede`)

### A. Side-by-Side Comparison vs Commit `5d93ede`

| Metric | Commit `5d93ede` (Black-bg Koklu) | Background-Corrected (Split-Isolated CC0/Hand/Ceramic) | Change |
|---|---:|---:|---|
| Border brightness gap (known vs unknown vs non-rice) | `109.70` (`WARNING: true`) | **`24.64`** (`WARNING: false`) | **-77.5%** |
| Linear probe `full` accuracy (test) | `99.00%` | `76.00%` | `-23.00 pp` |
| Linear probe `foreground_only` accuracy (test) | `98.67%` | **`90.50%`** | `-8.17 pp` |
| Linear probe `background_only` accuracy (test) | **`93.33%`** | **`50.00%`** | **`-43.33 pp`** |
| Probe `foreground - background` gap | `+5.33 pp` | **`+40.50 pp`** | **`+35.17 pp` (7.6×)** |
| Segmenter `val_loss` trajectory (4 epochs) | `1.427 → 3.129 → 3.016 → 3.377` (diverging) | `1.241 → 1.292 → 1.287 → 1.222` (stable) | No collapse |
| Segmenter val `pixel_iou` / `pixel_dice` (4 CPU epochs) | `0.6351` / `0.7768` | `0.3236` / `0.4890` | Harder task; undertrained at 4 CPU epochs |
| Unknown rice dropped as `non_rice` (val) | `100.0%` (`45/45`) | **`43.3%`** | **`-56.7 pp`** |
| Unknown rice correctly rejected as `unknown` (val) | `0.0%` (`0/45`) | **`48.3%`** | **`+48.3 pp`** |
| Detector FAR / FRR (closest val operating point) | `0.0%` / `23.1%` | `45.0%` / `14.3%` | Segmenter needs GPU epochs + field masks |
| Known end-to-end acc / coverage (closest val point) | `84.0%` / `84.0%` (shortcutted) | `21.3%` / `34.0%` | Undertrained 4-epoch CPU noisy masks |
| Joint `calibrate()` gate decision | **False pass** (missing FRR/unknown_rej gates) | **Fail closed (`RuntimeError`)** | Fixed blind spot |

> **Why `background_only` stayed at `50%` (vs `20%` random chance):** Filling the masked grain hole with the border mean color removes texture and color, yet preserves the kernel silhouette shape (e.g., wide `Ipsala` vs slender `Basmati`). Residual shape cues reflect morphology rather than pure background brightness.

### B. Expanded Licensed Hard-Negative Suite (`prepare_bg_corrected_benchmark.py`)
`1,350` total validated images (`640` train / `330` val / `380` test), **zero background hash overlap across splits** (`215` / `100` / `100` shared pools):
- Wheat cereal grains (`Project-AgML/wheat_seed_variety_classification`, CC BY 4.0 — disjoint varieties `Akbar-19` / `Dilkash-20` / `Urooj-22`)
- Pea seeds / pulses (`Project-AgML/pea_seed_viability_classification`, CC BY 4.0 — official train vs independent test)
- Coffee beans (`SamruddhK/coffee-bean-grading-dataset`, MIT)
- Empty human hands (`Xuban/rock-paper-scissors-room`, CC BY 4.0 — shared in both positive rice backgrounds and negative frames)
- Bean leaves (`AI-Lab-Makerere/beans`, MIT — official splits)
- Empty stone/sand/gravel/wood/fabric/tile/metal/marble/floor/concrete (`dream-textures/textures-color-1k`, CC0-1.0; `1` undecodable entry skipped) + ceramic patterns (`JayLL13/ceramic-pattern-dataset`, CC BY 4.0)

Explicitly **missing open-license categories** (reserved for consented field collection): barley grains, real empty bowls/plates, and consented human faces.

### C. Note on `check_field_readiness.py` Near-Duplicate Flag
`cross_split_near_duplicates_sampled = 50` was triggered by 64-bit `dHash` collisions on low-frequency uniform regions/textures, even though exact SHA-256 content hashes across splits and background pools are strictly zero. Near-duplicate review remains a manual audit step for real field photos.

### D. New Artifacts & Free-GPU Notebook
- `augment.py`: foreground-preserving background compositing + `split_background_pool()` + `mask_out_foreground()` / `mask_out_background()`
- `diagnose_background_bias.py`: `full` / `foreground_only` / `background_only` MobileNetV3Small linear probe
- `decisions.py`: 4 canonical decision states (`known_rice`, `unknown_rice`, `non_rice`, `low_confidence`), joint 6-constraint fail-closed `calibrate()`
- `FIELD_ANNOTATION_GUIDE.md` & `check_field_readiness.py`: field protocol, quality flags, shortcut audit, dHash check
- `ricelens_v3_train.ipynb`: free-GPU Colab/Kaggle notebook (valid nbformat v4 JSON + AST verified; **GPU training has NOT been executed yet**)
- `test_pipeline.py`: `15/15` unit & regression tests passing

