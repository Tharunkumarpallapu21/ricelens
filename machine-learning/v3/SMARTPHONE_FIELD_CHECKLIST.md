# Smartphone Field Collection Checklist — RiceLens v3

> **Strict Separation Rule:** Store genuine smartphone field photographs under `machine-learning/data/field_raw/` (staged into `machine-learning/data/field_v1/` via `intake.py`). **Never** mix synthetic background-composited images (`bg_corrected_bench_v3`) or controlled lab archives (`controlled_bench_v3`) into the independent `val` or `test` field manifests.

## 1. Before Capturing — Split & Specimen Assignment
- [ ] Verify exact cultivar identity with packaging, supplier invoice, or lab record (keep receipt outside Git).
- [ ] Confirm target scope stays strictly at **five supported classes**: `Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`.
- [ ] Assign each **physical rice lot**, **capture session**, and **smartphone device** to **one split only** (`train`, `val`, or `test`). Never split burst photos of the same lot across splits.
- [ ] Collect **verified out-of-scope rice cultivars** (`label = unknown`, mandatory `unknown_variety` name) using **different cultivar identities** in `val` vs `test` (e.g., `Sona Masoori` / `Jhili` in `val`, `Matta` / `Ponni` in `test`).
- [ ] Obtain documented consent before capturing any person's **hands** or **face**. Strip GPS EXIF metadata prior to sharing.

## 2. Capture Matrix (Check Off Every Cell Per Split)

| Scenario | Single Grain (`1–3` kernels) | Loose Cluster (`10–50` kernels) | Dense Pile / Bulk | Matched Empty Negative (`non_rice`) |
|---|---:|---:|---:|---:|
| Dark matte surface (black cloth/slate/mat) | [ ] | [ ] | [ ] | [ ] |
| Wooden table / countertop | [ ] | [ ] | [ ] | [ ] |
| White / patterned ceramic plate | [ ] | [ ] | [ ] | [ ] |
| Stainless-steel / ceramic / plastic bowl | [ ] | [ ] | [ ] | [ ] |
| Cupped / open human hand (consented) | [ ] | [ ] | [ ] | [ ] |
| Kitchen tile / stone / marble / floor | [ ] | [ ] | [ ] | [ ] |

### Lighting & Camera Variation (Per Physical Lot)
- [ ] Daylight near window (no direct flash)
- [ ] Warm indoor LED / overhead ceiling light
- [ ] Partial hand or phone shadow crossing the grains
- [ ] Dim indoor evening light (test `low_confidence` rejection boundary)
- [ ] Overhead (`90°`) + tilted (`45°`) camera angles
- [ ] Close-up macro (`10–15 cm`), normal (`20–30 cm`), and distant (`40–60 cm`) framing

## 3. Hard-Negative Checklist (`label = non_rice`, zero rice foreground)
- [ ] Empty hands (open palm, cupped palm, varied skin tones, consented)
- [ ] Consented human faces / neutral portraits (zero rice)
- [ ] Empty plates, bowls, spoons, cups (stainless, ceramic, glass, plastic)
- [ ] **Barley grains**, **wheat**, **oats**, **millets** (cereal look-alikes)
- [ ] **Lentils**, **chickpeas**, **peas**, **beans**, **soybeans**, **sesame**, **coffee beans**
- [ ] Stones, pebbles, sand, gravel, salt, sugar, flour, sawdust
- [ ] Plain tables, floors, cloths, paper, countertops, household objects

## 4. Minimum Quality & Target Counts

| Split | Known Rice (`5` classes) | Unknown Rice (`unknown`, disjoint cultivars) | Hard Negatives (`non_rice`) |
|---|---:|---:|---:|
| Pilot `train` | `30` / class (`150`) | `0` (optional auxiliary only) | `150` matched |
| Pilot `val` | `30` / class (`150`) | `60` (`>= 2` cultivars) | `150` matched |
| Pilot `test` | `30` / class (`150`) | `60` (`>= 2` disjoint cultivars) | `150` matched |
| Full `train` | `150+` / class (`750+`) | `0` | `350+` matched |
| Full `val` | `100+` / class (`500+`) | `150+` (`>= 3` cultivars) | `350+` matched |
| Full `test` | `100+` / class (`500+`) | `150+` (`>= 3` disjoint cultivars) | `350+` matched |

Quality gates before annotating:
- [ ] Short edge `>= 96 px` (`>= 480 px` recommended).
- [ ] No UI screenshots, overlaid predictions, or duplicate burst frames.
- [ ] Sharp focus (flag severe blur frames separately to evaluate `low_confidence` gating).

## 5. Annotation, Intake & Readiness Verification
- [ ] Annotate rice pixels as `255` and everything else as `0` using `annotate.html`, CVAT, or Label Studio (`non_rice` = `empty` mask).
- [ ] Populate `machine-learning/data/field_raw/intake.csv` from `intake.template.csv` with real `lot_id`, `session_id`, `device_id`, `source`, `license`, and `reviewed=yes` **only after manual review**.
- [ ] Run `intake.py`:
  ```bash
  python machine-learning/v3/intake.py \
    --source-root machine-learning/data/field_raw \
    --sheet machine-learning/data/field_raw/intake.csv \
    --out machine-learning/data/field_v1
  ```
- [ ] Run `check_field_readiness.py` and confirm `background_shortcut_warning: false` and `cross_split_near_duplicates_sampled: 0`:
  ```bash
  python machine-learning/v3/check_field_readiness.py \
    --root machine-learning/data/field_v1 \
    --manifest machine-learning/data/field_v1/manifest.csv \
    --out machine-learning/artifacts/field_v1_readiness.json
  ```
