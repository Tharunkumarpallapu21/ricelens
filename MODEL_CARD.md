# RiceLens — Model Card (`ricelens-v2.0.0`)

## Model Summary
- **Model Version:** `ricelens-v2.0.0` (`ricelens_two_stage_cnn_v2`)
- **Framework:** TensorFlow.js `4.22.0` (`webgl` with automatic `cpu` worker fallback)
- **Input Specification:** `[96, 96, 3]` RGB, scaled `[0, 1]` (`divisor: 255`)
- **Supported Classes:** **87 rice cultivars** dynamically synced via `public/models/metadata.json` (including the 5 flagship Koklu et al. cultivars `Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag` alongside 82 additional open-access cultivars).
- **Classifier Parameter Count:** `290,503` parameters (`embeddingLayerName: "embedding"`, `lastConvLayerName: "last_conv"`)
- **Artifact Sizes:** Detector `0.34 MB`, Classifier `1.16 MB`
- **Reproducibility:** Seed `42`
  - Detector weights SHA-256: `bc950f0c6fd8237f181928e9f0d11df837ad4623a6d8a47dc32dbe226d00abfe`
  - Classifier weights SHA-256: `3fa8f02e8b7ae9fffd11c4f5738893c050ad1b0177dd3657309313dc3a85ddf2`

## Calibration & Decision Thresholds (`public/models/metadata.json`)
- **Stage 1 Rice-Presence Threshold:** `0.65`
- **Temperature Scaling (`T`):** `0.622872`
- **256-D Cosine Similarity OOD Threshold:** `0.8243`
- **Confidence / Margin / Normalized Entropy Thresholds:** `0.45` / `0.12` / `0.72`

## Measured Held-Out Test Performance (`public/research/evaluation.json`)
| Component | Test Set | Metric | Measured Value |
|---|---|---|---:|
| Stage 1 Detector | `n = 1,800` (`900` rice / `900` non-rice) | Accuracy | **99.17%** |
| Stage 1 Detector | `n = 1,800` | False Acceptance Rate (FAR) | **1.33%** |
| Stage 1 Detector | `n = 1,800` | False Rejection Rate (FRR) | **0.33%** |
| Stage 2 Classifier | `n = 2,837` (87 classes) | Top-1 Accuracy | **57.46%** (`0.57455`) |
| Stage 2 Classifier | `n = 2,837` | Top-5 Accuracy | **91.36%** (`0.91364`) |
| Stage 2 Classifier | `n = 2,837` | Macro Precision / Recall / F1 | **57.10% / 57.80% / 55.26%** |
| Stage 2 Classifier | `n = 2,837` | Weighted F1 | **54.88%** (`0.54881`) |
| Open-Set OOD Gate | `n = 2,837` in-dist / `n = 71` unknown rice | In-Dist Retention / OOD Rejection | **94.89% / 36.62%** (`26/71`) |
| Runtime Inference | Measured benchmark | Mean Latency | **35.47 ms** |

## Limitations & Failure Modes
1. **Excluded Unverified Cultivars:** Cultivars without unauthenticated open-access grain datasets (e.g., `Sona Masoori`, `Ponni`, `Samba Mahsuri`, `IR64`, `Seeraga Samba`, `Gobindobhog`, `Palakkadan Matta`, `Jeerakasala`, `Kala Namak`, `Navara`, `Chak Hao`, `Telangana Sona`) are not fabricated or included.
2. **Fine-Grained Cultivar Overlap:** At `96×96` RGB resolution, visually similar milled/paddy varieties show Top-1 confusion (e.g., `Amon (Less Fiber)` F1 `0.0%` vs. `Arborio` F1 `97.06%`), while Top-5 accuracy reaches `91.36%`.
3. **Open-Set OOD Ceiling:** Unseen rice varieties visually close to trained Basmati cultivars can exceed the `0.8243` cosine centroid threshold (`36.62%` rejection on held-out `Unknown` rice).
4. **Scope:** Single-image grain classification only; does not perform multi-grain counting, purity grading, or moisture/chemical analysis.
