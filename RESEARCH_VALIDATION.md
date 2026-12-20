# RiceLens — IEEE Research Validation & Experimental Evidence

## 1. Dataset Consolidation & Zero-Leakage Splits
Source: `public/research/evaluation.json` (`generatedAt: 2026-12-20T12:13:25.673Z`, `modelVersion: ricelens-v2.0.0`).
- **Supported Rice Cultivars:** **87 classes** consolidated from 9 open-access rice grain repositories (`CC-BY-4.0` / academic research, including the 5 flagship Koklu et al., 2021 cultivars `Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag` and 82 additional cultivars).
- **Classifier Splits (`96×96×3` RGB):** `13,234` train / `2,836` validation / `2,837` held-out test (`18,907` total in-distribution images).
- **Stage 1 Detector Splits:** `1,800` held-out test samples (`900` rice / `900` non-rice from `zh-plus/tiny-imagenet`).
- **Excluded Rare Classes (`< 30` samples):** `7` varieties (`Bac Thinh`: 18, `Basmati 370`: 25, `CSR 30`: 24, `Gao Campuchia`: 14, `Pusa Basmati 1509`: 25, `Pusa Basmati 6 (PB6)`: 25, `Tam Thom`: 17) — held out as `71` `unknownRiceHeldOut` OOD test samples.

![Dataset Splits and OOD Counts](docs/figures/dataset_splits.png)

## 2. Training Configuration & Reproducibility
- **Architecture:** `ricelens_two_stage_cnn_v2` (`290,503` classifier parameters, `embeddingLayerName: "embedding"`, `lastConvLayerName: "last_conv"`).
- **Training Schedule (`15` epochs):** Initial LR `0.0015` (epochs `1–7`), `0.0007` (epochs `8–11`), `0.0003` (epochs `12–15`).
  - Epoch 1: train loss `4.13965`, val loss `3.57209`, train acc `2.94%`, val acc `6.10%`.
  - Epoch 15: train loss `1.57604`, val loss `1.30360`, train acc `44.94%`, val acc `57.05%`.
- **Reproducibility:** Seed `42`, runtime `TF.js 4.22.0 (webgl)`
  - Detector SHA-256: `bc950f0c6fd8237f181928e9f0d11df837ad4623a6d8a47dc32dbe226d00abfe`
  - Classifier SHA-256: `3fa8f02e8b7ae9fffd11c4f5738893c050ad1b0177dd3657309313dc3a85ddf2`

![Training and Validation Curves](docs/figures/training_curves.png)

## 3. Experimental Evaluation (Held-Out Test Sets)

### Stage 1: Rice-Presence Detector (`N = 1,800`, threshold `0.65`)
- **Accuracy:** **99.17%** (`0.99167`)
- **False Acceptance Rate (FAR):** **1.33%** (`0.01333`)
- **False Rejection Rate (FRR):** **0.33%** (`0.00333`)

![Detector Confusion and Gate Rates](docs/figures/detector_confusion_metrics.png)

### Stage 2: 87-Class Classifier & Open-Set OOD Gate (`N = 2,837`, OOD `N = 71`)
- **Top-1 Accuracy:** **57.46%** (`0.57455`)
- **Top-5 Accuracy:** **91.36%** (`0.91364`)
- **Macro Precision / Recall / F1:** **57.10%** / **57.80%** / **55.26%**
- **Weighted F1:** **54.88%** (`0.54881`)
- **In-Distribution Retention (`cos >= 0.8243`):** **94.89%** (`0.94889`)
- **Unknown Rice OOD Rejection (`N = 71`):** **36.62%** (`0.3662`, `26/71`)
- **Mean Inference Latency:** **35.47 ms**

![Classifier Overview Metrics](docs/figures/classifier_overview.png)
![Top-10 and Bottom-10 Cultivar F1](docs/figures/top_bottom_f1.png)

## 4. Actual RiceLens Interface Screenshots
- Homepage Storytelling: [ui_home_desktop.png](docs/figures/ui_home_desktop.png)
- Upload Inspection (`Basmati` + Top-5 Chart + Reference Specimen): [ui_inspect_basmati.png](docs/figures/ui_inspect_basmati.png)
- Dynamic 87-Cultivar Exhibition: [ui_varieties_desktop.png](docs/figures/ui_varieties_desktop.png)

## 5. Documented Limitations & Disclosure
1. **No Fabricated Claims:** Requested cultivars without unauthenticated open-access grain datasets (`Sona Masoori`, `Ponni`, `Samba Mahsuri`, `IR64`, etc.) are excluded rather than fabricated.
2. **Fine-Grained Confusion:** At `96×96` RGB, visually similar cultivars exhibit substantial Top-1 overlap (`57.46%` Top-1 vs. `91.36%` Top-5), and unseen rice varieties close to Basmati centroids achieve `36.62%` OOD rejection.
3. **Research Readiness Note:** All metrics above are measured directly from `public/research/evaluation.json`; IEEE publication readiness requires independent peer review.
