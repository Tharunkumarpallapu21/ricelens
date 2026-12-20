# RiceLens

Client-side agricultural computer vision platform for real-time camera and photograph rice cultivar identification, executed **100% locally in the browser** via **TensorFlow.js** inside a dedicated **Web Worker** (`OffscreenCanvas`, WebGL with automatic CPU fallback) and **IndexedDB** persistence.

Zero paid APIs, zero cloud GPU servers, and zero image uploads to external servers.

---

## Architecture Overview

```text
Input (Live Camera / Photo)
  └─▶ Gate 1: Image Quality & Suitability Screening (src/utils/imageQuality.ts)
        └─▶ Gate 2: Web Worker OffscreenCanvas 96×96 → Stage 1 Rice-Presence Detector
              ├─ score < 0.65 ──▶ Outcome: no_rice_detected
              └─ score ≥ 0.65 ──▶ Stage 2 87-Class CNN + Temperature Scaling (T = 0.6229)
                                    └─▶ 256-D Embedding Cosine Similarity vs. Class Centroids
                                          ├─ maxSim < 0.8243 ──▶ Outcome: unknown_variety
                                          ├─ high entropy/low margin ──▶ Outcome: uncertain
                                          └─ confident match ──▶ Outcome: identified (+ Grad-CAM)
```

### Key Production Engineering Modules
- **Off-Main-Thread Worker Inference:** [src/workers/inference.worker.ts](src/workers/inference.worker.ts), [src/inference/workerClient.ts](src/inference/workerClient.ts), and [src/inference/modelService.ts](src/inference/modelService.ts) transfer `ImageBitmap` objects zero-copy and fall back automatically from WebGL to CPU.
- **5 Recognition Outcomes:** `identified`, `uncertain`, `unknown_variety`, `no_rice_detected`, and `unsuitable_image`.
- **Resilient Lazy Routes & Error Boundary:** [src/components/InferenceErrorBoundary.tsx](src/components/InferenceErrorBoundary.tsx) wraps `LiveCameraPage` and `InspectPage` with WCAG AA `role="alert"` recovery UI; secondary routes load lazily with `React.lazy` + `Suspense` skeletons.
- **Offline PWA Model Caching:** Configured via `vite-plugin-pwa` in [vite.config.ts](vite.config.ts) using a Workbox `CacheFirst` policy (`ricelens-tfjs-models-v2`, 30-day TTL) for `/models/*`.
- **Privacy-First Telemetry & Safe Exports:** [src/utils/telemetry.ts](src/utils/telemetry.ts) buffers up to 100 anonymous inference timings/outcomes in `localStorage`; [src/utils/exportReport.ts](src/utils/exportReport.ts) exports formula-injection-protected CSV lab reports.
- **Dynamic Varieties Sync:** [src/pages/VarietiesPage.tsx](src/pages/VarietiesPage.tsx) and [src/utils/varieties.ts](src/utils/varieties.ts) dynamically read all **87 supported cultivars** from `public/models/metadata.json`.

---

## Model Card & Measured Evaluation

### Dataset Consolidation (`machine-learning/data/consolidate_rice_universe.py`)
Consolidated from 9 open-access rice grain repositories (`CC-BY-4.0` / `CC0` / academic research) plus `zh-plus/tiny-imagenet` (200 real non-rice object/human/food/scene classes) with SHA-256 deduplication and zero-leakage stratified 70/15/15 splits:
- **Supported Rice Varieties:** **87 classes** (`>= 30` unique samples per class; 7 rare classes `< 30` excluded)
- **Classifier Splits (`96×96×3`):** `13,234` train / `2,836` val / `2,837` test
- **Detector Splits (`96×96×3`):** `10,900` train / `1,800` val / `1,800` test
- **Held-Out OOD Rice (`Unknown`):** `71` samples from `Project-AgML/Basmati_rice_seed_varitey_classification`

### Measured Held-Out Test Metrics (`public/research/evaluation.json`)
| Component | Asset Size | Metric | Measured Result |
|---|---:|---|---:|
| **Stage 1: Rice-Presence Detector** | `0.34 MB` | Test Accuracy (`n = 1,800`, `th = 0.65`) | **99.17%** |
| Stage 1 Detector | — | False Acceptance Rate (FAR) | **1.33%** |
| Stage 1 Detector | — | False Rejection Rate (FRR) | **0.33%** |
| **Stage 2: 87-Class Classifier** | `1.16 MB` | Top-1 Accuracy (`n = 2,837`) | **57.46%** |
| Stage 2 Classifier (`290,503` params) | — | Top-5 Accuracy | **91.36%** |
| Stage 2 Classifier | — | Macro F1-Score | **55.26%** |
| Open-Set OOD Gating (`cos >= 0.8243`) | — | In-Distribution Acceptance | **94.89%** |
| Open-Set OOD Gating | — | Held-Out `Unknown` Rice Rejection | **36.6%** (`26/71`) |

### Documented Limitations
1. **Unverified Indian Cultivars Excluded:** Requested cultivars without publicly accessible, unauthenticated grain-image datasets (`Sona Masoori`, `Ponni`, `Samba Mahsuri`, `IR64`, `Nellore Samba`, `Seeraga Samba`, `Gobindobhog`, `Palakkadan Matta`, `Jeerakasala`, `Kala Namak`, `Navara`, `Chak Hao`, `Telangana Sona`) are **not** included or fabricated.
2. **Fine-Grained Cultivar Overlap:** Visually similar milled/husked cultivars at `96×96` resolution exhibit class overlap (Top-1 `57.46%` vs. Top-5 `91.36%`), and unseen rice varieties visually close to trained Basmati cultivars can pass the `0.8243` cosine centroid threshold (`36.6%` OOD rejection on held-out `Unknown` rice).
3. **Single-Image Scope:** Models perform image-level cultivar classification only; they do not perform multi-grain counting, purity percentage grading, or moisture/chemical analysis.

---

## Development, Security & CI/CD Commands

```bash
# Install dependencies
npm ci

# Development server
npm run dev

# Typecheck & unit tests
npx tsc --noEmit
npx vitest run

# Production build (generates dist/ + Workbox service worker)
npm run build

# Local preview (http://127.0.0.1:4173)
npm run preview

# Playwright E2E smoke suite (desktop 1440x900 + mobile 390x844)
npx playwright test
```

Hosting configurations with strict CSP (`'wasm-unsafe-eval'` + `blob:` worker support), `Permissions-Policy: camera=(self)`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and immutable `/models/*` caching are provided in [netlify.toml](netlify.toml) and [vercel.json](vercel.json). Automated CI runs via [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## Documentation Suite
- [System Architecture](ARCHITECTURE.md)
- [Model Card (`ricelens-v2.0.0`)](MODEL_CARD.md)
- [Research Validation & Figures](RESEARCH_VALIDATION.md)
- [Test & WCAG 2.1 AA Report](TEST_REPORT.md)
- [Performance Report](PERFORMANCE_REPORT.md)
- [Security & Privacy Report](SECURITY_REPORT.md)
- [Deployment Guide](DEPLOYMENT.md)
