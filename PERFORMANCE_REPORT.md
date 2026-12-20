# RiceLens — Performance Report

## 1. Live Browser Web Vitals (`http://127.0.0.1:4173/`, Desktop `1440×900`)
Measured via headless Chromium `PerformanceObserver` (`largest-contentful-paint`, `layout-shift`) and Navigation Timing API against `dist/`:

| Route | LCP (ms) | CLS | DOMContentLoaded (ms) | Load Event (ms) | TTFB (ms) |
|---|---:|---:|---:|---:|---:|
| `/` (Homepage) | **968 ms** | `0.1031` | `129 ms` | `130 ms` | `7 ms` |
| `/inspect` | **564 ms** | `0.0005` | `99 ms` | `100 ms` | `5 ms` |
| `/varieties` | **608 ms** | `0.0004` | `100 ms` | `101 ms` | `4 ms` |
| `/history` | **480 ms** | `0.0001` | `97 ms` | `97 ms` | `5 ms` |

### Observations & Limitations
- **LCP:** All routes achieve LCP well below the `2,500 ms` target (`480 ms – 968 ms`).
- **CLS:** `/inspect`, `/varieties`, and `/history` achieve near-zero CLS (`<= 0.0005`). `/` measured `0.1031` (just above `0.10`) due to initial hero video/font layout settling.

## 2. Model Loading & Inference Latency
- **Cold End-to-End First Classification (`/inspect` `basmati-test-1.jpg`):** **`5,789 ms`** (includes Web Worker initialization, `/models/*` fetch, TF.js WebGL shader compilation, and Stage 1 + Stage 2 inference).
- **Mean Evaluation Per-Image Inference Latency (`public/research/evaluation.json`):** **`35.47 ms`** (`TF.js 4.22.0 webgl`).
- **Model Asset Footprint:** Stage 1 detector `0.34 MB` + Stage 2 classifier `1.16 MB` (`1.50 MB` total), cached offline via Workbox `CacheFirst` (`ricelens-tfjs-models-v2`, 30-day TTL).

## 3. Bundle & Code-Splitting Profile (`npm run build`)
- Main entry bundle: `index-*.js` (`456.39 kB`, gzip `160.01 kB`)
- Web Worker bundle: `inference.worker-*.js` (`885.44 kB`)
- Lazy-loaded route chunks: `InspectPage` (`15.82 kB`), `LiveCameraPage` (`12.31 kB`), `HistoryPage` (`10.52 kB`), `VarietiesPage` (`8.05 kB`), `Top5ConfidenceChart` (`22.28 kB`).
- Note: `echarts` produced an empty `0.00 kB` chunk because runtime charts were replaced by accessible `Top5ConfidenceChart` bars.
