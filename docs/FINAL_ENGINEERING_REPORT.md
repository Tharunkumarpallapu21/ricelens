# GrainVision Studio — Final Engineering Report

## Executive Summary
GrainVision Studio has been designed, implemented, trained, evaluated, built, and verified end-to-end as a zero-cost, client-side agricultural computer vision platform grounded in the attached manuscript (*"Rice Varieties Identification Using Deep Learning"*) and the official **Rice Image Dataset** (Köklü, Çınar & Taşpınar, 2021).

- **Project Location:** `C:\Users\TharunKumarPallapu\.gemini\antigravity\scratch\grainvision-studio`
- **Model Version:** `gv-cnn-v1.0.0` (`180,533` params, `0.69 MB` native TensorFlow.js `LayersModel`)
- **Weights SHA-256:** `232581f5ec12812eae6b4cb95bca8eec7eabcd55291e46d046abdf4ba5a26b1c`

## Genuine Experimental Results (`n = 1,125` Held-Out Unseen Test Images)

| Model | Input / Features | Test Accuracy | Macro F1 | Train | Test |
|---|---|---:|---:|---:|---:|
| **GrainVision CNN (Proposed)** | `96×96` RGB learned CNN | **96.62%** | **96.63%** | 5,250 | 1,125 |
| Random Forest (35 trees) | 25 morphological/Hu/color features | 99.38% | 99.38% | 5,250 | 1,125 |
| KNN (k=7) | 25 standardized features | 99.29% | 99.29% | 5,250 | 1,125 |
| Decision Tree (CART) | 25 morphological/Hu/color features | 98.93% | 98.93% | 5,250 | 1,125 |
| Multinomial Logistic Reg. | 25 standardized features | 98.40% | 98.40% | 5,250 | 1,125 |

- **CNN Calibration:** Validation temperature `T = 0.90847`, test log-loss `0.09343 → 0.09073`, ECE **`0.00925`**.
- **Per-class CNN Test F1 (`n = 225` each):** `Ipsala` `100.00%`, `Basmati` `97.73%`, `Jasmine` `96.26%`, `Arborio` `94.83%`, `Karacadag` `94.33%`.
- **Single-image WebGL Latency:** mean `6.07 ms`, p95 `10 ms` (100-sample benchmark).

## Requirement Verification Matrix

| Requirement | Status | Supporting Evidence |
|---|---|---|
| Research manuscript analysis & traceability | Implemented and verified | Research page matrix distinguishes manuscript specs, engineering extensions, and unverified manuscript claims |
| Dataset acquisition, dedup & zero-leakage splits | Implemented and verified | `prepare_dataset.py`, 7,500 unique images from 75,000 raw, `pytest test_manifest_zero_leakage` PASSED |
| Genuine CNN training & TF.js export | Implemented and verified | `train_tfjs_webgl.mjs` (16 epochs, real WebGL convergence), `0.69 MB` native shard, `pytest test_exported_tfjs_model_integrity` PASSED |
| Genuine classical ML baselines (same split) | Implemented and verified | `run_baselines_and_pack.py` (4 pure-NumPy baselines on identical 5,250 / 1,125 split) |
| Six approved pages & horizontal nav | Implemented and verified | Playwright E2E passed on `/`, `/identify`, `/batch`, `/atlas`, `/research`, `/history` |
| Approved design system, self-hosted fonts & dark mode | Implemented and verified | Visually inspected light & dark Home, Identify, Batch, Atlas, Research, History, and 390px mobile screenshots |
| Genuine in-browser CNN inference & real Grad-CAM | Implemented and verified | Live inference tested on all 5 held-out test specimens; Grad-CAM overlay & split compare active on all 5 |
| Input-quality & uncertainty screening | Implemented and verified | Magic-byte checks, size/dimension guards, blur/exposure/background checks, temperature-scaled margin & entropy; Vitest 12/12 PASSED |
| Batch processing, filtering, CSV/JSON export | Implemented and verified | 3-image held-out batch ran to 100% (3/3 accurate, 15–30 ms/image), ECharts distribution rendered, CSV formula injection neutralized |
| IndexedDB History persistence & CRUD | Implemented and verified | Saved `basmati-test-1.jpg` on `/identify`, persisted across full reload on `/history` |
| Responsive layout (`360px`–`1920px`) | Implemented and verified | 36 viewport×route checks passed with zero horizontal overflow (`<= 2px`), 0 console/page/network errors |
| Production build & static deployment configs | Implemented and verified | `tsc --noEmit && vite build` exited 0; `public/_headers`, `public/_redirects`, and `vercel.json` included |
| Python-to-browser parity (Keras vs TF.js) | Blocked (environment policy) | Native Python TensorFlow DLL blocked by Windows Application Control; model trained natively in TF.js WebGL so training and browser runtimes are identical |
| Public cloud deployment | Not implemented | Requires explicit user authorization and account selection before publishing |
| Formal WCAG 2.2 AA & Lighthouse audit | Implemented but not fully verified | Keyboard focus, skip link, ARIA live region, semantic HTML, contrast fixes, and reduced-motion implemented; formal external audit not executed |

## Executed Test Summary
- **TypeScript (`tsc --noEmit`):** 0 errors
- **Vitest (`npm run test`):** `12 / 12` passed (`tests/security.test.ts`, `tests/uncertainty.test.ts`, `tests/varieties.test.ts`)
- **Pytest (`machine-learning/tests/test_pipeline.py`):** `3 / 3` passed
- **Production Vite build (`npm run build`):** exit code 0 (`dist/` generated)
- **Live Playwright Chrome E2E & visual QA (`verify_ui.mjs`):** exit code 0, `0` console errors, `0` page errors, `0` failed requests, `5 / 5` Research ECharts SVGs rendered, IndexedDB persisted across reload, `36 / 36` viewport×route overflow checks passed
