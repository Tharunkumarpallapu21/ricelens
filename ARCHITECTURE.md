# RiceLens — System Architecture

## Overview
RiceLens is a zero-cost, client-side agricultural computer vision platform built with React 19, TypeScript, Vite, and TensorFlow.js (`4.22.0`). All image preprocessing, two-stage CNN inference, Grad-CAM explainability, and IndexedDB classification history execute locally in the user's browser with zero backend inference servers or external image uploads.

## Directory Structure
- `src/app/` — `App.tsx`, `ThemeContext.tsx`, lazy route code splitting (`React.lazy` + `Suspense`), and `InferenceErrorBoundary` wrapping scanner routes.
- `src/pages/` — `HomePage.tsx` (5-chapter cinematic storytelling), `LiveCameraPage.tsx` (real-time webcam inference with EMA smoothing + 2-frame hysteresis), `InspectPage.tsx` (photo upload/capture, Grad-CAM overlay, verified reference specimen preview), `VarietiesPage.tsx` (87-variety exhibition + side-by-side comparison mode), and `HistoryPage.tsx` (IndexedDB timeline, search/variety filters, CSV export).
- `src/components/` — `AppShell.tsx` (transparent floating navigation), `CinematicHeadline.tsx` (fixed-position `45ms/char` typewriter), `ScrollVideoStage.tsx`, `DesktopCursorLens.tsx`, `Top5ConfidenceChart.tsx` (WCAG 2.1 AA progress bars), `InferenceErrorBoundary.tsx`.
- `src/workers/inference.worker.ts` — Off-main-thread inference engine using `OffscreenCanvas` (`96×96`), automatic WebGL-to-CPU backend fallback, Stage 1 rice-presence gating, Stage 2 87-class CNN classification, 256-D embedding cosine similarity, and energy-based OOD scoring.
- `src/inference/` — `workerClient.ts` (transferable `ImageBitmap` promise bridge) and `modelService.ts` (API contract + Grad-CAM computation).
- `src/utils/` — `imageQuality.ts`, `uncertainty.ts`, `varieties.ts`, `telemetry.ts`, `exportReport.ts`, `security.ts`.
- `src/storage/` — `historyDb.ts` (IndexedDB persistence via `idb` distinguishing `'camera' | 'single' | 'batch'` sources).
- `public/models/` — Exported TF.js `detector/` (`0.34 MB`), `classifier/` (`1.16 MB`), and synchronized `metadata.json`.
- `public/research/` — Reproducible `evaluation.json` generated from held-out splits.
- `machine-learning/` — Dataset consolidation (`consolidate_rice_universe.py`), training (`train_ricelens_models.mjs`), and conversion utilities.

## Inference & Gating Pipeline
```text
Input (Live Camera Frame / Uploaded Photo)
  └─▶ Gate 1: Image Quality Screening (src/utils/imageQuality.ts)
        └─▶ Gate 2: Web Worker OffscreenCanvas 96×96×3 RGB [0, 1]
              └─▶ Stage 1 Rice-Presence Detector (threshold = 0.65)
                    ├─ score < 0.65 ──▶ no_rice_detected
                    └─ score ≥ 0.65 ──▶ Stage 2 87-Class Classifier (T = 0.622872)
                                          └─▶ 256-D Cosine Similarity (th = 0.8243) + Optional Energy Gate
                                                ├─ OOD triggered ──▶ unknown_variety
                                                ├─ low conf/margin or high entropy ──▶ uncertain
                                                └─ confident match ──▶ identified (+ Grad-CAM)
```
