# RiceLens — Security & Privacy Report

## 1. Privacy & Local-First Execution
- **Zero External Uploads:** All camera frames, uploaded photographs, and TensorFlow.js inference run locally inside the browser Web Worker (`src/workers/inference.worker.ts`). No images leave the device.
- **On-Device Storage:** Identification records are stored in browser IndexedDB (`src/storage/historyDb.ts`); anonymous inference timings/outcomes (without images or PII) are buffered in `localStorage` capped at `100` entries (`src/utils/telemetry.ts`).
- **Camera Lifecycle:** `LiveCameraPage.tsx` requests `camera=(self)` only on `/camera` and stops all `MediaStream` tracks on route exit or unmount.

## 2. Input Validation & Export Hardening
- **Upload Validation:** `InspectPage.tsx` and `src/utils/security.ts` validate file MIME types, size limits, and image decoding integrity before passing `ImageBitmap` to the worker.
- **CSV Formula-Injection Protection:** `src/utils/exportReport.ts` (`downloadHistoryCsv()`) sanitizes exported cells against leading `=`, `+`, `-`, `@`, `\t`, `\r` characters (`tests/security.test.ts` verified).

## 3. HTTP Security Headers (`netlify.toml` & `vercel.json`)
Both hosting configurations enforce:
- `X-Frame-Options: DENY`
- `X-Content-Type-Options: nosniff`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: camera=(self), microphone=(), geolocation=()`
- `Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' data: blob:; font-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'`

## 4. Dependency Vulnerability Audit (`npm audit --json`)
Audited on `2026-12-20` (`607` total packages: `92` prod, `516` dev):
- **Summary:** `8` total advisories (`6` moderate, `2` critical; `0` high, `0` low).
- **Breakdown:**
  - **Dev/Build-Only (`7` advisories):** `vitest` (`<=4.1.10`, critical via `tinypool` `<=2.1.1` RCE/prototype pollution in dev test runner), `@vitest/mocker` (moderate), `vite-plugin-pwa` / `workbox-build` / `glob` / `minimatch` (moderate). None of these packages ship in the production `dist/` client bundle.
  - **Production Dependency (`1` advisory):** `echarts` (`<6.1.0`, moderate XSS `GHSA-fgmj-fm8m-jvvx`). Note: `npm run build` reports `Generated an empty chunk: "echarts"` because `echarts` is no longer imported in active runtime bundles, though it remains listed in `package.json` and can be removed in a future cleanup.
