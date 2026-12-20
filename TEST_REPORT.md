# RiceLens — Test & Accessibility Report

All checks below were executed against the production build (`dist/`) and live Vite preview server (`http://127.0.0.1:4173/`) after Phase 4–6 refinements.

## 1. TypeScript Typecheck (`npx tsc --noEmit`)
- **Result:** **PASS** (exit code `0`, zero type errors).

## 2. Unit Tests (`npx vitest run`)
- **Result:** **PASS** (`4` test files, `16 / 16` tests passed):
  - `tests/ood.test.ts` (`4` tests) — logSumExp numerical stability & dual energy/cosine OOD gating.
  - `tests/uncertainty.test.ts` (`3` tests) — confidence/margin/entropy uncertainty decisions.
  - `tests/security.test.ts` (`7` tests) — input validation, formula-injection CSV neutralization, sanitization.
  - `tests/varieties.test.ts` (`2` tests) — dynamic 87-variety metadata synchronization.

## 3. Production Build (`npm run build`)
- **Result:** **PASS** (`3,372` modules transformed in `25.58s`; Workbox PWA `dist/sw.js` precaching `107` entries / `3,476.96 KiB`).

## 4. Playwright E2E & WCAG 2.1 AA Suite (`npx playwright test`)
- **Viewports:** `desktop-chromium` (`1440×900`) and `mobile-chromium` (`390×844`).
- **Result:** **PASS** (`10 / 10` tests passed in `44.7s`):
  1. **Homepage (`/`):** 5-chapter storytelling renders with `0` console errors, `0` page errors, `0px` horizontal overflow, and `0` `@axe-core/playwright` WCAG 2.1 AA violations (desktop & mobile).
  2. **Varieties Gallery (`/varieties`):** Displays `87` supported varieties synchronized from `public/models/metadata.json` (desktop & mobile).
  3. **Inspect (`/inspect`):** Classifies `public/images/samples/basmati-test-1.jpg` as `Basmati`, renders `Top5ConfidenceChart` (`role="progressbar"` with `aria-valuenow`/`aria-valuemin`/`aria-valuemax`), renders `sr-only` `aria-live="polite"` region, and passes WCAG 2.1 AA (desktop & mobile).
  4. **Live Camera (`/camera`):** Graceful permission/fake-device handling, `0` uncaught errors, and `0` WCAG 2.1 AA violations (desktop & mobile).
  5. **Offline PWA Resilience:** Loads `/inspect`, switches `context.setOffline(true)`, reloads, and successfully classifies `basmati-test-1.jpg` as `Basmati` using Workbox-cached `/models/*` assets (desktop & mobile).
