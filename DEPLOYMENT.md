# RiceLens — Deployment Guide

## Zero-Cost Static Hosting
RiceLens is a pure static SPA + PWA with local TensorFlow.js weights (`public/models/*`) and requires no backend server or paid services.

## Build & Local Verification
```bash
npm ci
npx tsc --noEmit
npx vitest run
npm run build
npm run preview -- --host 127.0.0.1 --port 4173 --strictPort
```

## Netlify (`netlify.toml`)
- **Build Command:** `npm run build`
- **Publish Directory:** `dist`
- **SPA Fallback:** `/* -> /index.html` (`status = 200`)
- **Immutable Model Cache:** `/models/*` served with `Cache-Control: public, max-age=31536000, immutable`.
- **HTTPS Camera:** Netlify provides automatic HTTPS, satisfying browser `navigator.mediaDevices.getUserMedia` secure-context requirements.

## Vercel (`vercel.json`)
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **SPA Rewrites:** Excludes `models/`, `images/`, `assets/`, `research/`, `sw.js`, `workbox-*`, and `manifest.webmanifest` from rewriting to `/index.html`.
- **Security & Cache Headers:** Matches `netlify.toml` (`CSP` with `'wasm-unsafe-eval'` and `worker-src 'self' blob:`, `Permissions-Policy: camera=(self), microphone=(), geolocation=()`, and immutable `/models/(.*)`).

## Automated CI/CD (`.github/workflows/ci.yml`)
Runs `npm ci`, `npx tsc --noEmit`, `npx vitest run`, `metadata.json` `>= 87` varieties check, `npm run build`, and Playwright Chromium E2E + WCAG 2.1 AA tests.
