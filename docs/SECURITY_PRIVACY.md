# Security & Privacy Documentation

## Local-Only Data Processing
- Uploaded and captured grain photographs are decoded, validated, screened for quality, classified, and analyzed **exclusively inside the user's browser**.
- Zero images, thumbnails, metadata, or telemetry payloads are sent to external APIs, analytics scripts, or third-party servers.
- Self-hosted fonts (`@fontsource/fraunces`, `@fontsource/manrope`, `@fontsource/ibm-plex-mono`) eliminate external font CDN requests.

## Implemented Input & Export Controls
1. **File Validation:** Enforces non-empty size, 12 MB ceiling, allowed extensions (`.jpg`, `.jpeg`, `.png`, `.webp`), allowed MIME types, and binary magic-byte header verification (JPEG `FF D8 FF`, PNG `89 50 4E 47`, WebP `RIFF…WEBP`).
2. **Safe Decoding:** Rejects zero-dimension files and images exceeding `8192 × 8192` px to guard against decompression bombs.
3. **Object URL Lifecycle:** Every `URL.createObjectURL` call is paired with `safeRevokeObjectUrl` on replacement, reset, queue clear, and component unmount.
4. **CSV Formula Injection Protection:** `sanitizeCsvCell` prefixes values starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with a single quote (`'`) and RFC-4180 escapes quotes.
5. **Filename Sanitization:** Download filenames strip unsafe path/control characters before setting `a.download`.
6. **Destructive-Action Confirmations:** Deleting archived records, clearing IndexedDB history, or clearing the batch queue require explicit confirmation inside an accessible modal dialog.
7. **HTTP Security Headers:** `public/_headers` and `vercel.json` declare `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, restricted `Permissions-Policy`, and a `Content-Security-Policy` suitable for local TF.js execution.

## Device-Specific Browser Storage Notice
IndexedDB classification history resides solely inside the current browser profile on this device. Clearing site data removes archived records permanently; users should export CSV or JSON backups before clearing browser storage.
