# RiceLens reliability correction — validation pending

This patch is a software safety correction, not a new trained model. The existing 87-class weights and reported evaluation metrics are unchanged. The current model card reports 57.46% top-1 accuracy and 36.62% unknown-rice rejection; these are not smartphone field accuracy claims.

## Changes
- Require detector, classifier, embeddings and normalized centroids; reject malformed model scores.
- Reject images already flagged blurry by the existing quality threshold before inference (conservative operational choice, not newly calibrated; evaluate its effect on false rejection).
- Use same-frame scores and images in the camera, require two consecutive identified frames before saving, and discard results after camera changes/errors.
- Disable normal save/export for uncertain inspection results.

## Known unresolved failures and validation
The hand-held rice false rejection and floor false acceptance supplied by the user require original input images and field validation. A blurry floor may now abstain as unsuitable, not necessarily as non-rice. A sharp floor can still fool the detector. The original five-class dataset card documents controlled single-grain dark-background images; the expanded 87-class dataset needs a complete independently checked manifest.

Collect independently labelled phone images (rice in hand, on dark matte surface, bowl, plate; empty plates, floors, hands without rice, faces, other grains; known and unknown cultivars). Obtain cultivar identity from labelled specimens, not app outputs. Split by physical sample, capture session and device to avoid leakage. Keep independent validation and test sets. Measure detector FAR/FRR, classifier top-1 and per-class F1, unknown rejection, and selective accuracy/coverage. Compare five-class and 87-class scope before deciding. Do not use screenshots with UI overlays as training input.

Evaluate grain localization and aspect-preserving preprocessing only with matching retraining and independent testing. Do not silently change deployed preprocessing or thresholds to manufacture better results. Do not claim successful field validation without measured evidence.

Run npm ci, npx tsc --noEmit, npx vitest run, npm run build, and npx playwright test. The added guard tests are unit tests, not field-model validation. CI results must be checked before merging.
