# Next setup: actual data handoff & field collection

## Completed (2026-12-22)

1. Verified both Mendeley Data records via public API (`HTTP 200`, CC BY 4.0):
   - Zafar et al. (`10.17632/jcgmmpbv6g.1`): `Rice Grain Dataset.zip` (`1,360,552,792` bytes, SHA-256 `c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c`).
   - P. Sethy (`10.17632/c5y6gjwdzh.1`): **`Milled Rice Dataset.7z`** (`159,586,235` bytes, **7-Zip format, not `.zip`**, SHA-256 `5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5`).
2. Staged the accessible Koklu et al. (2021) 75,000-image archive via `acquire.py` into ignored `machine-learning/data/public_sources/koklu2021` (SHA-256 `560b0934c38675b241e871c13032aa44871cf122c62dc51f349c741a677ed14d`, `field_split_eligible: false`).
3. Built a controlled-domain auxiliary benchmark (`prepare_controlled_benchmark.py`) with disjoint unknown Kashmiri cultivars (`darrayes/Kashmiri-Rice-Seeds`, CC BY 4.0) and hard non-rice negatives (`Project-AgML/wheat_seed_variety_classification`, CC BY 4.0; `AI-Lab-Makerere/beans`, MIT) to exercise the full v3 training, calibration, evaluation, and TF.js parity pipeline.

## Remaining blockers & required human steps

1. **Mendeley Data file downloads blocked by Cloudflare anti-bot challenge:** Both `file_downloaded` endpoints return `HTTP 403` with `cf-mitigated: challenge`. Download both archives manually in a regular browser from the links in `DATA_SOURCES.md`, verify SHA-256 hashes above, then:
   - Stage Zafar et al. with: `python machine-learning/v3/acquire.py --source zafar-trays --archive "PATH/Rice Grain Dataset.zip" --expected-sha256 c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c --out machine-learning/data/public_sources/zafar`
   - Verify Sethy's `.7z` hash, extract safely with `7z x` into an isolated folder (or repack as `.zip` before running `acquire.py --source sethy-milled`).
   - Review exact folder labels and annotation formats before creating any adapter. Do NOT map Zafar's 3 unspecified classes into the 5 target classes.
2. **Real smartphone field dataset still missing:** Collect independently labelled photos of verified Arborio, Basmati, Ipsala, Jasmine, and Karacadag specimens in hands, bowls, plates, and varied lighting, plus matched negatives (empty hands, plates, tables, floors, other cereals) and verified out-of-scope cultivars.
3. **Human-reviewed segmentation masks:** Annotate with `annotate.html`, CVAT, or Label Studio; feed reviewed entries into `intake.py` with real `lot_id`/`session_id`/`device_id`. Never stamp automated Otsu lab masks as `reviewed=yes`.
4. **Release gate:** Do not overwrite `public/models/` or claim field accuracy until independent field evaluation, TF.js browser/WebGL parity, and live-camera latency tests pass.
