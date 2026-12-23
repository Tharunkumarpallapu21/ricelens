# RiceLens v3 — field recognition candidate

This is a separate experiment, not a replacement for the current 87-class production model. No real-world dataset, retrained weights or field accuracy is included. Start with the original five documented classes. Do not use app predictions as ground truth.

## 1. Collect and annotate
Use independently labelled raw uncooked rice from verified suppliers. Collect separate physical lots, capture sessions and devices for train, validation and test. Include loose grains on dark matte surfaces, rice held in hands, bowls, plates, bright backgrounds, varying distance/light, and matched empty backgrounds. Include other cereals, floors, empty hands, empty plates and other non-rice objects. Collect verified out-of-scope rice varieties with distinct cultivar identities in validation and test. Do not use photos of people without permission. Keep raw data outside Git; use existing machine-learning/data/ (ignored).
Initial collection targets, not guaranteed adequate: 500 hand images, 500 bowl/plate images, 1,000 negative images, 300 unknown images. Balance known classes and physical lots; avoid burst-photo leakage. Multiple photos of one lot do not count as independent lots.

Use CVAT or Label Studio to annotate rice foreground (binary PNG mask, pixel 255 for rice, 0 otherwise; empty mask for non-rice). Export masks aligned with EXIF-corrected image dimensions. For genuine instance-level segmentation, annotate each kernel separately; the current binary mask cannot guarantee separation of touching grains.

Copy manifest.template.csv into the private dataset folder and fill one row per image. Paths relative to --root; label is Arborio, Basmati, Ipsala, Jasmine, Karacadag, unknown or non_rice. Unknown requires its actual cultivar in unknown_variety. source/license identify provenance and usage permission. Assign lot_id (physical lot or negative scene group), session_id and device_id without reuse across splits. Use distinct unknown cultivar identities across splits. The validator rejects exact decoded duplicates and cross-split group reuse; near-duplicates still require manual audit.

### Acquisition tools
See DATA_SOURCES.md for verified publisher metadata and limitations. Download archives only from their publisher and inspect the contents before labelling. Public controlled data is not a substitute for an independent field test.

### Stage the actual publisher archives

Download the original ZIP files using the publisher pages in DATA_SOURCES.md. The archive endpoints could not be inspected from the development environment, so this tool intentionally takes local archive paths, not guessed URLs. If the publisher distributes multiple ZIPs, stage each independently using different output folders.

    python machine-learning/v3/acquire.py --source zafar-trays --archive "PATH_TO_TRAY_ZIP" --out machine-learning/data/public_sources/zafar
    python machine-learning/v3/acquire.py --source sethy-milled --archive "PATH_TO_MILLED_ZIP" --out machine-learning/data/public_sources/sethy

The script safely extracts ZIPs, records SHA-256 and source information, inventories the actual files and folders, and leaves nested archives untouched. The report counts filenames, not verified decodable images or valid annotations. If a publisher checksum is available, pass --expected-sha256. Review source_report.json and inventory.csv before selecting a dataset adapter. Public sources are explicitly auxiliary-only until provenance and leakage have been checked; do not feed this inventory directly to train.py. Archive size and contents are not assumed.

For local photos, open annotate.html in a modern browser (no server or upload required), paint rice foreground and export the matching PNG image and binary mask. It normalizes orientation and caps long edge at 1800 pixels; retain original photos separately. CVAT/Label Studio masks are also supported. Fill intake.template.csv with reviewed source paths and the verified metadata. annotation_format is png, yolo (normalized segmentation polygons, not detection boxes), or empty (only for manually reviewed non-rice); reviewed must be yes. For YOLO input, manually verify all polygons represent rice and align with the oriented image.

    python machine-learning/v3/intake.py --source-root machine-learning/data/field_raw --sheet machine-learning/data/field_raw/intake.csv --out machine-learning/data/field --allow-partial

The command stages normalized PNG pairs and generates manifest.csv and intake_report.json, rejects duplicate images and group leakage, and does not overwrite an existing dataset. Use a new output folder for subsequent imports, and re-stage the combined intake sheet to detect cross-batch leakage. --allow-partial is for pilot collection only; the existing training validator still requires all split labels. Remove --allow-partial for full validation.

## 2–3. Segmentation and grain extraction
vision.py uses aspect-preserving 192x192 letterboxing and masks. train.py learns a lightweight supervised semantic segmenter from human annotations. Isolated connected regions can be extracted for inspection; dense/touching grains may remain joined. The candidate classifier uses the masked bulk crop, not unvalidated majority votes across touching kernels. Instance-level extraction/aggregation remains a separate experiment.

## 4. Train
From repository root with Python 3.11 or 3.12 (CPU or supported GPU environment):
    python -m venv .venv
    python -m pip install -r machine-learning/v3/requirements.txt
    python machine-learning/v3/dataset.py --root machine-learning/data/field --manifest machine-learning/data/field/manifest.csv
    python machine-learning/v3/train.py --root machine-learning/data/field --manifest machine-learning/data/field/manifest.csv --out machine-learning/artifacts/v3-run1 --classifier cnn

Activate the virtual environment before installing. On Windows PowerShell: .venv\Scripts\Activate.ps1 ; on Linux/Colab: source .venv/bin/activate (or use the notebook environment). Use --classifier both to compare a custom CNN and ImageNet-initialized MobileNetV3Small (requires downloading pretrained weights). EfficientNet-Lite and instance-level classifier comparison are future experiments, not implemented. Training uses predicted masks consistently for classification. The test set is opened only after choosing the model and thresholds on validation. Small datasets are not sufficient evidence even when thresholds pass.

## 5. Validate
validation.json contains measured training/validation histories and candidate comparison. test_report.json records independent test segmentation IoU/Dice, detector FAR/FRR, unknown rejection, per-class metrics, confusion matrix, known accuracy, coverage and selective accuracy. Proposed validation FAR <=5% and unknown false identification <=10% are exploratory targets, not scientific release guarantees. No candidate is selected if the thresholds cannot meet these targets with nonzero known correct acceptance. Review denominators, confidence intervals by lot, failure cases, domain/device performance, and manual image quality. Never adjust thresholds based on test results; collect a new independent test set if revisions are needed. Existing screenshots with overlays are not suitable model-training inputs.

## 6. Browser export (after independent acceptance)
Candidate training exports TensorFlow SavedModels and metadata marked approved=false. Use a compatible isolated tensorflowjs converter environment:
    tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model --signature_name=serving_default --saved_model_tags=serve PATH/segmenter_savedmodel PATH/browser/segmenter
    tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model --signature_name=serving_default --saved_model_tags=serve PATH/classifier_savedmodel PATH/browser/classifier

Converter dependencies are not installed by this pipeline; conversion and output parity must be tested on actual artifacts. The candidate preprocessing (letterbox, binary mask, masked bulk crop) differs from v2 and must be mirrored in browser code. Do not overwrite /public/models or deploy until TF.js parity, live-camera performance, rejection and independent field tests pass. Keep current production model until explicit review.

## Tests
    python -m pytest machine-learning/v3/test_pipeline.py -q

Tests cover pipeline mechanics only. Synthetic fixtures are never field evidence.
