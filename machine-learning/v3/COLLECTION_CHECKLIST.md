# Next setup: actual data handoff

1. Download the two publisher archives from the linked pages in DATA_SOURCES.md. Retain the untouched originals.
2. Run acquire.py on each ZIP. Inspect source_report.json and inventory.csv. The report is generated from real files, not publisher sample counts.
3. Review the exact annotation format, folder labels and image examples. Do not treat a YOLO bounding box as a segmentation polygon or infer variety from appearance.
4. Obtain independently labelled field photographs and negative images; annotate locally. Use the original field intake sheet with real lot/session/device IDs. Public sources without those IDs must remain auxiliary-only.
5. Run intake.py and dataset.py on field data. No training on a partially validated manifest.
6. Train candidate models only when the dataset validation gate passes. Public auxiliary pretraining adapters will need confirmed file layout before use. Existing production weights are unchanged.

Current acquisition blocker: the developer runtime could not resolve the publisher host and web access did not expose downloadable archive file listings. No actual data has been downloaded. Upload source reports or provide local archive access to proceed with file-specific adapters. No source access credentials or private raw images belong in Git.
