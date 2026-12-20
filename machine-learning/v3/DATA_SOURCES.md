# Candidate dataset acquisition ledger

Checked 2026-12-20 against the publisher's public metadata. No source archive or field images have been downloaded, inspected pixel-by-pixel, or added to this repository. Do not confuse dataset descriptions with completed acquisition.

| Source | Publisher-reported contents | License | Permitted research role after file review |
|---|---|---|---|
| Zafar et al., Rice-Variety-Classification-System-Dataset (12 June 2026), DOI 10.17632/jcgmmpbv6g.1, https://data.mendeley.com/datasets/jcgmmpbv6g/1 | 407 annotated high-resolution tray photographs, approximately 70 kernels per frame; separate three-class crops | CC BY 4.0 | Segmentation pretraining candidate; controlled chamber, not field validation. Verify label names, archive format, parent-image group, and annotation classes. Never map unidentified cultivars into the five targets. |
| P. Sethy, Milled Rice Grain (30 May 2022), DOI 10.17632/c5y6gjwdzh.1, https://data.mendeley.com/datasets/c5y6gjwdzh/1 | 112,000 images across eight varieties (including all five targets), smartphone, daylight and black background | CC BY 4.0 | Controlled-domain classification or supplementary training after inspecting exact images, labels, duplicate overlap with original data, capture lots, and source splits. Does not establish hand/bowl or cluttered-background performance. |
| Köklü et al. (2021), https://www.muratkoklu.com/datasets/ | 75,000 images in five target classes, original RiceLens benchmark | Verify original terms before redistribution | Legacy controlled-domain benchmark; avoid overlap with derivative datasets. |

Download each archive from its publisher into an ignored private dataset directory. Retain original citation, version, archive SHA-256, license, and original label names. Do not assign fabricated lot/device/session identifiers to sources with missing provenance. Keep such sources in an auxiliary pretraining pool, separate from the independently grouped field manifest; a separate pretraining stage is not yet implemented. Never use controlled public sets as the independent smartphone field test. The current intake utility accepts only reviewed records with documented provenance.

## Required primary collection

- Verified Arborio, Basmati, Ipsala, Jasmine and Karacadag specimens; retain packaging or independent supplier records. If a target cannot be acquired, report the limitation rather than relabel local rice.
- Real smartphone photographs: hands holding rice, bowls, plates, dark surfaces, varied light and distance. Keep related frames together.
- Matched negatives: empty hands, floors, plates, cloth, tables, other grains; use images of people only with permission. Non-rice means no rice foreground.
- Verified out-of-scope rice cultivars (e.g., locally obtainable, independently identified cultivars not in the five-class experiment). Different unknown cultivar identities in calibration and test.
- Document physical lot, capture session, device identifier, source and license/permission for each image. No personal identifiers needed. Collect distinct devices per split under the current strict split policy.

Start with a small reviewed pilot, then expand to the earlier suggested targets. Each physical lot, not each burst photo, is an independent sampling unit. All field images and masks remain outside Git.
