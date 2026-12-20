# Dataset Card — Rice Image Dataset (Stratified Subset)

## Provenance
- **Original Dataset:** Rice Image Dataset (`https://www.muratkoklu.com/datasets/`)
- **Authors:** Murat Köklü, İbrahim Çınar, and Y. S. Taşpınar (Selçuk University, Turkey)
- **Primary Citation:** Köklü, M., Çınar, İ., & Taşpınar, Y. S. (2021). *Classification of rice varieties with deep learning methods.* Computers and Electronics in Agriculture, 187, 106285. https://doi.org/10.1016/j.compag.2021.106285
- **Secondary Citations:**
  - Çınar, İ., & Köklü, M. (2021). *Determination of Effective and Specific Physical Features of Rice Varieties by Computer Vision In Exterior Quality Inspection.* Selcuk Journal of Agriculture and Food Sciences, 35(3), 229–243.
  - Çınar, İ., & Köklü, M. (2022). *Identification of Rice Varieties Using Machine Learning Algorithms.* Journal of Agricultural Sciences, 28(2), 307–325.
- **License Terms:** Publicly distributed for academic and research use with required citation. Contact the original authors for commercial licensing.

## GrainVision Stratified Version (`koklu-rice-2021-stratified-v1`)
- **Total raw images inspected:** 75,000 (15,000 per variety)
- **Target cultivars (alphabetical index order):**
  0. `Arborio`
  1. `Basmati`
  2. `Ipsala`
  3. `Jasmine`
  4. `Karacadag`
- **Deduplication & Integrity Check (`prepare_dataset.py`):**
  - Random seed: `42`
  - Corrupted/unreadable files encountered: `0`
  - Exact SHA-256 and identical `16×16` dHash duplicate candidates skipped:
    - Arborio: 26
    - Basmati: 5
    - Ipsala: 3
    - Jasmine: 140
    - Karacadag: 70
  - Note: An initial `8×8` dHash pass collapsed too many visually similar compact Karacadag/Arborio kernels on dark backgrounds and was tightened to `16×16` dHash + exact SHA-256 so all five classes remain strictly balanced.
- **Selected balanced dataset:** `7,500` unique images (`1,500` per class)
- **Stratified split ratios (70 / 15 / 15, verified zero SHA-256 overlap across splits):**
  - Training: `5,250` (`1,050` per class)
  - Validation: `1,125` (`225` per class)
  - Test (held-out): `1,125` (`225` per class)

## Preprocessing & Augmentation
- **Inference & all splits:** RGB conversion, bilinear resize to `96 × 96`, pixel scaling to `[0, 1]` (`÷ 255.0`).
- **Training split only:** Random horizontal flip (`p=0.5`), random vertical flip (`p=0.5`), mild brightness scaling (`0.92×–1.08×`, `p=0.5`), mild luminance offset (`±0.03`, `p=0.5`).

## Known Domain Limitations
- Every image depicts a **single isolated rice kernel** centered on a **uniform dark studio background**.
- Smartphone captures featuring bright tables, clutter, heavy shadows, motion blur, or multiple touching grains represent a significant domain shift and may yield unreliable predictions.
- GrainVision Studio classifies images at the frame level; it does not count individual kernels or estimate purity percentages in bulk samples.
