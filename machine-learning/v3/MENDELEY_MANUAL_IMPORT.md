# Manual Download & Import Guide — Blocked Mendeley Data Archives

Automated downloads from `data.mendeley.com/public-files/.../file_downloaded` return **`HTTP 403`** with **`cf-mitigated: challenge`** (Cloudflare anti-bot gate). **Do not bypass or automate around this challenge.** Download both archives once in a normal desktop web browser, keep the originals untouched outside Git, and stage them locally using `import_mendeley_manual.py`.

## Verified Publisher Metadata (CC BY 4.0)

| Source Key | DOI & Download Page | Exact Filename | Expected Bytes | Verified Publisher SHA-256 | Archive Format |
|---|---|---|---:|---|---|
| `zafar-trays` | https://data.mendeley.com/datasets/jcgmmpbv6g/1 (`10.17632/jcgmmpbv6g.1`) | `Rice Grain Dataset.zip` | `1,360,552,792` | `c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c` | `.zip` |
| `sethy-milled` | https://data.mendeley.com/datasets/c5y6gjwdzh/1 (`10.17632/c5y6gjwdzh.1`) | `Milled Rice Dataset.7z` | `159,586,235` | `5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5` | **`.7z` (7-Zip)** |

## Step-by-Step Import

1. Open each DOI URL above in a regular web browser and click **Download** (or **Download All**). Save both files into the ignored directory `machine-learning/data/raw_downloads/`.
2. *(Sethy `.7z` only)* Ensure a 7-Zip CLI is installed:
   - Ubuntu/Debian: `sudo apt-get install -y p7zip-full`
   - macOS: `brew install p7zip`
   - Windows: install 7-Zip (`7z` on `PATH`)
3. Verify checksums **without extracting** first:
   ```bash
   python machine-learning/v3/import_mendeley_manual.py \
     --source zafar-trays \
     --archive "machine-learning/data/raw_downloads/Rice Grain Dataset.zip" \
     --out machine-learning/data/public_sources/zafar \
     --verify-only

   python machine-learning/v3/import_mendeley_manual.py \
     --source sethy-milled \
     --archive "machine-learning/data/raw_downloads/Milled Rice Dataset.7z" \
     --out machine-learning/data/public_sources/sethy \
     --verify-only
   ```
4. Stage safely (rejects SHA-256 mismatch, path traversal, symlinks, encrypted members, and existing output folders):
   ```bash
   python machine-learning/v3/import_mendeley_manual.py \
     --source zafar-trays \
     --archive "machine-learning/data/raw_downloads/Rice Grain Dataset.zip" \
     --out machine-learning/data/public_sources/zafar

   python machine-learning/v3/import_mendeley_manual.py \
     --source sethy-milled \
     --archive "machine-learning/data/raw_downloads/Milled Rice Dataset.7z" \
     --out machine-learning/data/public_sources/sethy
   ```
5. Inspect the generated `source_report.json` and `inventory.csv` in each folder **before writing any dataset adapter**.

## Mandatory Review Rules After Extraction

- **Zafar et al. (`zafar-trays`):** Publisher describes 407 tray images (~70 kernels/frame, YOLOv8 instance segmentation) plus 9,000 train / 900 val crops across **three unspecified varieties**. **Never** map those 3 classes into our 5 supported targets (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`). Use only verified rice-foreground polygons for auxiliary segmentation pretraining. Keep grouped by parent tray image.
- **P. Sethy (`sethy-milled`):** Publisher reports 8 varieties (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`, `Jhili`, `HMT (Sona Masuri)`, `Masuri`). Inspect exact folder names, verify whether any images overlap or duplicate Köklü et al. (2021) using decoded SHA-256 hashes, and keep non-target cultivars (`Jhili`, `HMT (Sona Masuri)`, `Masuri`) strictly in `unknown` evaluation/calibration pools (disjoint across `val` vs `test`).
- **Scope boundary:** Both datasets remain `field_split_eligible: false` (`auxiliary_only`) until provenance is verified and never replace independent smartphone field evaluation.
- **Git safety:** Never commit raw archives, extracted images, or masks.
