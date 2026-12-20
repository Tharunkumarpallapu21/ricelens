# Model Card — GrainVision Custom CNN (`gv-cnn-v1.0.0`)

## Measured Held-Out Test Results (`n = 1,125`, `225` / class)
- **Test Accuracy:** `96.62%` (`1,087 / 1,125`)
- **Macro Precision:** `96.71%` | **Macro Recall:** `96.62%` | **Macro F1:** `96.63%` | **Weighted F1:** `96.63%`
- **Per-class F1:** `Ipsala` `100.00%` | `Basmati` `97.73%` | `Jasmine` `96.26%` | `Arborio` `94.83%` | `Karacadag` `94.33%`
- **Calibration:** Validation temperature `T = 0.90847`, test log-loss `0.09343 → 0.09073`, ECE **`0.00925`**
- **WebGL Single-Image Latency (100 samples):** mean `6.07 ms`, p95 `10 ms`
- **Model Shard Size:** `0.69 MB` (`public/models/group1-shard1of1.bin`)
- **Weights SHA-256:** `232581f5ec12812eae6b4cb95bca8eec7eabcd55291e46d046abdf4ba5a26b1c`

## Model Details
- **Architecture:** Sequential 4-block custom CNN aligned with *Rice Varieties Identification Using Deep Learning*
  - Input: `96 × 96 × 3` RGB normalized `[0, 1]`
  - `conv1`: Conv2D(24, 3×3, same, ReLU) → MaxPooling2D(2×2)
  - `conv2`: Conv2D(48, 3×3, same, ReLU) → MaxPooling2D(2×2)
  - `conv3`: Conv2D(96, 3×3, same, ReLU) → MaxPooling2D(2×2)
  - `last_conv`: Conv2D(128, 3×3, same, ReLU) — target layer for Grad-CAM
  - `gap`: GlobalAveragePooling2D
  - `dropout1`: Dropout(0.35)
  - `fc1`: Dense(128, ReLU)
  - `dropout2`: Dropout(0.25)
  - `predictions`: Dense(5, Softmax)
- **Parameter Count:** `180,533`
- **Training Runtime:** TensorFlow.js `4.22.0` (`webgl` backend in headless Chrome) — selected because Windows Application Control blocked the unsigned native Python TensorFlow DLL (`_pywrap_tensorflow_internal.pyd`) on the build host.
- **Calibration:** Scalar temperature scaling fitted on the validation split (`n = 1,125`) via golden-section search minimizing negative log-likelihood.

## Intended Use
- Academic research demonstrations and computer vision coursework on automated rice cultivar classification.
- Local browser inspection of single-kernel rice images photographed under uniform dark-field lighting matching the training distribution.

## Out-of-Scope & Limitations
- Not certified for commercial food grading, export compliance, regulatory verification, or seed purity certification.
- Single-grain image classification only — cannot count multiple kernels or measure varietal mixture ratios.
- Softmax confidence scores (even after temperature scaling) can remain high on out-of-distribution non-rice photographs.
- Grad-CAM heatmaps visualize gradient sensitivity inside `last_conv`, not proof of biological cultivar identity.

## Classical ML Baseline Comparison Protocol
Four classical baselines (`Random Forest`, `Multinomial Logistic Regression`, `Decision Tree CART`, and `KNN k=7`) were trained on the exact same `5,250` training images and evaluated on the exact same `1,125` held-out test images using 25 handcrafted morphological, contour, Hu-moment, RGB, and HSV features extracted via OpenCV (`machine-learning/training/run_baselines_and_pack.py`).
