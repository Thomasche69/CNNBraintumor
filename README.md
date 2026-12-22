# CNNBraintumor — 4-Class Brain MRI Classification, Dataset Forensics & Uncertainty-Aware Triage

**Repository:** [github.com/Thomasche69/CNNBraintumor](https://github.com/Thomasche69/CNNBraintumor)  
**Companion Writeup:** [sites.google.com/fis.edu/aiwebsite/ai-projects/brain-tumor-classifier](https://sites.google.com/fis.edu/aiwebsite/ai-projects/brain-tumor-classifier)  
**Stack:** PyTorch · Torchvision · Flask / Waitress · Streamlit · Ollama (`qwen3:8b`)

---

## 1. TL;DR & Key Technical Findings

I built **CNNBraintumor** as an end-to-end medical imaging pipeline—training a compact 4-block Convolutional Neural Network (`2.79M` parameters, `299.8M` MACs, `0.64 ms/img` on Apple MPS) from scratch on the 7,023-scan Kaggle Brain Tumor MRI corpus (`glioma`, `meningioma`, `notumor`, `pituitary`), and serving predictions behind a Waitress/Flask REST API + Streamlit UI with optional local `qwen3:8b` explanations.

More importantly, rather than taking a headline `97.86%` test accuracy at face value, I conducted a **post-hoc scientific and forensic audit** of the dataset, checkpoint (`CNN_model.pth`), calibration, saliency maps, and distribution-shift robustness. That audit uncovered four critical findings that govern real clinical deployment:

| Dimension | Empirical Measurement (`CNN_model.pth`, `n=1,311` Test Scans) | Scientific Takeaway |
| :--- | :--- | :--- |
| **Classification & Screening** | **97.86% Acc** (`1,283/1,311`) · **0.99935 Macro AUROC** · **1.00000 Binary AUROC** · `99.23%` Sensitivity · `100.00%` Specificity (`7` FNs, `0` FPs) | High separation, with all 7 clinical false negatives concentrated in `Meningioma → No Tumor`. |
| **Leakage & Shortcut Audit** | **103** byte-exact SHA-256 cross-split leaks (`7.9%`); `78.4%` dHash ≤ 4 (`98.54%` acc vs **`95.41%`** on clean non-dups, `-3.13 pp`). Zero-pixel **Metadata+Stats RF hits `89.40%`** (`405/405` on `notumor`!) | Benchmark suffers from severe source-cohort confounding (`notumor`: `1.0%` `512×512`, mixed with **Head CT scans** & watermarked stock images) and slice-level leakage. The CNN's real value-add (`+8.46 pp`) is intra-tumor visual discrimination. |
| **Calibration & Abstention** | Raw **ECE `0.93%`** (`NLL 0.0619`, 5-fold OOF Temp `T=1.29` → `0.92%` ECE). Mean confidence: **`98.8%` right vs `73.6%` wrong**. Deferring just **3.5%** highest-entropy scans (`96.5%` coverage) cuts **Clinical FNs `7 → 0`** (`99.05%` acc) | Because 6 of 7 clinical FNs have razor-thin confidence (`51.2%–52.8%`), entropy-gated abstention eliminates missed tumors at minimal triage overhead. |
| **Compute & Robustness** | `Conv1–4`: **15.4% params / 99.2% MACs** vs `fc1`: **84.6% params / 0.8% MACs**. Robust to H-Flip (`+0.08 pp`) & JPEG Q=25 (`+0.15 pp`), but fragile to **90° rotation (`-22.96 pp`)**, **Gaussian noise `σ=0.20` (`-23.95 pp`, 199 FNs)**, and **12% border blackout** (`FNs 7 → 20`) | Exposes non-rotational invariance of the `Flatten → FC1` bottleneck and sensitivity to framing/SNR shift—directly pointing to GAP heads, intensity/noise augmentation, and patient-level resplitting. |

> [!CAUTION]
> **Research Prototype Only:** This system is strictly an experimental machine learning project and is **not** validated or cleared for clinical diagnosis.

---

## 2. Architecture & Compute-vs-Parameter Inversion (`src/model.py`)

I intentionally started with a lightweight custom 4-block CNN (`Conv 4×4` + `BatchNorm2d` + `ReLU` + `MaxPool 3×3`, followed by a 2-layer MLP head with `Dropout(0.5)`) rather than immediately importing an over-parameterized backbone. While informal early experiments with pretrained vision models motivated exploring a compact scratch CNN, a rigorous apples-to-apples benchmark against a Global-Average-Pooled (GAP) variant and a pretrained ResNet-18 on a deduplicated patient-level split remains an open next step (see Section 7).

![CNNBraintumor Architecture and Parameter vs Compute Inversion](docs/images/cnn_architecture.png)

### Exact Layer Profile, Receptive Field & Measured Latency

Tracing `CNN(num_classes=4)` on `[B, 3, 224, 224]` inputs reveals a stark **parameter-vs-compute inversion**: the four convolutional blocks generate **99.21% of total MACs** (`297.45M / 299.81M`) using only **15.36% of parameters** (`428.6K`), whereas the single `Flatten(4608) → Linear(512)` bottleneck consumes **84.57% of parameters** (`2.36M`) for just **0.79% of compute**. At `conv4` (`6 × 6` spatial grid), the theoretical receptive field reaches **`120 × 120` px** (effective stride `18` px, covering ~54% of image width per feature cell).

| Layer | Specification | Output Tensor | Parameters (% Total) | MACs (% Total) |
| :--- | :--- | :--- | :---: | :---: |
| **Block 1** | `Conv2d(3→32, k=4, s=1)` + `BN` + `ReLU` + `MaxPool(3, s=3)` | `[B, 32, 73, 73]` | 1,632 (0.06%) | 75.02M (25.02%) |
| **Block 2** | `Conv2d(32→64, k=4, s=1)` + `BN` + `ReLU` + `MaxPool(3, s=3)` | `[B, 64, 23, 23]` | 32,960 (1.18%) | **160.56M (53.55%)** |
| **Block 3** | `Conv2d(64→128, k=4, s=1)` + `BN` + `ReLU` + `MaxPool(3, s=2)` | `[B, 128, 9, 9]` | 131,456 (4.71%) | 52.43M (17.49%) |
| **Block 4** | `Conv2d(128→128, k=4, s=1)` + `BN` + `ReLU` *(RF = 120×120)* | `[B, 128, 6, 6]` | 262,528 (9.41%) | 9.44M (3.15%) |
| **Dense 1** | `Flatten(4608)` → `Linear(4608→512)` + `ReLU` + `Dropout(0.5)` | `[B, 512]` | **2,359,808 (84.57%)** | 2.36M (0.79%) |
| **Classifier** | `Linear(512→4)` (class logits) | `[B, 4]` | 2,052 (0.07%) | 0.002M (<0.01%) |
| **Total** | **Measured Latency:** `0.64 ms` (`B=1` MPS) · `11.90 ms` (`B=32` MPS) · `3.68 ms` (`B=1` CPU) | `[B, 4]` | **2,790,436 (11.17 MB)** | **299.81M MACs** *(599.6M FLOPs)* |

### Design Critique of Preprocessing Choices (`src/utils.py`)

Training used `Adam(lr=2e-4)`, `CrossEntropyLoss`, `batch_size=32`, `40` epochs, with `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(10°)`, `Resize(224, 224)`, and ImageNet channel normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Two preprocessing choices warrant explicit critique in hindsight:
1. **Asymmetric ImageNet Normalization on Scratch Grayscale MRIs:** Duplicating grayscale MRI scans to RGB and applying asymmetric ImageNet RGB statistics introduces artificial inter-channel offset/scale skew with zero transfer-learning benefit when training from scratch. Per-scan zero-mean/unit-variance standardization on single-channel inputs (`Conv2d(1, 32, ...)`) is cleaner and reduces first-layer input bias.
2. **`RandomVerticalFlip` vs. Non-Invariant Dense Head:** Vertically inverting brain scans flips inferior/superior anatomy (e.g., relocating the pituitary gland and cerebellum to the superior cortex). Because `Flatten → fc1` binds features to absolute `(x, y)` grid coordinates, vertical flips force `fc1` to allocate duplicate capacity for anatomically impossible orientations—and even with that augmentation, vertical-flip test accuracy still drops `-1.75 pp` (Section 5).

---

## 3. Dataset Provenance, Leakage & Clever-Hans Shortcut Audit

The dataset in `data/` corresponds to the public 7,023-scan **Kaggle Brain Tumor MRI Dataset** (Masoud Nickparvar, aggregating Figshare, SARTAJ, and Br35H cohorts: `5,712` train / `1,311` test across `glioma` [1,321/300], `meningioma` [1,339/306], `notumor` [1,595/405], and `pituitary` [1,457/300]). Because aggregated public medical benchmarks frequently harbor silent confounders, I audited all 7,023 files for **modality artifacts**, **source-cohort shortcuts**, and **cross-split duplicate leakage**.

![Grad-CAM Interpretability, Dataset Artifact Audit and Shortcut Forensics](docs/images/cnn_dataset_and_samples.png)

### 3.1 Source-Cohort Confounding & Zero-Pixel Shortcut Baselines

Inspecting raw file metadata exposes severe acquisition-cohort asymmetry—most dramatically separating `notumor` from the three tumor classes:

| Class (ID) | Train / Test | Exact `512×512` Share | Grayscale `'L'` Mode | Unique Resolutions | Median Native Size | Observed Artifacts |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Glioma (0)** | 1,321 / 300 | **100.0%** | 88.0% | 1 | `512 × 512` | Uniform Figshare-like MRI slices |
| **Meningioma (1)** | 1,339 / 306 | 84.3% | 43.0% | 129 | `512 × 512` | Mixed aspect ratios & slice orientations |
| **No Tumor (2)** | 1,595 / 405 | **1.0%** | **1.5%** *(98.5% RGB)* | **254** | **`232 × 243`** | **Head CT scans (`Te-no_0051.jpg`, `Te-no_0040.jpg`), stock watermarks (`Te-no_0106.jpg`), and mislabeled lesions (`Te-no_0150.jpg`)** |
| **Pituitary (3)** | 1,457 / 300 | 97.6% | 52.9% | 16 | `512 × 512` | Predominantly uniform `512×512` MRIs |

To quantify how much accuracy is explainable *without looking at any brain anatomy*, I trained two **zero-pixel metadata classifiers** on `Training` and evaluated them on `Testing`:
- **File/Dimension-Only Random Forest** (`width, height, aspect_ratio, is_grayscale, file_KB` — 5 scalars): **`66.36%`** accuracy (vs. `25.0%` chance / `30.9%` majority).
- **Metadata + Global Intensity Quantiles Random Forest** (17 scalars: file dims + border/corner brightness + global percentiles — **zero spatial pixels**): **`89.40%`** test accuracy—achieving **`405 / 405` (`100.0%` recall, `96.7%` precision) on `No Tumor`** purely from cohort statistics!

**Key Insight:** Headline `100%` `notumor` recall on this Kaggle benchmark is heavily confounded by Br35H/web-scraped cohort shortcuts (including embedded non-contrast Head CT scans and watermarked web images). The CNN's genuine visual contribution (`89.40% → 97.86%`, `+8.46 pp`) comes primarily from discriminating between the three tumor classes (`glioma` vs. `meningioma` vs. `pituitary`, where metadata alone achieves `78%–95%`).

### 3.2 Cross-Split Duplicate & Near-Duplicate Leakage

Hashing all 7,023 files and computing nearest-neighbor cosine similarity in the CNN's 512-d penultimate (`fc1`) embedding space between `Testing` and `Training` reveals substantial leakage inherent to the benchmark's canonical split:
- **Byte-Exact Duplicates (SHA-256):** **103 / 1,311 (`7.86%`)** test files appear byte-for-byte identically inside `Training` (plus `191` intra-train and `27` intra-test exact duplicates).
- **Perceptual Near-Duplicates (8×8 dHash):** `468` (`35.7%`) test images have Hamming distance `0` to a training image; **`1,028` (`78.4%`)** lie within Hamming distance `≤ 4` (adjacent slices or re-encoded crops from the same patient/volume).
- **Penultimate Embedding Similarity:** Median test→train max cosine similarity is **`0.9893`**, with `71.5%` exceeding `0.98`.
- **Leakage-Stratified Generalization Gap:** Test accuracy is **`98.54%`** on near-duplicates (`dHash ≤ 4`, `n=1,028`) but drops **`-3.13 pp` to `95.41%`** on the cleaner non-duplicate slice (`dHash > 4`, `n=283`)—a much more realistic estimate of true in-distribution generalization.

---

## 4. Diagnostic Performance, Calibration & Selective Prediction

Evaluating the committed checkpoint (`flask_server/model/CNN_model.pth`) on all `1,311` test scans yields `97.86%` accuracy (`1,283 / 1,311`), `0.9777` Macro F1, `0.99935` One-vs-Rest Macro AUROC, and `1.00000` Binary Tumor-vs-Healthy AUROC.

> [!NOTE]
> **Methodological Caveats on Splitting & Metric Reconciliation:** In `src/train.py`, `data/Testing` was monitored per epoch as `"Val Loss"` with no separate held-out validation split—meaning epoch/hyperparameter selection carried test-set feedback. Additionally, an earlier 40-epoch run logged `98.8%` test / `98.9%` train accuracy (a ~12-scan delta vs. the committed `97.86%` checkpoint, consistent with saving final epoch 40 weights vs. peak validation checkpoint under stochastic batching). All metrics below are strictly verified on the committed `CNN_model.pth`.

![Diagnostic Performance, Calibration Reliability and Selective Prediction](docs/images/cnn_evaluation_dashboard.png)

### Per-Class & Binary Screening Metrics

| Class | Support | Precision | Recall | F1-Score | OvR AUROC | OvR AUPRC | Error Breakdown (`28` total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Glioma (0)** | 300 | **100.00%** | 94.33% | 97.08% | 0.99951 | 0.99855 | 17 → Meningioma |
| **Meningioma (1)** | 306 | 93.44% | 97.71% | 95.53% | 0.99793 | 0.99422 | **7 → No Tumor (Clinical FNs)** |
| **No Tumor (2)** | 405 | 98.30% | **100.00%** | 99.14% | 0.99999 | 0.99998 | 0 errors (`0` false positives) |
| **Pituitary (3)** | 300 | **100.00%** | 98.67% | 99.33% | 0.99996 | 0.99987 | 4 → Meningioma |
| **Macro / Overall** | **1,311** | **97.93%** | **97.68%** | **97.77%** | **0.99935** | **0.99816** | **Binary Screening:** `99.23%` Sens · `100.00%` Spec |

### Calibration & Entropy-Gated Clinical Abstention

Despite training for 40 epochs without label smoothing or weight decay, the `Dropout(0.5)` classifier head preserves remarkably well-behaved probability calibration:
- **Raw Checkpoint:** `ECE = 0.93%` (15 bins), `NLL = 0.0619`, `Brier = 0.0301`.
- **5-Fold Stratified Out-of-Fold Temperature Scaling** (fitting $T$ via BFGS on 4 folds and evaluating strictly out-of-fold to prevent test leakage): $T^* = 1.29 \pm 0.11$, yielding `ECE = 0.92%`, `NLL = 0.0619`, `Brier = 0.0311` (confirming only mild logit over-sharpening).
- **Strong Error-Uncertainty Separation & Exact Binary AUROC (`1.000000`):** Mean raw confidence is **`98.84%`** on correct scans vs. **`73.62%`** on errors. Crucially, **6 of the 7 clinical false negatives (`Meningioma → No Tumor`) sit near the decision boundary (`51.2%–52.8%` calibrated probability for `No Tumor` vs. `39.7%–48.5%` for `Meningioma`)**, and the single most confident FN (`Te-me_0111.jpg`) peaks at `74.00%` raw (`70.1%` calibrated). Meanwhile, the *lowest*-confidence healthy scan in `notumor` scores `80.81%` raw—meaning `0` healthy scans overlap the FN probability range, which explains why Binary Tumor-vs-Healthy AUROC is an exact **`1.000000`** despite `7` `argmax` false negatives (a clean threshold gap that also reflects the Br35H cohort boundary identified in Section 3.1).
- **Selective Prediction Operating Point:** Deferring just the **3.5% highest-entropy scans** (`96.5%` automated coverage) to human radiologist review drives **clinical false negatives from `7 → 0`** (`100%` sensitivity & specificity on automated decisions) and lifts automated accuracy from `97.86%` to **`99.05%`**.

---

## 5. Block-4 Grad-CAM Error Forensics & Distribution-Shift Robustness

To inspect *how* the model fails rather than merely counting errors, I computed post-ReLU Block-4 (`6 × 6`, `120 × 120` RF) Grad-CAM maps on representative misclassifications and ran a 9-condition perturbation suite across all `1,311` test scans without retraining.

![Block-4 Grad-CAM Error Forensics and Distribution-Shift Stress Test](docs/images/cnn_failure_and_robustness.png)

### Failure-Mode Diagnosis
1. **Clinical False Negatives (`Te-me_0111.jpg`, `Te-me_0064.jpg`):** In both cases, an unmistakable focal mass is visible (superior midline meningioma in `Te-me_0111.jpg`; right temporal ring-enhancing mass in `Te-me_0064.jpg`), yet Grad-CAM for the predicted `No Tumor` class attends exclusively to the contralateral healthy cortex and skull boundary—missing the lesion entirely while producing borderline probabilities (`70.1%` and `52.3%`).
2. **Inter-Tumor Confusion & Extracranial Saliency (`Te-gl_0131.jpg`, `Te-gl_0242.jpg`, `Te-piTr_0002.jpg`):** Unlike the uncertain clinical FNs, inter-tumor errors (`17` Glioma → Meningioma, `4` Pituitary → Meningioma) are often **high-confidence** (`99.9%–100%`), reflecting genuine visual overlap between peripheral gliomas and extra-axial meningiomas on single 2D slices without 3D volumetric context. Equally telling, inspecting the Block-4 (`6 × 6`, `120 × 120` RF) Grad-CAM overlays on `Te-gl_0131.jpg` (Figure 2) and `Te-gl_0242.jpg` (Figure 4) shows hot activations spilling onto **extracranial / facial-nasal regions and skull borders** rather than focusing strictly inside the frontal lesion—direct visual evidence of coarse framing shortcuts that aligns with the `12%` border-blackout FN spike (`7 → 20`) below.
3. **Distribution-Shift Stress Test (`n=1,311`):**
   - **Invariant:** `JPEG Q=25` (`+0.15 pp`, `98.02%`) and `Horizontal Flip` (`+0.08 pp`, `97.94%`, FNs `7 → 5`).
   - **Mild Framing / Intensity Shift:** `Contrast -25%` (`-1.30 pp`), `Vertical Flip` (`-1.75 pp`), `Brightness +25%` (`-2.21 pp`, FNs `7 → 22`), and **`Outer 12% Border Blackout` (`-1.30 pp`, yet clinical FNs nearly triple from `7 → 20`)**—corroborating residual framing/border reliance on `notumor`.
   - **Catastrophic Failure Modes:** **`90° Rotation` (`-22.96 pp` → `74.90%`, `42` FNs)** confirms the `Flatten → fc1` head memorizes fixed spatial orientation rather than rotationally equivariant morphology; **`Gaussian Noise σ=0.20` (`-23.95 pp` → `73.91%`, `199` FNs)** exposes severe vulnerability to low-SNR MRI scanners.

---

## 6. Serving Architecture & Honest Assessment of the LLM Explainer

The application separates model inference (`flask_server/app.py`, served via Waitress on `:8000`) from the Streamlit UI (`streamlit_app/st_app.py`), routing positive tumor predictions to a local Ollama `qwen3:8b` model and stripping `<think>...</think>` reasoning tokens before display.

```mermaid
flowchart LR
    U["User Upload<br/>(JPG / PNG)"] --> ST["Streamlit UI<br/>st_app.py"]
    ST -->|"POST /predict (multipart)"| API["Waitress + Flask (:8000)<br/>app.py"]
    API --> CNN["PyTorch CNN_model.pth<br/>224×224 Norm → argmax + logits"]
    CNN -->|"pred & logits"| ST
    ST -->|"If pred != 2: POST /llm {tumortype}"| API
    API <--> OLL["Local Ollama<br/>qwen3:8b"]
    OLL -->|"Strip &lt;think&gt; block"| ST
```

### Critical Scope & Safety Limitations of `/llm`
In its current implementation, `/llm` is **a label-conditioned educational explainer, not a multimodal radiology report generator**: `flask_server/app.py` sends only the discrete predicted class string (`"Tumor prediction: {tumortype}\nExplain this tumor type in simple terms."`) to `qwen3:8b`—without passing the MRI scan, calibrated class probabilities, differential diagnosis (e.g., `52% No Tumor / 43% Meningioma`), or retrieved clinical guidelines. Upgrading this into a safe human-in-the-loop assistant requires: (1) returning temperature-calibrated softmax probabilities + entropy from `/predict`, (2) gating automated diagnoses behind the `96.5%`-coverage abstention threshold to flag borderline scans for specialist review, and (3) grounding LLM summaries against curated medical references (e.g., WHO CNS tumor classification) rather than open-ended generation.

---

## 7. Engineering Post-Mortem, Quickstart & Next-Iteration Roadmap

### Running Locally

```bash
git clone https://github.com/Thomasche69/CNNBraintumor.git && cd CNNBraintumor
pip install torch torchvision pillow flask waitress streamlit requests ollama
ollama pull qwen3:8b

# Terminal 1: Start Waitress API (from flask_server/ so relative model/ paths resolve)
cd flask_server && python app.py

# Terminal 2: Start Streamlit UI (from repo root)
streamlit run streamlit_app/st_app.py
```

### Concrete Code & Experimental Fixes Prioritized for v2

| Category | Finding in Current Commit | Concrete Fix / Next Experiment |
| :--- | :--- | :--- |
| **Reproducibility & Paths** | `src/train.py` hardcodes `../fullpipeline/data/...`; `src/utils.py` leaves `os.listdir()` unsorted with no extension filter and sets `shuffle=True` on test `DataLoader`; `src/__pycache__/*.pyc` is tracked in Git. | Parameterize paths via `argparse`, filter/sort image extensions, set `shuffle=False` for eval, remove tracked `.pyc` files, and add a `requirements.txt`. |
| **Serving Safety** | `flask_server/app.py` writes uploads to a shared `/tmp/uploaded.jpg` (concurrent race condition), omits `torch.no_grad()` and `weights_only=True`, and returns raw logits under JSON key `"probs"`. | Decode uploads in memory via `io.BytesIO`, wrap inference in `torch.inference_mode()`, return temperature-calibrated probabilities + entropy, and fix `modeltest.ipynb` port (`8080` → `8000`). |
| **Experimental Rigor (v2)** | Canonical Kaggle split leaks `103` exact + `1,028` near-duplicate slices; no separate validation fold; no controlled GAP/ResNet baseline. | Deduplicate via perceptual clustering + patient-grouped 70/15/15 split; remove CT/watermarked images; benchmark **Scratch CNN** vs. **GAP-Head CNN (~430K params)** vs. **Pretrained ResNet-18** with intensity/noise augmentation and single-channel per-scan normalization. |
