# Pituitary Tumor MRI Classification

An exploratory deep learning project that classifies individual MRI images as **pituitary tumor** or **no tumor** using an ImageNet-pretrained EfficientNetV2B0. The [notebook](pituitary_tumor.ipynb) covers data exploration, duplicate removal, augmentation, transfer learning, fine-tuning, and evaluation of two classification heads.

This is a research and learning project. Its results do not establish suitability for clinical diagnosis or screening.

## Repository contents

| File | Purpose |
| --- | --- |
| `pituitary_tumor.ipynb` | Training and evaluation workflow, with saved outputs and plots |
| `brain-tumor-classification-mri.zip` | Dataset archive; extract before running the notebook |

The repository does not include exported trained model files or a standalone prediction application.

## Dataset

The notebook identifies its source as the Kaggle [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) dataset. The local archive contains 3,264 JPEG images across four classes:

| Class | Original Training folder | Original Testing folder | Used here |
| --- | ---: | ---: | --- |
| Glioma | 826 | 100 | No |
| Meningioma | 822 | 115 | No |
| Pituitary tumor | 827 | 74 | Yes |
| No tumor | 395 | 105 | Yes |
| **Total** | **2,870** | **394** | **1,401 images** |

### Duplicate removal and new splits

The notebook pools the two selected classes from the original Training and Testing folders. It groups files by SHA-256, rejects identical files with conflicting labels, and retains one representative per group. The saved output reports **1,198 unique images**, excluding **203 repeated copies**.

Within each class, unique groups are assigned to approximately 70% training, 15% validation, and 15% testing using seed `42`:

| Class | Training | Validation | Testing | Total |
| --- | ---: | ---: | ---: | ---: |
| No tumor | 246 | 52 | 54 | 352 |
| Pituitary tumor | 592 | 126 | 128 | 846 |
| **Total** | **838** | **178** | **182** | **1,198** |

The notebook audits the actual loader paths and reports zero byte-identical image overlap between splits. Its in-memory `image_split_manifest` records assignments for all source files. Original files remain in their source folders.

**These are newly created splits. The reported test results do not use Kaggle's original Testing folder as a separate benchmark.**

## Method

- **Inputs:** images resized to `224 × 224`, loaded as RGB, with batch size `16`. EfficientNetV2B0 handles preprocessing internally and receives pixel values in `[0, 255]`.
- **Training augmentation:** rotations up to 10 degrees, horizontal and vertical shifts up to 5%, zoom up to 10%, and random horizontal flips. Validation and testing use no random augmentation.
- **Backbone:** ImageNet-pretrained EfficientNetV2B0 with global average pooling.
- **Baseline head:** dropout (`0.3`) followed by one sigmoid output.
- **Dense head:** a 64-unit ReLU layer, dropout (`0.3`), and one sigmoid output.
- **Labels:** `0 = no_tumor`, `1 = pituitary_tumor`. Predictions at or above `0.5` are labeled pituitary tumor.

Both models use binary cross-entropy and the same two-stage schedule:

1. Train the head with the backbone frozen, using Adam at `1e-3` for up to 20 epochs. Early stopping monitors validation loss with patience `5` and restores the best weights.
2. Fine-tune the last 30 backbone layers while keeping batch normalization frozen, using Adam at `1e-5` for up to 15 epochs. Early stopping uses patience `4`.

The notebook compares the best validation loss from each phase and restores the better phase's weights before testing. The saved outputs select the **frozen-backbone phase for both models**. This selection happens in memory; the notebook does not save a model checkpoint to disk.

## Recorded results

The following values come from the notebook's saved outputs on the same 182-image test split, containing 128 pituitary images and 54 no-tumor images. They were not regenerated as part of writing this README.

| Metric | Baseline head | Dense (64, ReLU) head |
| --- | ---: | ---: |
| Accuracy | 96.15% | 99.45% |
| Tumor recall | 100.00% | 100.00% |
| Tumor miss rate | 0.00% | 0.00% |
| Specificity | 87.04% | 98.15% |
| ROC AUC | 0.9996 | 1.0000 |
| Binary cross-entropy loss | 0.0715 | 0.0162 |
| Missed tumor images | 0 / 128 | 0 / 128 |
| No-tumor images flagged as tumor | 7 / 54 | 1 / 54 |

The dense head correctly classified 181 of 182 images, compared with 175 for the baseline. This is one recorded run per architecture; it does not establish a statistically reliable advantage or guarantee detection of future tumors.

## Running the notebook

The notebook records Python `3.12.0` and installs TensorFlow `2.18.0`, NumPy `2.0.2`, Matplotlib `3.10.0`, Seaborn `0.13.2`, and pandas. Pandas and transitive dependency versions are not pinned.

1. Create and activate a virtual environment from the repository root. For PowerShell:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install jupyterlab ipykernel
   python -m ipykernel install --user --name pituitary-tumor --display-name "Pituitary Tumor"
   ```

2. Extract the included archive into `brain_tumor`:

   ```powershell
   Expand-Archive -LiteralPath .\brain-tumor-classification-mri.zip -DestinationPath .\brain_tumor
   ```

   The expected structure is:

   ```text
   brain_tumor/
     Training/
       no_tumor/
       pituitary_tumor/
       glioma_tumor/
       meningioma_tumor/
     Testing/
       no_tumor/
       pituitary_tumor/
       glioma_tumor/
       meningioma_tumor/
   ```

3. Run `jupyter lab`, open `pituitary_tumor.ipynb`, and select the **Pituitary Tumor** kernel.
4. Run the dependency installation cell, restart the kernel, then execute the remaining cells in order. Resolve any dependency conflicts before training.
5. The path cell checks `brain_tumor` and then `Vision3/brain_tumor`. Edit `parent_dir` if the extracted data is elsewhere. Google Colab users can mount Drive using the commented cell and set this path accordingly.

Internet access is needed for package installation and the initial ImageNet weight download. Training runs both architectures and produces image previews, split audits, training curves, confusion matrices, and evaluation tables.

The saved notebook output includes an `ml_dtypes` attribute error during baseline model construction, alongside later training results. A successful clean execution should be verified in the chosen environment before relying on reproducibility. The split seed is fixed, but the baseline does not set a global TensorFlow seed before model construction; exact metrics may differ between runs.

## Limitations of the data and evaluation

- **Restricted label set.** Glioma and meningioma images are excluded from training and testing. The model is only evaluated on pituitary tumor versus no tumor; it has no supported label for other tumors or abnormalities. A no-tumor prediction cannot establish that a scan is normal.
- **Patient independence is unverified.** The workflow uses image files and directory labels without patient identifiers. Different slices or scans from the same person could occur in multiple splits, making image-level results optimistic relative to evaluation on unseen patients.
- **Exact deduplication has limits.** File hashing removes byte-identical copies, but cannot identify re-encoded, resized, cropped, or otherwise similar images. Near-duplicate leakage remains possible.
- **Small, imbalanced sample.** There are 846 unique pituitary images and 352 unique no-tumor images. The test set has only 128 positive and 54 negative images. Its class proportions are not established as representative of a clinical population, and zero observed misses does not imply a zero future miss rate.
- **Limited provenance and subgroup assessment.** The notebook does not analyze patient demographics, scanner models, acquisition protocols, institutions, or how labels were clinically confirmed. Label quality, subgroup performance, and representativeness cannot be assessed from this workflow.
- **Two-dimensional JPEG inputs.** The model uses individual resized images, without full MRI volumes, DICOM metadata, or clinical history. Resizing may remove fine detail or distort image proportions. Performance on these files does not establish performance on complete examinations or small lesions.
- **Generalization is untested.** Training, validation, and testing all draw from the same downloaded collection. There is no independent hospital dataset or prospective evaluation. Acquisition and image presentation differences may affect predictions, and the model may learn collection-specific visual cues.
- **Limited statistical evidence.** Results cover one split and one recorded run per architecture, without cross-validation, confidence intervals, or repeated-seed comparisons. Both models are evaluated on the same test set; further model development using those results would require a fresh held-out evaluation.
- **Threshold and probability limitations.** The fixed `0.5` threshold is not validated for a clinical operating point, and probability calibration is not evaluated. High ROC AUC and recall on this sample do not establish clinical utility.

Further evaluation should include patient-level splitting, near-duplicate review, independently verified labels, external datasets, subgroup analysis, and uncertainty estimates before considering clinical use.
