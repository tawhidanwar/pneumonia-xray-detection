# Final Project Report

**Title:** Explainable and Reliable Pneumonia Detection from Pediatric Chest X-Rays Using Transfer Learning
**Name:** Md. Tawhid Anwar · **Student ID:** 1000129281
**Program:** SICIP Machine Learning and Deep Learning Certification, BRAC University
**Domain:** Medical image analysis with deep learning
**Repository:** https://github.com/tawhidanwar/pneumonia-xray-detection

---

## 1. Introduction
Pneumonia is one of the main causes of death in children under five worldwide. Chest radiography is the most common tool for diagnosing it, but reading X-rays needs trained radiologists, who are scarce in many low-resource settings. Deep learning models trained on labelled X-rays can support clinicians by flagging likely pneumonia cases for faster review. For such a tool to be useful, it must be accurate, honestly evaluated, well calibrated and explainable.

## 2. Problem statement
Given a pediatric chest X-ray, predict whether it shows **pneumonia** or is **normal**, give a trustworthy probability, and show which image regions influenced the decision. The work also addresses two common weaknesses of projects on this dataset:
1. the original validation set has only 16 images, which is too small for model selection
2. random image-level splits can place images of the same patient in both training and test sets, which inflates the reported accuracy

## 3. Dataset
- **Source:** Kaggle, *Chest X-Ray Images (Pneumonia)* (Kermany et al., 2018), https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- **Size:** 5,856 JPEG images, NORMAL 1,583 and PNEUMONIA 4,273 (about 73% positive)
- **Population:** children aged 1 to 5, Guangzhou Women and Children's Medical Center
- **Download:** automatic with `kagglehub` (`src/data_download.py`). No data is stored in the repository.
- **Patient-grouped re-split:** patient IDs are taken from file names, and `StratifiedGroupKFold` produces about 70/15/15 train/val/test splits with the same class ratio and no patient overlap.

| Split | NORMAL | PNEUMONIA | Total | Patients |
|---|---|---|---|---|
| Train | | | | |
| Validation | | | | |
| Test | | | | |

## 4. Methodology
**Preprocessing.** Images are converted to grayscale, resized once (shorter side 256 px) for fast loading, then turned into 3-channel 224×224 tensors with ImageNet normalization.

**Augmentation (training only).** Random resized crop (scale 0.8 to 1.0), rotation of ±10°, and brightness/contrast jitter. Horizontal flips are not used, because they change the anatomy (the heart would appear on the right).

**Models (transfer learning).** ResNet50, DenseNet121 and EfficientNet-B0 with ImageNet weights. Each classifier head is replaced with Dropout(0.3) followed by a 2-class linear layer. The whole network is fine-tuned.

**Training.** Class-weighted cross-entropy (weights inversely proportional to class frequency), AdamW (backbone LR 1e-4, head LR 1e-3, weight decay 1e-4), cosine LR schedule, batch size 32, mixed precision, up to 12 epochs with early stopping (patience 3) on validation ROC-AUC. The best checkpoint is kept.

**Calibration and threshold.** Temperature scaling is fitted on validation logits. The decision threshold is chosen on validation with Youden's J statistic. The test set is used only once, for the final evaluation.

**Explainability.** Grad-CAM on the last convolutional block (ResNet `layer4`, DenseNet and EfficientNet `features`) highlights the regions that push the prediction towards pneumonia.

## 5. MLflow experiments
All runs are logged to the MLflow experiment `pneumonia-xray-transfer-learning` (folder `mlruns/`).

| Run | Setting |
|---|---|
| resnet50 | ResNet50, 23.5M parameters |
| densenet121 | DenseNet121, 7.0M parameters |
| efficientnet_b0 | EfficientNet-B0, 4.0M parameters |
| model-comparison | Evaluation run: comparison table and Grad-CAM figures |

Each training run logs its hyperparameters, per-epoch training and validation metrics, final test metrics (calibrated and raw), plots (training curves, confusion matrix, ROC, calibration), and the model checkpoint.

*[Insert screenshot: MLflow runs table]*
*[Insert screenshot: MLflow metric charts]*

## 6. Results
**Test set** (calibrated, validation-selected threshold):

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | ECE |
|---|---|---|---|---|---|---|---|---|
| ResNet50 | | | | | | | | |
| DenseNet121 | | | | | | | | |
| EfficientNet-B0 | | | | | | | | |

*[Insert: comparison_roc_calibration.png, comparison_metrics.png, confusion matrix of best model]*

**Discussion.** *(to complete with numbers)* The best model by validation ROC-AUC was **…**, which reached test ROC-AUC … and recall … . Temperature scaling reduced ECE from … to … . Grad-CAM shows that most correct pneumonia predictions focus on the lung fields, while some errors focus on … .

## 7. Prediction pipeline
1. The user uploads a JPEG/PNG chest X-ray in the Streamlit app (`app/app.py`).
2. The image is converted to RGB, resized to 224 px, center-cropped and normalized (`src/predict.py`).
3. The best model (`models/best_model.pt`, fp16 weights with metadata) produces logits.
4. The logits are divided by the learned temperature and passed through softmax. The class is chosen with the validation-tuned threshold.
5. Grad-CAM is computed and overlaid on the image.
6. The app shows the predicted class, confidence, both probabilities and the heatmap.

The same pipeline is available from the command line: `python src/predict.py --input image.jpeg --cam out.png`.

*[Insert screenshot: app prediction with Grad-CAM]*

## 8. Docker setup
The app runs from a `python:3.11-slim` image with **CPU-only PyTorch**, so it runs on any machine without a GPU. The image contains only the source code, the app, the config and the exported best model (`.dockerignore` excludes data, MLflow runs and notebooks). Streamlit listens on port 8501.

```bash
docker build -t pneumonia-xray-app:1.0 .
docker run -p 8501:8501 pneumonia-xray-app:1.0
```

*[Insert screenshot: docker run output and browser at localhost:8501]*

## 9. Limitations
- Data from a single hospital, pediatric patients only, so generalization is unknown.
- Image-level labels only. Grad-CAM can be checked visually but not measured.
- Grad-CAM gives coarse localization.
- Possible shortcut learning from text markers or acquisition artifacts.
- Binary classification only (bacterial and viral are merged).
- No external or clinical validation. This is not a medical device.

## 10. Future work
- External validation on other datasets and hospitals.
- Lung segmentation as a preprocessing step to reduce shortcuts.
- Three-class classification (normal, bacterial, viral).
- Systematic hyperparameter optimization (e.g., Optuna) tracked in MLflow.
- Uncertainty estimation to refer low-confidence cases to a radiologist.

## 11. Conclusion
This project built a complete and reproducible pipeline for pediatric pneumonia detection: automatic data download, a leakage-free patient-grouped split, transfer learning with three CNN backbones, MLflow tracking, calibration, Grad-CAM explanations, and a Dockerized upload app. *(Add one sentence with the best model and its key result.)*

## References
1. Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.
2. He, K., et al. (2016). Deep residual learning for image recognition. *CVPR*.
3. Huang, G., et al. (2017). Densely connected convolutional networks. *CVPR*.
4. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
5. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
6. Guo, C., et al. (2017). On calibration of modern neural networks. *ICML*.
