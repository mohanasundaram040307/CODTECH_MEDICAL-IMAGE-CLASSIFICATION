## Intern & Project Details
- Full Name: Mohanasundaram A
- Intern ID: CIS710
- No. of Weeks: 4 Weeks
- Project Name: Medical Image Classification
- Project Scope: End-to-end binary medical image classification pipeline (`NORMAL` vs. `PNEUMONIA`) using PyTorch and transfer learning with `DenseNet121`, class-imbalance handling via `pos_weight`, held-out test set evaluation, and Grad-CAM visual interpretability.

## Project Structure

```text
chest-xray-classifier/
├── src/
│   ├── inspect_data.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── gradcam.py
├── outputs/
│   ├── best_densenet121.pt
│   ├── confusion_matrix.png
│   └── gradcam_samples.png
└── README.md
```

## Dataset & Preprocessing

* Dataset: Pneumonia Radiography Dataset (`iamtanmayshukla/pneumonia-radiography-dataset` via `kagglehub`)
* Split Distribution:
* Train: 5,216 images (1,341 `NORMAL`, 3,875 `PNEUMONIA`)
* Validation: 16 images (8 `NORMAL`, 8 `PNEUMONIA`)
* Test: 485 images (234 `NORMAL`, 251 `PNEUMONIA`)


* Preprocessing & Augmentation: Verified zero corrupted files; converted single-channel grayscale (`L`) scans to `RGB`; resized to `224x224`; applied mild random rotation (`±7°`) during training and ImageNet normalization across splits.

## Model & Training Setup

* Backbone: Pretrained `DenseNet121` with a custom single-logit linear classification head (`nn.Linear(in_features, 1)`).
* Loss & Optimizer: `BCEWithLogitsLoss` with `pos_weight` (`neg_count / pos_count` on the training set) to address class imbalance (~2.89:1 `PNEUMONIA` to `NORMAL`), trained with `AdamW` (`lr=1e-4`, `weight_decay=1e-4`) for 5 epochs on CPU.
* Best Checkpoint: Saved to `outputs/best_densenet121.pt` (lowest validation loss `0.0135` at Epoch 5).

## Test Set Evaluation Results

Evaluated on all 485 held-out test images at threshold `0.5`:

* Accuracy: `0.8742`
* Precision: `0.8084`
* Recall (PNEUMONIA): `0.9920` (249/251 pneumonia cases detected; 2 false negatives; 59 false positives)
* F1 Score: `0.8909`
* ROC-AUC: `0.9554`

### Generated Outputs & Visuals

* Confusion Matrix: `outputs/confusion_matrix.png`
* Grad-CAM Visualizations: `outputs/gradcam_samples.png` (generated using activations and gradients from `model.features[-1]`)

## How to Run

1. Activate the virtual environment from the project root:
.venv\Scripts\activate

2. Navigate to `src` and run the pipeline steps:
cd src
python inspect_data.py
python train.py
python evaluate.py
python gradcam.py
