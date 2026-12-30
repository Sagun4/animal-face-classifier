# Animal Face Classifier (PyTorch CNN)

A custom PyTorch convolutional neural network trained from scratch on the **AFHQ (Animal Faces-HQ)** dataset to classify images into three categories: **`cat`**, **`dog`**, and **`wild`**.

## Model Architecture

- **Input:** `3 × 128 × 128` RGB images (normalized with ImageNet mean/std)
- **Backbone:** 4 double-convolution blocks (`3 → 32 → 64 → 128 → 256`), each using `Conv2d → BatchNorm2d → ReLU → Conv2d → BatchNorm2d → ReLU → MaxPool2d`
- **Head:** `AdaptiveAvgPool2d((1, 1)) → Flatten → Dropout(0.3) → Linear(256, 128) → ReLU → Dropout(0.15) → Linear(128, 3)`
- **Total Parameters:** `1,206,499` (~4.6 MB checkpoint)
- **Training Setup:** `AdamW (lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `CrossEntropyLoss(label_smoothing=0.05)`, 15 epochs, data augmentations (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`, `RandomErasing`).

## Results

Evaluated on AFHQ's official 1,500-image validation split (`500` per class), held out as the test set:

| Metric | Score |
| :--- | :---: |
| **Test Accuracy** | **99.13%** (1,487 / 1,500) |
| **Test Loss** | **0.1925** |
| **Cat F1 / Recall** | 1.00 / 99.6% (498 / 500) |
| **Dog F1 / Recall** | 0.99 / 99.4% (497 / 500) |
| **Wild F1 / Recall** | 0.99 / 98.4% (492 / 500) |

## Repository Structure

```text
animal-face-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── animal_face.ipynb          # Training, evaluation, and plotting notebook
├── src/
│   ├── model.py                   # ConvBlock & Net PyTorch model definitions
│   └── predict.py                 # CLI inference script
├── weights/
│   └── best_animal_face_cnn.pth   # Best trained checkpoint
└── samples/
    ├── cat_sample.jpg
    └── dog_sample.png
```

## Quickstart (Inference)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run prediction using the included checkpoint:
   ```bash
   python src/predict.py samples/cat_sample.jpg samples/dog_sample.png
   ```
   Optional flags: `--model path/to/weights.pth`, `--cpu`.

## Retraining

The AFHQ dataset (~696 MB, 16,130 images) is excluded from Git via `.gitignore`. To retrain:

1. Download the AFHQ dataset and place it at:
   ```text
   data/afhq/
   ├── train/{cat,dog,wild}/
   └── val/{cat,dog,wild}/
   ```
2. Open and run `notebooks/animal_face.ipynb`.
