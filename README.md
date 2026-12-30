# Animal Face Classifier (PyTorch CNN)

A custom PyTorch convolutional neural network trained from scratch on the **AFHQ (Animal Faces-HQ)** dataset to classify animal face images into three classes: **`cat`**, **`dog`**, and **`wild`**.

## Highlights

- **99.13% Test Accuracy** on AFHQ's official 1,500-image held-out validation split (`500` per class)
- **Lightweight Custom CNN:** `1,206,499` parameters (~4.6 MB checkpoint) using `BatchNorm2d`, Global Average Pooling (`AdaptiveAvgPool2d`), and `Dropout`
- **Ready-to-Run CLI:** Includes trained weights in `weights/best_animal_face_cnn.pth` and a standalone inference script (`src/predict.py`)

## Training Curves

![Training and Validation Loss and Accuracy](assets/training_curves.png)

## Evaluation Results

Evaluated on AFHQ's official `val/` split (1,500 images, never seen during training):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`cat`** | 0.99 | 1.00 | 1.00 | 500 |
| **`dog`** | 0.99 | 0.99 | 0.99 | 500 |
| **`wild`** | 0.99 | 0.98 | 0.99 | 500 |
| **Overall** | **0.99** | **0.99** | **0.99** | **1,500** |

**Confusion Matrix:**

| Actual \ Predicted | `cat` | `dog` | `wild` |
| :--- | :---: | :---: | :---: |
| **`cat`** | **498** | 1 | 1 |
| **`dog`** | 0 | **497** | 3 |
| **`wild`** | 3 | 5 | **492** |

## Model Architecture

- **Input:** `3 × 128 × 128` RGB images (aspect-ratio-preserving resize + center crop, ImageNet mean/std normalization)
- **Feature Extractor:** 4 double-convolution blocks (`3 → 32 → 64 → 128 → 256`), each consisting of:
  `Conv2d(3×3) → BatchNorm2d → ReLU → Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)`
- **Classifier Head:** `AdaptiveAvgPool2d((1, 1)) → Flatten → Dropout(0.3) → Linear(256, 128) → ReLU → Dropout(0.15) → Linear(128, 3)`
- **Training Recipe:** `AdamW (lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `CrossEntropyLoss(label_smoothing=0.05)`, 15 epochs, with `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(15°)`, `ColorJitter`, and `RandomErasing`.

## Repository Structure

```text
animal-face-classifier/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── assets/
│   └── training_curves.png        # Loss and accuracy curves across 15 epochs
├── notebooks/
│   └── animal_face.ipynb          # End-to-end training, evaluation, and inference notebook
├── src/
│   ├── __init__.py
│   ├── model.py                   # Reusable ConvBlock & Net PyTorch model definitions
│   └── predict.py                 # Command-line inference script
├── weights/
│   └── best_animal_face_cnn.pth   # Best trained checkpoint (4.6 MB)
└── samples/
    └── cat_sample.jpg             # Sample test image
```

## Quickstart (Inference)

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/Sagun4/animal-face-classifier.git
   cd animal-face-classifier
   pip install -r requirements.txt
   ```

2. Run inference on one or more images using the included checkpoint:
   ```bash
   python src/predict.py samples/cat_sample.jpg
   ```

   Example output:
   ```text
   samples/cat_sample.jpg -> cat (96.01%) | cat: 96.01%, dog: 1.74%, wild: 2.25%
   ```

   Optional flags:
   - `--model path/to/checkpoint.pth` — use a custom checkpoint file
   - `--cpu` — force CPU inference even when CUDA is available

## Retraining

The AFHQ dataset (~696 MB, 16,130 images) is excluded from Git via `.gitignore`.

1. Download **AFHQ (Animal Faces-HQ)** from the [StarGAN v2 repository](https://github.com/clovaai/stargan-v2) or [Kaggle](https://www.kaggle.com/datasets/andrewmvd/animal-faces).
2. Extract it so the folder structure matches:
   ```text
   data/afhq/
   ├── train/{cat,dog,wild}/
   └── val/{cat,dog,wild}/
   ```
3. Open and run `notebooks/animal_face.ipynb`.

## License & Dataset Attribution

- Code in this repository is released under the [MIT License](LICENSE).
- The **AFHQ** dataset is created by Clova AI Research (Choi et al., *StarGAN v2*, CVPR 2020) and is licensed under **CC BY-NC 4.0** (non-commercial use).
