# AI303 - Deep Learning-Based Potato Leaf Disease Detection and Classification

## 1. Project Overview

This project applies deep learning and neural networks to classify potato leaf images into three categories:

- Early_Blight
- Healthy
- Late_Blight

The goal is to support early disease identification and help reduce agricultural losses.

## 2. Research Paper

The project is based on the following 2025 research paper:

**Title:** A dual-branch model combining convolution and vision transformer for crop disease classification

**Authors:** Qingduan Meng, Jiadong Guo, Hui Zhang, Yaoqi Zhou, Xiaoling Zhang

**Publication:** PLOS ONE, April 24, 2025

**DOI:** 10.1371/journal.pone.0321753

**Paper link:**
https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0321753

Four neural network architectures are implemented and compared. The Dual-Branch model in this project is an experimental approximation inspired by the paper; it is not an exact reproduction of the complete proposed architecture.

## 3. Dataset

The dataset contains potato leaf images organized into three classes and three splits.

### Dataset structure

```text
data/
└── raw/
    └── original_dataset/
        ├── Training/
        │   ├── Early_Blight/
        │   ├── Healthy/
        │   └── Late_Blight/
        ├── Validation/
        │   ├── Early_Blight/
        │   ├── Healthy/
        │   └── Late_Blight/
        └── Testing/
            ├── Early_Blight/
            ├── Healthy/
            └── Late_Blight/
```

### Dataset distribution

| Split | Early Blight | Healthy | Late Blight | Total |
|---|---:|---:|---:|---:|
| Training | 1303 | 816 | 1132 | 3251 |
| Validation | 163 | 102 | 151 | 416 |
| Testing | 162 | 102 | 141 | 405 |
| **Total** | **1628** | **1020** | **1424** | **4072** |

All 4,072 images passed the image integrity check.

**Dataset discrepancy:** The local dataset contains 4,072 images, while the selected paper reports 4,062 images, including 1,414 Late Blight images. The difference is 10 images. This discrepancy is documented and should be considered when comparing results with the paper.

## 4. Implemented Models

The project implements and evaluates four architectures:

1. Custom CNN
2. ResNet18
3. MobileNetV2
4. Dual-Branch CNN and Vision Transformer

The Dual-Branch experiment uses frozen CNN and Vision Transformer feature extractors and trains a classification head. It is therefore a frozen-feature-extraction experiment, not a full end-to-end reproduction of the paper's architecture or training procedure.

## 5. Experimental Setup

- **Python:** 3.13.7
- **Deep learning framework:** PyTorch
- **Number of classes:** 3
- **Device:** CUDA GPU when available; otherwise CPU
- **Data loading workers:** 0

### Image sizes

| Model | Training image size | Evaluation image size |
|---|---:|---:|
| Custom CNN | 224 × 224 | 160 × 160 |
| ResNet18 | 160 × 160 | 160 × 160 |
| MobileNetV2 | 160 × 160 | 160 × 160 |
| Dual-Branch | 224 × 224 | 224 × 224 |

**Important:** Custom CNN was trained using 224 × 224 images but evaluated using 160 × 160 images. This difference is a methodological limitation and should be considered when interpreting its result.

Training transformations include resizing and data augmentation. Evaluation transformations include resizing and normalization.

The `config.yaml` file documents project settings, but the current training scripts define their own configurations and do not automatically load this YAML file. Therefore, the actual experiment settings are determined by the corresponding training scripts.

## 6. Test Results

All four models were evaluated on the same test split containing 405 images.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 97.28% | 97.30% | 97.28% | 97.29% |
| ResNet18 | 97.53% | 97.63% | 97.53% | 97.53% |
| MobileNetV2 | **98.77%** | **98.79%** | **98.77%** | **98.77%** |
| Dual-Branch | 97.04% | 97.16% | 97.04% | 97.04% |

MobileNetV2 achieved the highest test accuracy, correctly classifying 400 out of 405 test images.

### Comparison with the research paper

The selected paper reports 98.78% accuracy for its proposed model on the Potato Leaf dataset.

| Experiment | Accuracy |
|---|---:|
| Research paper proposed model | 98.78% |
| Project MobileNetV2 | 98.77% |

The difference is 0.01 percentage points. However, this is not a direct or controlled comparison: the model architectures, training procedures, and dataset image counts are not identical. The project result should not be described as reproducing or matching the paper's experiment.

## 7. Evaluation Metrics

The project uses the following evaluation measures:

- Test Loss
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Per-class Classification Report

Evaluation files are saved in `outputs/results/`.

For each model, the results include:
- Test metrics CSV
- Classification report CSV
- Confusion matrix PNG

## 8. Project Structure

```text
AI303_Potato_Disease_Project/
├── data/
│   └── raw/
│       └── original_dataset/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_experiments.ipynb
├── outputs/
│   ├── checkpoints/
│   └── results/
├── src/
│   ├── datasets/
│   ├── evaluation/
│   ├── models/
│   ├── training/
│   └── utils/
├── tests/
├── config.yaml
├── main.py
├── evaluate.py
├── evaluate_resnet18.py
├── evaluate_mobilenetv2.py
├── evaluate_dual_branch.py
├── predict.py
├── train.py
├── requirements.txt
└── README.md
```

## 9. Environment Setup

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the dataset in:

```text
data/raw/original_dataset/
```

## 10. Running the Project

Run commands from the project root with the virtual environment activated.

### Display project information

```powershell
python main.py info
```

### Evaluate individual models

```powershell
python main.py evaluate --model custom_cnn
python main.py evaluate --model resnet18
python main.py evaluate --model mobilenetv2
python main.py evaluate --model dual_branch
```

Alternatively, run the evaluation scripts directly:

```powershell
python evaluate.py
python evaluate_resnet18.py
python evaluate_mobilenetv2.py
python evaluate_dual_branch.py
```

Evaluation outputs are saved in:

```text
outputs/results/
```

Trained model checkpoints are stored in:

```text
outputs/checkpoints/
```

### Prediction

To classify an image using the MobileNetV2 model:

```powershell
python main.py predict --image "data/raw/original_dataset/Testing/Early_Blight/Early_Blight_1.jpg"
```

The prediction command reports the predicted class, confidence, and class probabilities.

### Training note

Training through `main.py` is currently disabled to protect the existing trained checkpoints. The dedicated training scripts contain model-specific configurations. Review their settings and output paths before starting another training run.

## 11. Tests

Run dataset tests:

```powershell
python -m unittest tests.test_dataset -v
```

Run model tests:

```powershell
python -m unittest tests.test_models -v
```

The dataset and model test suites each passed during project validation.

## 12. Limitations

- The dataset contains a limited number of images and only three classes.
- Performance on external images may differ from performance on the provided test set.
- Custom CNN training and evaluation use different image sizes.
- The Dual-Branch implementation is an approximation and does not reproduce the complete paper architecture or training procedure.
- The local dataset contains 10 more images than the count reported in the selected paper.
- The project configuration YAML is not automatically loaded by the current training scripts.

## 13. Conclusion

This project compares four deep learning architectures for potato leaf disease classification.

MobileNetV2 achieved the best test accuracy of 98.77% on the 405-image test set. The experiments demonstrate the potential of deep learning for automated plant disease classification, while also highlighting the importance of consistent experimental settings and careful comparisons with published research.

