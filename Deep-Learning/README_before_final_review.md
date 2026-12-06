# AI303 - Deep Learning-Based Potato Leaf Disease Detection and Classification

## 1. Project Overview

This project applies deep learning and neural networks to detect and classify potato leaf diseases from images.

The system classifies potato leaves into three categories:

- Early_Blight
- Healthy
- Late_Blight

The project aims to support early disease identification and help reduce agricultural losses.

## 2. Research Paper

The project is related to the following 2025 research paper:

**Title:** A dual-branch model combining convolution and vision transformer for crop disease classification

**Authors:** Qingduan Meng, Jiadong Guo, Hui Zhang, Yaoqi Zhou, Xiaoling Zhang

**Publication:** PLOS ONE, April 24, 2025

**DOI:** 10.1371/journal.pone.0321753

**Paper link:**
https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0321753

The project implements and compares multiple neural network architectures. The dual-branch implementation is an experimental approximation and not an exact reproduction of the paper architecture.

## 3. Dataset

The dataset contains potato leaf images organized into three classes.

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

All 4072 images passed the image integrity check.

**Dataset note:** The local dataset contains 4072 images. The selected paper reports 4062 images, including 1414 Late Blight images. This difference of 10 images should be documented when comparing the project results with the paper.

## 4. Neural Network Models

Four architectures were implemented and evaluated:

1. Custom CNN
2. ResNet18
3. MobileNetV2
4. Dual-Branch CNN and Vision Transformer

The dual-branch experiment uses frozen CNN and Vision Transformer feature extractors, with a trainable classification head. It should therefore be described as a feature-extraction experiment.

## 5. Experimental Setup

- Python: 3.13.7
- Framework: PyTorch
- Image size: 160 x 160 for Custom CNN, ResNet18 and MobileNetV2 evaluation
- Image size: 224 x 224 for Dual-Branch evaluation
- Number of classes: 3
- Device: CUDA GPU when available, otherwise CPU
- Data loading workers: 0

Training and validation transformations include resizing and data augmentation for the training set. Evaluation uses resizing and normalization.

## 6. Test Results

The following results were obtained on the 405-image test set.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 97.28% | 97.30% | 97.28% | 97.29% |
| ResNet18 | 97.53% | 97.63% | 97.53% | 97.53% |
| MobileNetV2 | 98.77% | 98.79% | 98.77% | 98.77% |
| Dual-Branch | 97.04% | 97.16% | 97.04% | 97.04% |

MobileNetV2 achieved the highest test accuracy among the four implemented models.

These are project test results and should not be presented as a direct reproduction of the research paper's experimental results.

## 7. Evaluation Metrics

The project evaluates model performance using:

- Test Loss
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Per-class Classification Report

The evaluation results are saved under `outputs/results/`.

## 8. Project Structure

```text
AI303_Potato_Disease_Project/
├── configs/
├── data/
│   └── raw/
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

Make sure the dataset is placed in:

```text
data/raw/original_dataset/
```

## 10. Running Evaluation

Run the evaluation scripts from the project root:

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

Model checkpoints are stored in:

```text
outputs/checkpoints/
```

## 11. Tests

Run the dataset tests:

```powershell
python -m unittest tests.test_dataset -v
```

Run the model tests:

```powershell
python -m unittest tests.test_models -v
```

## 12. Limitations

- The dataset contains a limited number of images and only three classes.
- Performance on external images may differ from performance on the provided test set.
- The dual-branch experiment is an approximation and does not reproduce the complete paper architecture.
- Dataset image counts differ slightly from the counts reported in the selected paper.

## 13. Conclusion

This project compares four deep learning architectures for potato leaf disease classification.

MobileNetV2 achieved the best test accuracy of 98.77% among the implemented models. The results demonstrate the potential of deep learning for automated plant disease classification.
