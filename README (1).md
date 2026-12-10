# Breast Cancer Detection from Histopathology Images

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.0-FF6F00?logo=tensorflow&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask) ![Status](https://img.shields.io/badge/Status-Academic%20Research-blue)

A deep learning project for binary classification of breast histopathology images into **benign** and **malignant** tissue. The study compares a custom convolutional neural network (CNN), MobileNetV2 and ResNet50, exploring the trade-offs between predictive performance, computational efficiency and generalization at patch and slide levels.

> Developed for AIRE410 at Abu Dhabi University. This is an educational research prototype, not a clinically validated diagnostic system.

## Table of Contents

- [Objectives](#objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [System Workflow](#system-workflow)
- [Model Architectures](#model-architectures)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [Getting Started](#getting-started)
- [Web Application](#web-application)
- [Limitations and Future Work](#limitations-and-future-work)
- [Contributors](#contributors)
- [References](#references)

## Objectives

- Investigate deep learning for automated recognition of malignant breast tissue.
- Compare a CNN trained from scratch with lightweight and deeper transfer-learning architectures.
- Evaluate performance on individual image patches and aggregated slide predictions.
- Explore model interpretability through feature activation visualizations.
- Demonstrate image classification through a Flask-based web interface.

## Key Features

- Balanced sampling of 10,000 histopathology image patches.
- Image resizing, RGB conversion, normalization and data augmentation.
- Three CNN architectures evaluated experimentally.
- Hyperparameter tuning, early stopping and adaptive learning-rate reduction.
- Confusion matrices, ROC curves, precision-recall curves and sample predictions.
- Browser-based image upload and classification prototype.

## Technology Stack

| Technology                                     | Purpose                             |
|------------------------------------------------|-------------------------------------|
| Python                                         | Development and experimentation     |
| TensorFlow / Keras 2.19.0 (TensorFlow version) | Model training and inference        |
| OpenCV                                         | Image loading and preprocessing     |
| NumPy                                          | Numerical operations                |
| Scikit-learn                                   | Dataset splitting and evaluation    |
| Matplotlib, Seaborn                            | Performance visualization           |
| Flask, Werkzeug                                | Web application and upload handling |
| Google Colab                                   | Training environment                |
| Kaggle API                                     | Dataset acquisition                 |

## Dataset

**Source:** [Breast Histopathology Images — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)

The project uses a randomly selected balanced subset of H&E-stained breast tissue patches extracted from larger biopsy slides.

| Class     | Selected patches |
|-----------|-----------------:|
| Benign    |            5,000 |
| Malignant |            5,000 |
| **Total** |       **10,000** |

The report describes balanced training, validation and test partitions. The patch-level evaluation uses 1,000 images (500 per class). Exact training/validation proportions and random seeds are not specified.

### Preprocessing

- Resize images to 96 × 96 pixels for the baseline CNN and MobileNetV2; ResNet50 experiments used 224 × 224 inputs.
- Convert images to RGB and normalize pixel values to \[0, 1\] in the documented preprocessing pipeline.
- Apply moderate rotations, horizontal and vertical flips, shifts, zoom and contrast adjustments during training.

## System Workflow

``` mermaid
flowchart TD
    A[Kaggle histopathology dataset] --> B[Balanced sampling and preprocessing]
    B --> C[Training, validation and test partitions]
    C --> D[Baseline CNN]
    C --> E[MobileNetV2]
    C --> F[ResNet50]
    D --> G[Patch-level predictions]
    E --> G
    F --> G
    G --> H[Slide-level aggregation]
    G --> I[Performance evaluation]
    H --> I
    I --> J[Model comparison]
```

The workflow is a conceptual representation of the report, rather than a verified source-code dependency graph.

## Model Architectures

| Model        | Design                                                                                                                        | Observed behavior                                                                     |
|--------------|-------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| Baseline CNN | Convolution, ReLU, max pooling, dense classification and sigmoid output                                                       | Strong benign classification; misses more malignant patches than MobileNetV2          |
| MobileNetV2  | Pretrained backbone, inverted residuals, depthwise separable convolutions, global average pooling, dropout and sigmoid output | Balanced performance and lightweight computation                                      |
| ResNet50     | Deeper residual architecture, fine-tuned for classification                                                                   | High malignant sensitivity but many false positives and greater computational demands |

## Training Configuration

| Parameter               | Documented configuration                                         |
|-------------------------|------------------------------------------------------------------|
| Optimizer               | Adam (β1 = 0.9, β2 = 0.999)                                      |
| Learning rate           | 0.0001                                                           |
| Batch size              | 32                                                               |
| Early stopping patience | 4 epochs                                                         |
| ReduceLROnPlateau       | Patience 2, factor 0.5                                           |
| Baseline CNN dropout    | Approximately 0.4                                                |
| MobileNetV2 dropout     | Approximately 0.2                                                |
| ResNet50 dropout / L2   | 0.5 / 0.0001                                                     |
| Epoch observations      | Baseline CNN: 20–25; MobileNetV2: 30–40; ResNet50: 15 configured |
| Decision threshold      | 0.5 in reported patch evaluation                                 |

## Results

### Patch-level performance

| Model        |  Accuracy | Sensitivity | Specificity |    ROC-AUC | PR-AUC / AP |
|--------------|----------:|------------:|------------:|-----------:|------------:|
| Baseline CNN | **82.7%** |       77.0% |   **88.4%** | **0.9068** |      0.9035 |
| MobileNetV2  |     82.3% |       79.0% |       85.6% |     0.9062 |  **0.9132** |
| ResNet50     |     59.8% |   **96.6%** |       23.0% |     0.7830 |      0.7849 |

### Slide-level performance

| Model        | Accuracy | Sensitivity | Specificity | ROC-AUC |
|--------------|---------:|------------:|------------:|--------:|
| Baseline CNN |   62.16% |       50.8% |      91.67% |  0.8523 |
| MobileNetV2  |   63.71% |       52.4% |      93.06% |  0.8370 |

The report also evaluates ResNet50 at slide level, but provides conflicting accuracy figures (73.7% and 75.4%). Its reported sensitivity is approximately 96.7% and specificity 16.4%. The slide-level accuracy is therefore not included in the comparison table.

### Key Findings

- MobileNetV2 offers the preferred overall trade-off in the study, detecting 395 of 500 malignant test patches compared with 385 for the baseline CNN.
- The baseline CNN achieves slightly higher patch accuracy and ROC-AUC.
- ResNet50 detects 483 of 500 malignant patches but incorrectly flags 385 of 500 benign patches.
- Slide-level performance remains limited, particularly malignant sensitivity for the baseline CNN and MobileNetV2.

**Reporting note:** The report includes a second baseline experiment (82.2% patch accuracy) and some inconsistent metric labels. The main baseline/MobileNetV2 comparison above follows the primary results; ResNet50 patch sensitivity and specificity follow its confusion matrix and comparative analysis. These are reported experimental results, not independently reproduced benchmarks.

## Getting Started

The original source code and trained weights were not supplied with the report. The following is a suggested environment setup based on its documented dependencies, not a verified installation procedure.

### 1. Create a Python environment

``` bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

``` powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

``` bash
source .venv/bin/activate
```

### 2. Install dependencies

``` bash
pip install tensorflow==2.19.0 kaggle opencv-python numpy matplotlib scikit-learn python-docx seaborn flask werkzeug
```

### 3. Acquire the dataset

Configure Kaggle API credentials locally or through Colab, then run:

``` bash
kaggle datasets download -d paultimothymooney/breast-histopathology-images --unzip
```

Never commit `kaggle.json`, API tokens or other credentials to GitHub.

### 4. Train and evaluate

Once the original training notebooks or scripts are available, configure their dataset paths, prepare the balanced subset, train the models and generate the evaluation plots. Exact filenames and execution commands require the source repository.

## Web Application

The report describes a Flask prototype with image upload, model selection and classification output. Its documented entry point is `app.py`.

Once the application source and required trained weights are present, a typical local launch command is:

``` bash
python app.py
```

Open the local URL printed in the terminal. Upload a histopathology image, select an available model and view its predicted class. The report's UI screenshot and narrative differ on the available model names, so the actual options should be verified against the application code.

See Figure 4 (page 6) of the project report for the interface preview, and Figures 5–32 for the experimental visualizations.

## Limitations and Future Work

- Pre-cropped patches do not fully represent the variability of whole biopsy slides.
- Binary classification does not distinguish cancer grades or subtypes.
- Computational constraints limit experimentation with larger architectures.
- Patient-level separation of training and test data is not established in the report; potential leakage should be assessed before interpreting generalization.
- Future work includes multiclass grading, attention-based architectures, transformers, multiple-instance learning, stain normalization, domain adaptation and external validation using data from other hospitals.

## Contributors

**College of Engineering — Abu Dhabi University**

- Aliya Haider
- Horaya Ahmed Ahmed
- Salsabil Ahmed Ahmed

### Acknowledgements

Special thanks to Dr. Mohammad Ghazal and Eng. Maha Yaghi for their academic guidance, support and feedback throughout the project.

## References

1.  [Spanhol et al. — A Dataset for Breast Cancer Histopathological Image Classification](https://ieeexplore.ieee.org/document/7312934), 2016.
2.  [Araújo et al. — Classification of Breast Cancer Histology Images Using Convolutional Neural Networks](https://pubmed.ncbi.nlm.nih.gov/28570557/), 2017.
3.  [Sandler et al. — MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://www.computer.org/csdl/proceedings-article/cvpr/2018/642000e510/17D45Wuc32W), 2018.
4.  [Veta et al. — Assessment of Algorithms for Mitosis Detection in Breast Cancer Histopathology Images](https://www.sciencedirect.com/science/article/abs/pii/S1361841514001807), 2015.
5.  [Kaggle — Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images).

## License

No software license is specified in the supplied project report. Confirm permission and licensing before redistributing the source code, model weights or dataset.
