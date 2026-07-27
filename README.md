# Histopathology Classification and Distillation

A pair of PyTorch image-classification experiments covering PathMNIST tissue
classification and MNIST knowledge distillation. The project compares compact
CNNs, ResNet18, and teacher-student training for accuracy and model efficiency.

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-success.svg)](#project-status)
[![Python](https://img.shields.io/badge/Python-PyTorch-informational.svg)](#requirements)

## Overview

The first experiment compares a simple convolutional network with ResNet18 on
PathMNIST, a histopathology image dataset distributed through MedMNIST. The
second experiment evaluates teacher-student knowledge distillation on MNIST,
comparing a distilled student with the same student architecture trained
without distillation.

These are separate experiments in the same repository. The reported PathMNIST
and MNIST results should not be interpreted as measurements from one shared
dataset or training pipeline.

## Experiments

### PathMNIST Classification

- Dataset: PathMNIST through MedMNIST.
- Models: SimpleCNN and ResNet18.
- Script: `CNN_ResNet_on_MedMNIST.py`.

| Model | Test Accuracy |
|---|---:|
| SimpleCNN | 77.23% |
| ResNet18 | 81.91% |

### MNIST Knowledge Distillation

- Dataset: MNIST through torchvision.
- Models: teacher CNN, distilled student, and independently trained student.
- Script: `teacher_student_distillation.py`.

| Model | Test Accuracy |
|---|---:|
| Teacher CNN | 98.81% |
| Student with distillation | 98.72% |
| Student without distillation | 98.64% |

The recorded experiment shows a small accuracy improvement for the distilled
student. Results may vary with environment, initialization, and training settings.

## Requirements

- Python 3
- PyTorch
- torchvision
- MedMNIST
- scikit-learn
- matplotlib
- seaborn

Install the listed dependencies with:

```bash
pip install -r requirements.txt
```

PyTorch must also be installed for the target operating system and accelerator.

## Usage

Run the experiments independently:

```bash
python CNN_ResNet_on_MedMNIST.py
python teacher_student_distillation.py
```

Both scripts download their respective datasets at runtime. Generated datasets,
checkpoints, and plots should remain outside version control.

## Project Status

Complete. The repository preserves the experiment code and recorded results for
educational and portfolio reference.

## License

Copyright 2025 Yixuan Huang

Distributed under the [MIT License](LICENSE). Dataset and framework components
remain under their respective licenses and terms.

## Contact

For questions or collaboration, use the contact details below or consult the
website for the latest information.

- Website: [yixuanhuang.com](https://yixuanhuang.com)
- Email: [yixnhuang@gmail.com](mailto:yixnhuang@gmail.com)
