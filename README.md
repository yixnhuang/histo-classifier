# Histopathology Classification and Distillation

Two small, self-contained PyTorch experiments: a compact CNN against a
fine-tuned ResNet18 on PathMNIST histopathology tiles, and teacher–student
knowledge distillation on MNIST. Each is one script, runs end to end, and
downloads its own data.

[![License](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-success.svg)](#project-status)
[![Python](https://img.shields.io/badge/Python-PyTorch-informational.svg)](#requirements)

## Overview

Two separate experiments that share a repository. They do not share a dataset,
a model or a training pipeline.

- `CNN_ResNet_on_MedMNIST.py` — does architecture capacity help on a small
  medical-imaging benchmark? Trains a two-block CNN and an ImageNet-pretrained
  ResNet18 on PathMNIST for 5 epochs each and compares test accuracy, confusion
  matrices and per-class reports.
- `teacher_student_distillation.py` — does distillation help a small network?
  Trains a teacher CNN on MNIST, then trains a half-width student twice — once
  with a distillation loss against the teacher, once without — and compares.

## Results

PathMNIST, 5 epochs, Adam at 1e-3:

| Model | Test accuracy |
| --- | ---: |
| SimpleCNN | 77.23% |
| ResNet18 (ImageNet-pretrained) | 81.91% |

MNIST distillation, 5 epochs each, Adam at 1e-3, `T = 5`, `alpha = 0.7`. The
distillation term is the KL divergence between the student's and the teacher's
temperature-softened output distributions:

| Model | Test accuracy |
| --- | ---: |
| Teacher CNN (1.20 M parameters) | 98.81% |
| Student, with distillation (0.30 M) | 98.72% |
| Student, no distillation (0.30 M) | 98.64% |

## Requirements

Python 3, plus:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists `torch`, `torchvision`, `medmnist`, `scikit-learn`,
`matplotlib` and `seaborn`, unpinned. Install PyTorch for your own platform and
accelerator first if you need a specific build. Both scripts pick up CUDA
automatically when it is available and fall back to CPU.

## Usage

```bash
python CNN_ResNet_on_MedMNIST.py
python teacher_student_distillation.py
```

Each script downloads its dataset on first run — PathMNIST through MedMNIST,
MNIST through torchvision — into the working directory. Neither takes command
line arguments; hyperparameters are literals near the top of each file. The
PathMNIST script opens matplotlib windows and blocks on them, so run it
somewhere with a display or change `plt.show()` to `plt.savefig(...)`.

Downloaded datasets, checkpoints and plots are ignored by Git.

## Project Status

Complete. Two finished experiments, each small enough to read in full.

## License

Copyright 2025 Yixuan Huang

This project is open source under the [GNU Affero General Public License,
version 3 or any later version](LICENSE). You may use, change, and share it.
Whoever passes on a changed version, or lets others use one over a network, has
to offer its source under the same license.

PathMNIST, MedMNIST, MNIST and PyTorch remain under their own licenses and
citation requirements — if you use MedMNIST in published work, cite it as its
authors ask.

## Contact

- Website: [yixuanhuang.com](https://yixuanhuang.com)
- Email: [yixuan@yixuanhuang.com](mailto:yixuan@yixuanhuang.com)
