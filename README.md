# Image Classification and Model Distillation

An academic machine learning course project independently completed and maintained by **Yixuan Huang**.

This repository focuses on image classification using deep learning models, including comparisons between classical convolutional architectures and the application of knowledge distillation techniques for lightweight model compression and performance preservation.

All source code, experiments, analysis, visualizations, and documentation in this repository were independently developed by the author for academic and educational purposes.

## Academic Notice

This repository is released for:

- personal learning,
- academic reference,
- non-commercial educational use.

Unauthorized plagiarism, redistribution without attribution, removal of authorship information, or submission of this project as original work by others is strictly prohibited.

Any use, modification, reference, or redistribution of this project or its derivative works must retain clear attribution to the original author.

## Project Overview

This project investigates and compares multiple deep learning models for image classification tasks:

- **SimpleCNN**
- **ResNet18**
- **Teacher-Student Distillation Framework**

The project further explores **knowledge distillation**, where a high-capacity teacher model transfers knowledge to a lightweight student model in order to achieve efficient inference while maintaining competitive classification performance.

## Requirements

The project uses the following Python libraries:

- `scikit-learn`
- `medmnist`
- `torchvision`
- `matplotlib`
- `seaborn`

Install all dependencies with:

```bash
pip install -r requirements.txt
````

## Training Results

### Accuracy Summary

| Model                     | Test Accuracy |
| ------------------------- | ------------- |
| SimpleCNN                 | 77.23%        |
| ResNet18                  | 81.91%        |
| Teacher CNN               | 98.81%        |
| Student (Distillation)    | 98.72%        |
| Student (No Distillation) | 98.64%        |

Knowledge distillation improves the student model performance from **98.64%** to **98.72%**, achieving performance very close to the teacher network.

### Final Training Loss

| Model                  | Final Training Loss |
| ---------------------- | ------------------- |
| SimpleCNN              | 0.2575              |
| ResNet18               | 0.1582              |
| Teacher CNN            | 0.0123              |
| Student (Distillation) | 0.1191              |
| Student (No Distill)   | 0.0193              |

## Model Analysis

### SimpleCNN

* Lightweight convolutional architecture
* Faster training and lower computational cost
* Lower classification performance on complex digit categories

### ResNet18

* Deeper residual network architecture
* Improved feature extraction capability
* Higher precision and recall across most classes

### Distilled Student Model

* Compact model with strong generalization performance
* Successfully preserves teacher knowledge through distillation
* Achieves near-teacher accuracy with significantly reduced complexity

## Conclusion

This project demonstrates:

* the effectiveness of convolutional neural networks for image classification;
* the performance advantages of residual architectures;
* the practical value of knowledge distillation for lightweight deployment scenarios.

Experimental results show that model distillation enables smaller models to maintain high classification accuracy while significantly reducing model complexity.

## License

This project is distributed under the:

ACADEMIC ATTRIBUTION AND RESTRICTED USE LICENSE
Version 1.0.0

See the `LICENSE` file for full license terms.

## Attribution

If you use, modify, reference, or redistribute this project or any substantial portion of it, you must provide clear attribution:

> Based on work by Yixuan Huang

## Author

Yixuan Huang
Email: `yixnhuang@gmail.com`
