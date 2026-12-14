# AI & Machine Learning Portfolio Tasks

**By Kevin Ihab Maher**

A curated collection of AI and machine-learning practice projects, organized from NumPy fundamentals to classical machine learning and deep learning with PyTorch.

## Featured project

### CIFAR-10 Fully Connected Neural Network

A PyTorch neural network trained on the CIFAR-10 image dataset with full evaluation and error analysis.

- Architecture: `3072 -> 1024 -> 512 -> 10`
- Training: 15 epochs, Adam optimizer, CrossEntropy loss
- Training accuracy: **81.61%**
- Test accuracy: **52.96%**
- Best classes: ship (**67.7%**) and car (**67.5%**)
- Hardest classes: cat (**30.5%**) and bird (**40.2%**)
- Key finding: the 28.65-point train/test gap shows overfitting, expected for a fully connected model that flattens raw pixels without convolutional features or regularization.

Notebook: [`cifar10-neural-network/CIFAR10_FullyConnectedNN.ipynb`](cifar10-neural-network/CIFAR10_FullyConnectedNN.ipynb)

## Projects

| Project | Folder | Skills demonstrated |
|---|---|---|
| CIFAR-10 neural network | `cifar10-neural-network/` | PyTorch, neural networks, training loops, confusion matrix, per-class analysis |
| MLP hand-landmark classifier | `mlp-classifier/` | Scikit-learn, MLPClassifier, scaling, stratified split, weighted metrics |
| Student scores analysis | `numpy-basics/` | NumPy arrays, axis operations, filtering, min-max normalization |
| Feature standardization & BMI | `numpy-basics/` | Standardization, descriptive statistics, derived features |
| Image processing basics | `numpy-basics/` | Thresholding, brightening, cropping, flipping, blur filtering |

## Repository structure

```text
ai-ml-tasks/
├── cifar10-neural-network/
│   ├── CIFAR10_FullyConnectedNN.ipynb
│   └── README.md
├── mlp-classifier/
│   ├── data/
│   │   └── dataset.csv
│   ├── train_mlp.py
│   └── README.md
├── numpy-basics/
│   ├── student_scores_analysis.py
│   ├── feature_standardization_bmi.py
│   ├── image_processing_basics.py
│   └── README.md
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

Clone the repository and install the dependencies:

```bash
git clone https://github.com/KevinEhab/ai-ml-tasks.git
cd ai-ml-tasks
pip install -r requirements.txt
```

Run the NumPy examples:

```bash
python numpy-basics/student_scores_analysis.py
python numpy-basics/feature_standardization_bmi.py
python numpy-basics/image_processing_basics.py
```

Train the MLP classifier:

```bash
cd mlp-classifier
python train_mlp.py
```

Open the CIFAR-10 notebook:

```bash
jupyter notebook cifar10-neural-network/CIFAR10_FullyConnectedNN.ipynb
```

The CIFAR-10 dataset is downloaded automatically by `torchvision` on first run and is not stored in this repository.

## Tools

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, PyTorch, Torchvision.

## License

This project is available under the MIT License. See [`LICENSE`](LICENSE).
