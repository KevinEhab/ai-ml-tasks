# CIFAR-10 Fully Connected Neural Network

A PyTorch fully connected neural network trained and evaluated on the CIFAR-10 image classification dataset.

![CIFAR-10 cover](images/01_cover.png)

## Preview

![Training loss and accuracy](images/02_training_loss_accuracy.png)

![Confusion matrix](images/03_confusion_matrix.png)

![Class distribution](images/04_class_distribution.png)

![Per-class accuracy](images/05_per_class_accuracy.png)

## Model

```text
Input: 32 x 32 x 3 image
Flatten: 3072 features
Hidden layer 1: 1024 units + ReLU
Hidden layer 2: 512 units + ReLU
Output: 10 classes
```

Training uses Adam (`lr=0.001`), CrossEntropy loss, batch size 64, and 15 epochs.

## Results

| Metric | Value |
|---|---:|
| Final training loss | 0.5225 |
| Training accuracy | 81.61% |
| Test loss | 2.0951 |
| Test accuracy | 52.96% |

Per-class accuracy highlights:

- Best: ship (67.7%), car (67.5%), frog (65.9%)
- Hardest: cat (30.5%), bird (40.2%), dog (43.4%)
- Most common confusion: cat predicted as dog (251 times)

## Analysis

The notebook includes class-distribution checks, sample images, training loss/accuracy curves, a confusion matrix, per-class accuracy, and an overfitting discussion. The large train/test gap shows why convolutional networks usually perform better on images: flattening removes spatial structure that CNN filters can exploit.

## Run

```bash
jupyter notebook CIFAR10_FullyConnectedNN.ipynb
```

CIFAR-10 is downloaded automatically by `torchvision` into `./data` on first run.
