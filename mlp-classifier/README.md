# MLP Hand-Landmark Classifier

A scikit-learn Multi-Layer Perceptron classifier trained on hand-landmark features.

## Dataset

`data/dataset.csv` contains 2,641 samples. Each sample has 42 numeric landmark features (`x1, y1, ..., x21, y21`) and one `label` column covering digits `0-9` and letters `A-Z`.

## Method

- Stratified 80/20 train-test split (`random_state=42`)
- Label encoding for the 36 classes
- Feature standardization with `StandardScaler`
- `MLPClassifier` with hidden layers `(128, 64)` and `max_iter=500`
- Weighted accuracy, precision, recall, and F1-score
- Confusion-matrix visualization

## Run

From this folder:

```bash
python train_mlp.py
```

The script prints the evaluation metrics and displays the confusion matrix.
