"""Train an MLP classifier on hand-landmark features.

The dataset contains 42 landmark coordinates per sample and a label
covering digits 0-9 and letters A-Z. The script standardizes the
features, trains an MLPClassifier, prints weighted evaluation metrics,
and displays a confusion matrix.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "dataset.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    features = df.drop("label", axis=1)
    labels = df["label"]

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_labels,
        test_size=0.2,
        random_state=42,
        stratify=encoded_labels,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=500,
        random_state=42,
    )
    model.fit(x_train_scaled, y_train)

    predictions = model.predict(x_test_scaled)

    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(
        "Precision: "
        f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )
    print(
        "Recall:    "
        f"{recall_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )
    print(
        "F1-Score:  "
        f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}"
    )

    matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(12, 10))
    sns.heatmap(matrix, annot=False, cmap="Blues", fmt="g")
    plt.title("Confusion Matrix for MLP Classifier")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
