"""Feature standardization and BMI calculation with NumPy."""

import numpy as np


def main() -> None:
    # Columns: age, height (cm), weight (kg)
    features = np.array([
        [20, 170, 65],
        [25, 180, 80],
        [30, 175, 75],
        [22, 165, 55],
        [40, 190, 95],
    ], dtype=float)

    mean = np.mean(features, axis=0)
    print("Mean:")
    print(np.round(mean, 2))

    std = np.std(features, axis=0)
    print("\nStandard deviation:")
    print(np.round(std, 2))

    standardized = (features - mean) / std
    print("\nStandardized dataset:")
    print(np.round(standardized, 2))

    print("\nLargest value for each feature:")
    print(np.max(features, axis=0))

    height_m = features[:, 1] / 100
    weight_kg = features[:, 2]
    bmi = weight_kg / (height_m ** 2)

    print("\nBMI:")
    print(np.round(bmi, 2))


if __name__ == "__main__":
    main()
