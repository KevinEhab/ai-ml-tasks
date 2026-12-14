"""Basic grayscale image processing with NumPy arrays."""

import numpy as np


def mean_blur(image: np.ndarray) -> np.ndarray:
    """Apply a 3x3 mean blur with edge-aware neighborhoods."""
    blurred = np.zeros_like(image, dtype=float)
    rows, cols = image.shape

    for r in range(rows):
        for c in range(cols):
            r_min, r_max = max(0, r - 1), min(rows, r + 2)
            c_min, c_max = max(0, c - 1), min(cols, c + 2)
            blurred[r, c] = np.mean(image[r_min:r_max, c_min:c_max])

    return blurred


def main() -> None:
    image = np.array([
        [0, 0, 50, 50],
        [0, 100, 100, 50],
        [20, 150, 200, 100],
        [20, 150, 200, 255],
    ])

    print("Image Shape:", image.shape)
    print(f"Min Pixel: {np.min(image)}")
    print(f"Max Pixel: {np.max(image)}")
    print(f"Mean Pixel Value: {np.mean(image):.2f}")

    print("\nBinary Image (Threshold = 128):")
    print(np.where(image > 128, 1, 0))

    print("\nBrightened Image (+50):")
    print(np.clip(image + 50, 0, 255))

    print("\nCenter Crop (2x2):")
    print(image[1:3, 1:3])

    print("\nFlipped Image Horizontally:")
    print(np.fliplr(image))

    print("\nBlurred Image (3x3 Kernel):")
    print(np.round(mean_blur(image), 2))


if __name__ == "__main__":
    main()
