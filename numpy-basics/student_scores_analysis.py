"""Student score analysis with NumPy.

Computes student and subject averages, finds the highest and lowest
scores, lists top students, and applies min-max normalization per subject.
"""

import numpy as np


def main() -> None:
    scores = np.array([
        [85, 90, 78],
        [70, 65, 80],
        [95, 88, 92],
        [60, 72, 68],
    ])

    student_averages = np.mean(scores, axis=1)
    print("Student averages:")
    print(np.round(student_averages, 2))

    subject_averages = np.mean(scores, axis=0)
    print("\nSubject averages:")
    print(np.round(subject_averages, 2))

    print(f"\nHighest score: {np.max(scores)}")
    print(f"Lowest score: {np.min(scores)}")

    top_students = [
        f"Student {i + 1}"
        for i in np.where(student_averages >= 80)[0]
    ]
    print("\nTop students:")
    print(top_students)

    score_min = np.min(scores, axis=0)
    score_max = np.max(scores, axis=0)
    normalized_scores = (scores - score_min) / (score_max - score_min)

    print("\nNormalized Scores:")
    print(np.round(normalized_scores, 2))


if __name__ == "__main__":
    main()
