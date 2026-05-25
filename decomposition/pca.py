from __future__ import annotations

import numpy as np


def pca_decomposition(matrix: np.ndarray) -> dict[str, np.ndarray]:
    means = matrix.mean(axis=0)
    centered = matrix - means

    _, singular_values, vt_matrix = np.linalg.svd(centered, full_matrices=False)
    sample_count = matrix.shape[0]
    components = vt_matrix
    scores = centered @ components.T

    if sample_count > 1:
        explained_variance = (singular_values**2) / (sample_count - 1)
    else:
        explained_variance = np.zeros_like(singular_values)

    total_variance = explained_variance.sum()
    if np.isclose(total_variance, 0.0):
        explained_ratio = np.zeros_like(explained_variance)
    else:
        explained_ratio = explained_variance / total_variance

    return {
        "Column Means": means,
        "Centered Data": centered,
        "Principal Components": components,
        "Scores": scores,
        "Explained Variance": explained_variance,
        "Explained Variance Ratio": explained_ratio,
    }
