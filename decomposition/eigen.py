from __future__ import annotations

import numpy as np


def eigen_decomposition(matrix: np.ndarray) -> dict[str, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    eigenvalues = np.real_if_close(eigenvalues, tol=1000)
    eigenvectors = np.real_if_close(eigenvectors, tol=1000)

    order = np.argsort(-np.abs(eigenvalues))
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    tolerance = np.finfo(float).eps * max(matrix.shape) * np.linalg.norm(matrix, ord=2)
    for column in range(eigenvectors.shape[1]):
        if abs(eigenvalues[column]) <= tolerance:
            eigenvectors[:, column] = 0.0
            continue

        vector = eigenvectors[:, column]
        pivot = np.argmax(np.abs(vector))
        if np.real(vector[pivot]) < 0:
            eigenvectors[:, column] = -vector

    return {
        "Eigenvalues": eigenvalues,
        "Eigenvectors": eigenvectors,
    }
