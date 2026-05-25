from __future__ import annotations

import numpy as np


def qr_decomposition(matrix: np.ndarray) -> dict[str, np.ndarray]:
    q_matrix, r_matrix = np.linalg.qr(matrix)
    diagonal = np.diag(r_matrix)
    signs = np.where(diagonal < 0, -1.0, 1.0)
    q_matrix = q_matrix * signs
    r_matrix = signs[:, np.newaxis] * r_matrix

    tolerance = np.finfo(float).eps * max(matrix.shape) * np.linalg.norm(matrix, ord=2)
    dependent_columns = np.abs(np.diag(r_matrix)) <= tolerance
    q_matrix[:, dependent_columns] = 0.0
    r_matrix[dependent_columns, :] = 0.0

    return {
        "Q": q_matrix,
        "R": r_matrix,
    }
