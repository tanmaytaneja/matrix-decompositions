from __future__ import annotations

import numpy as np


def svd_decomposition(matrix: np.ndarray) -> dict[str, np.ndarray]:
    u_matrix, singular_values, vt_matrix = np.linalg.svd(matrix, full_matrices=False)
    v_matrix = vt_matrix.T

    for column in range(u_matrix.shape[1]):
        vector = u_matrix[:, column]
        nonzero_entries = np.flatnonzero(~np.isclose(vector, 0.0))
        if nonzero_entries.size == 0:
            continue
        pivot = nonzero_entries[0]
        if vector[pivot] < 0:
            u_matrix[:, column] *= -1
            v_matrix[:, column] *= -1

    tolerance = np.finfo(float).eps * max(matrix.shape) * np.linalg.norm(matrix, ord=2)
    zero_singular_values = singular_values <= tolerance
    singular_values = np.where(zero_singular_values, 0.0, singular_values)
    v_matrix[:, zero_singular_values] = 0.0

    sigma = np.diag(singular_values)
    return {
        "U": u_matrix,
        "Sigma": sigma,
        "Singular Values": singular_values,
        "V": v_matrix,
    }
