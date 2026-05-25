from __future__ import annotations

import numpy as np

try:
    from scipy.linalg import lu as scipy_lu
except ModuleNotFoundError:
    scipy_lu = None


def lu_decomposition(matrix: np.ndarray) -> dict[str, np.ndarray]:
    if scipy_lu is not None:
        permutation, lower, upper = scipy_lu(matrix)
        return {
            "Permutation Matrix P": permutation.T,
            "L": lower,
            "U": upper,
        }

    permutation, lower, upper = _lu_with_partial_pivoting(matrix)
    return {
        "Permutation Matrix P": permutation,
        "L": lower,
        "U": upper,
    }


def _lu_with_partial_pivoting(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return P, L, U where P @ A = L @ U."""
    n = matrix.shape[0]
    upper = matrix.astype(float).copy()
    lower = np.eye(n)
    pivot = np.eye(n)

    for column in range(n - 1):
        pivot_row = column + np.argmax(np.abs(upper[column:, column]))
        if np.isclose(upper[pivot_row, column], 0.0):
            continue

        if pivot_row != column:
            upper[[column, pivot_row]] = upper[[pivot_row, column]]
            pivot[[column, pivot_row]] = pivot[[pivot_row, column]]
            if column > 0:
                lower[[column, pivot_row], :column] = lower[[pivot_row, column], :column]

        for row in range(column + 1, n):
            factor = upper[row, column] / upper[column, column]
            lower[row, column] = factor
            upper[row, column:] -= factor * upper[column, column:]

    return pivot, lower, upper
