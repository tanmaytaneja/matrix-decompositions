from __future__ import annotations

import numpy as np
import pandas as pd


class MatrixValidationError(ValueError):
    """Raised when user-provided matrix data is invalid."""


def _to_numeric_matrix(dataframe: pd.DataFrame) -> np.ndarray:
    if dataframe.empty:
        raise MatrixValidationError("Matrix cannot be empty.")

    numeric = dataframe.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise MatrixValidationError("Every matrix entry must be numeric.")

    matrix = numeric.to_numpy(dtype=float)
    if matrix.ndim != 2:
        raise MatrixValidationError("Input must be a two-dimensional matrix.")
    if not np.isfinite(matrix).all():
        raise MatrixValidationError("Matrix cannot contain NaN or infinity.")
    return matrix


def parse_manual_matrix(dataframe: pd.DataFrame) -> np.ndarray:
    return _to_numeric_matrix(dataframe)


def validate_csv_matrix(dataframe: pd.DataFrame) -> np.ndarray:
    return _to_numeric_matrix(dataframe)


def _require_square(matrix: np.ndarray, method: str) -> None:
    if matrix.shape[0] != matrix.shape[1]:
        raise MatrixValidationError(f"{method} decomposition requires a square matrix.")


def _is_symmetric(matrix: np.ndarray, tolerance: float = 1e-9) -> bool:
    return np.allclose(matrix, matrix.T, atol=tolerance)


def validate_matrix_for_method(matrix: np.ndarray, method: str) -> None:
    if matrix.size == 0:
        raise MatrixValidationError("Matrix cannot be empty.")

    if method in {"LU", "Eigen", "Cholesky"}:
        _require_square(matrix, method)

    if method == "PCA" and matrix.shape[0] < 2:
        raise MatrixValidationError("PCA requires at least two rows of observations.")

    if method == "Cholesky":
        if not _is_symmetric(matrix):
            raise MatrixValidationError("Cholesky decomposition requires a symmetric matrix.")
        eigenvalues = np.linalg.eigvalsh(matrix)
        if np.any(eigenvalues <= 0):
            raise MatrixValidationError(
                "Cholesky decomposition requires a positive definite matrix."
            )
