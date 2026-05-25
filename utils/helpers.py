from __future__ import annotations

from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def format_matrix(matrix: np.ndarray) -> pd.DataFrame:
    matrix = np.asarray(matrix)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if np.iscomplexobj(matrix):
        return pd.DataFrame(np.vectorize(_format_complex)(matrix))
    return pd.DataFrame(np.round(matrix.astype(float), 6))


def _format_complex(value: complex) -> str:
    return f"{value.real:.6g}{value.imag:+.6g}j"


def matrix_to_csv(matrix: np.ndarray) -> str:
    output = StringIO()
    pd.DataFrame(matrix).to_csv(output, index=False, header=False)
    return output.getvalue()


def render_heatmap(matrix: np.ndarray, title: str):
    display_matrix = np.abs(matrix) if np.iscomplexobj(matrix) else matrix
    if display_matrix.ndim == 1:
        display_matrix = display_matrix.reshape(1, -1)
    figure, axis = plt.subplots(figsize=(4.5, 3.5))
    image = axis.imshow(display_matrix, cmap="viridis", aspect="auto")
    axis.set_title(title)
    axis.set_xlabel("Column")
    axis.set_ylabel("Row")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def reconstruction_error(
    original: np.ndarray,
    method: str,
    results: dict[str, np.ndarray | float],
) -> float | None:
    reconstructed = None

    if method == "LU":
        reconstructed = results["Permutation Matrix P"].T @ results["L"] @ results["U"]
    elif method == "QR":
        reconstructed = results["Q"] @ results["R"]
    elif method == "SVD":
        reconstructed = results["U"] @ results["Sigma"] @ results["V"].T
    elif method == "Cholesky":
        reconstructed = results["L"] @ results["L Transpose"]
    elif method == "PCA":
        reconstructed = results["Scores"] @ results["Principal Components"] + results["Column Means"]
    elif method == "Eigen":
        eigenvalues = results["Eigenvalues"]
        eigenvectors = results["Eigenvectors"]
        if np.any(np.all(np.isclose(eigenvectors, 0.0), axis=0)):
            return None
        try:
            reconstructed = eigenvectors @ np.diag(eigenvalues) @ np.linalg.inv(eigenvectors)
        except np.linalg.LinAlgError:
            return None

    if reconstructed is None:
        return None
    error = float(np.linalg.norm(original - reconstructed))
    if error <= 1e-10:
        return 0.0
    return error
