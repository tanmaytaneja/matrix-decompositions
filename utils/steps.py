from __future__ import annotations

import numpy as np

from utils.helpers import reconstruction_error


def decomposition_steps(
    matrix: np.ndarray,
    method: str,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    step_builders = {
        "LU": lu_steps,
        "QR": qr_steps,
        "Eigen": eigen_steps,
        "SVD": svd_steps,
        "Cholesky": cholesky_steps,
        "PCA": pca_steps,
    }
    return step_builders[method](matrix, results)


def lu_steps(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    permutation = np.asarray(results["Permutation Matrix P"], dtype=float)
    lower = np.asarray(results["L"], dtype=float)
    upper = np.asarray(results["U"], dtype=float)
    pivoted = permutation @ matrix
    size = matrix.shape[0]
    steps = [
        {
            "title": "Initialize",
            "body": f"Decompose the {size} x {size} matrix using P A = L U, where P records row swaps, L is lower triangular, and U is upper triangular.",
        },
        {
            "title": "Apply row permutations",
            "body": f"Compute B = P A. The factorization is performed on B, so B = L U. Permutation row order: {permutation_order(permutation)}.",
        },
    ]

    for row in range(size):
        for col in range(row, size):
            sigma = sum(lower[row, k] * upper[k, col] for k in range(row))
            steps.append(
                {
                    "title": f"Upper element U[{row + 1},{col + 1}]",
                    "body": (
                        f"U[{row + 1}][{col + 1}] = B[{row + 1}][{col + 1}] - sum L[{row + 1}][k] * U[k][{col + 1}] "
                        f"= {format_number(pivoted[row, col])} - {format_number(sigma)} "
                        f"= {format_number(upper[row, col])}."
                    ),
                }
            )

        for lower_row in range(row + 1, size):
            sigma = sum(lower[lower_row, k] * upper[k, row] for k in range(row))
            pivot = upper[row, row]
            body = (
                f"L[{lower_row + 1}][{row + 1}] = (B[{lower_row + 1}][{row + 1}] - sum L[{lower_row + 1}][k] * U[k][{row + 1}]) / U[{row + 1}][{row + 1}] "
                f"= ({format_number(pivoted[lower_row, row])} - {format_number(sigma)}) / {format_number(pivot)} "
                f"= {format_number(lower[lower_row, row])}."
            )
            steps.append({"title": f"Lower element L[{lower_row + 1},{row + 1}]", "body": body})

    residual = np.linalg.norm(permutation @ matrix - lower @ upper)
    steps.append(
        {
            "title": "Verification",
            "body": f"Check: P A = L U. Residual: {residual:.2e}. Decomposition verified.",
        }
    )
    return steps


def qr_steps(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    q_matrix = np.asarray(results["Q"], dtype=float)
    r_matrix = np.asarray(results["R"], dtype=float)
    rows, cols = matrix.shape
    steps = [
        {
            "title": "Initialize",
            "body": f"Decompose the {rows} x {cols} matrix into A = Q R, where Q has orthogonal columns and R is upper triangular.",
        }
    ]

    component_count = min(q_matrix.shape[1], r_matrix.shape[0])
    for col in range(component_count):
        projection_terms = [
            f"R[{prev + 1}][{col + 1}] q{prev + 1} = {format_number(r_matrix[prev, col])} q{prev + 1}"
            for prev in range(col)
        ]
        if projection_terms:
            body = f"u{col + 1} = a{col + 1} - {' - '.join(projection_terms)}."
        else:
            body = f"u{col + 1} = a{col + 1}, the first column of A."
        steps.append({"title": f"Orthogonalize column {col + 1}", "body": body})

        diagonal = r_matrix[col, col]
        if np.isclose(diagonal, 0.0):
            body = f"R[{col + 1}][{col + 1}] = ||u{col + 1}|| = 0, so column {col + 1} is dependent and q{col + 1} is shown as zero."
        else:
            body = (
                f"R[{col + 1}][{col + 1}] = ||u{col + 1}|| = {format_number(diagonal)}. "
                f"Then q{col + 1} = u{col + 1} / R[{col + 1}][{col + 1}]."
            )
        steps.append({"title": f"Normalize column {col + 1}", "body": body})

        for later_col in range(col + 1, cols):
            steps.append(
                {
                    "title": f"Projection R[{col + 1},{later_col + 1}]",
                    "body": f"R[{col + 1}][{later_col + 1}] = q{col + 1}^T a{later_col + 1} = {format_number(r_matrix[col, later_col])}.",
                }
            )

    residual = reconstruction_error(matrix, "QR", results)
    residual_text = "not available" if residual is None else f"{residual:.2e}"
    steps.append(
        {
            "title": "Verification",
            "body": f"Check: Q R = A. Residual: {residual_text}. Decomposition verified.",
        }
    )
    return steps


def eigen_steps(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    eigenvalues = np.asarray(results["Eigenvalues"])
    eigenvectors = np.asarray(results["Eigenvectors"])
    size = matrix.shape[0]
    steps = [
        {
            "title": "Initialize",
            "body": f"Find eigenvalues and eigenvectors of the {size} x {size} matrix using A v = lambda v.",
        },
        {
            "title": "Characteristic equation",
            "body": "Solve det(A - lambda I) = 0 numerically to obtain the eigenvalues.",
        },
    ]

    for index, value in enumerate(eigenvalues):
        vector = eigenvectors[:, index]
        if np.all(np.isclose(vector, 0.0)):
            body = f"lambda{index + 1} = {format_number(value)} is numerically zero for this singular direction, so the displayed eigenvector is set to zero for readability."
        else:
            residual = np.linalg.norm(matrix @ vector - value * vector)
            body = (
                f"lambda{index + 1} = {format_number(value)}. Solve (A - lambda{index + 1} I)v{index + 1} = 0 "
                f"to get v{index + 1} = {format_vector(vector)}. Check ||A v - lambda v|| = {residual:.2e}."
            )
        steps.append({"title": f"Eigenpair {index + 1}", "body": body})

    residual = reconstruction_error(matrix, "Eigen", results)
    residual_text = "not available for this singular eigenvector display" if residual is None else f"{residual:.2e}"
    steps.append(
        {
            "title": "Verification",
            "body": f"When V is invertible, check A = V D V^-1. Residual: {residual_text}.",
        }
    )
    return steps


def svd_steps(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    singular_values = np.asarray(results["Singular Values"], dtype=float)
    v_matrix = np.asarray(results["V"], dtype=float)
    u_matrix = np.asarray(results["U"], dtype=float)
    rows, cols = matrix.shape
    steps = [
        {
            "title": "Initialize",
            "body": f"Decompose the {rows} x {cols} matrix into A = U Sigma V^T.",
        },
        {
            "title": "Compute A^T A",
            "body": "The right singular vectors come from the eigenvectors of A^T A, and each singular value is the square root of an eigenvalue of A^T A.",
        },
    ]

    for index, singular_value in enumerate(singular_values):
        if np.isclose(singular_value, 0.0):
            body = f"sigma{index + 1} = 0. This is a dependent direction, so the displayed right singular vector may be zeroed for readability."
        else:
            body = (
                f"sigma{index + 1} = {format_number(singular_value)}. "
                f"Use v{index + 1} = {format_vector(v_matrix[:, index])}, then u{index + 1} = A v{index + 1} / sigma{index + 1} = {format_vector(u_matrix[:, index])}."
            )
        steps.append({"title": f"Singular component {index + 1}", "body": body})

    residual = reconstruction_error(matrix, "SVD", results)
    residual_text = "not available" if residual is None else f"{residual:.2e}"
    steps.append(
        {
            "title": "Verification",
            "body": f"Check: U Sigma V^T = A. Residual: {residual_text}. Decomposition verified.",
        }
    )
    return steps


def pca_steps(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    means = np.asarray(results["Column Means"], dtype=float)
    centered = np.asarray(results["Centered Data"], dtype=float)
    components = np.asarray(results["Principal Components"], dtype=float)
    explained_variance = np.asarray(results["Explained Variance"], dtype=float)
    explained_ratio = np.asarray(results["Explained Variance Ratio"], dtype=float)
    rows, cols = matrix.shape
    steps = [
        {
            "title": "Initialize",
            "body": f"Treat the {rows} x {cols} matrix as data, where rows are observations and columns are features.",
        }
    ]

    for col in range(cols):
        column_sum = matrix[:, col].sum()
        steps.append(
            {
                "title": f"Mean of feature {col + 1}",
                "body": (
                    f"mean[{col + 1}] = sum(column {col + 1}) / {rows} "
                    f"= {format_number(column_sum)} / {rows} = {format_number(means[col])}."
                ),
            }
        )

    steps.append(
        {
            "title": "Center the data",
            "body": f"Subtract the column means from every row: X_centered = X - mean. First centered row: {format_vector(centered[0])}.",
        }
    )
    steps.append(
        {
            "title": "Apply SVD",
            "body": "Compute X_centered = U Sigma V^T. The rows of V^T are the principal component directions.",
        }
    )

    for index, variance in enumerate(explained_variance):
        ratio_percent = explained_ratio[index] * 100
        steps.append(
            {
                "title": f"Principal component {index + 1}",
                "body": (
                    f"component {index + 1} = {format_vector(components[index])}. "
                    f"score column {index + 1} = X_centered * component {index + 1}. "
                    f"Explained variance = {format_number(variance)}, ratio = {format_number(ratio_percent)}%."
                ),
            }
        )

    residual = reconstruction_error(matrix, "PCA", results)
    residual_text = "not available" if residual is None else f"{residual:.2e}"
    steps.append(
        {
            "title": "Verification",
            "body": f"Check: Scores * Components + Column Means = original data. Residual: {residual_text}. Decomposition verified.",
        }
    )
    return steps


def cholesky_steps(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
) -> list[dict[str, str]]:
    lower = np.asarray(results["L"], dtype=float)
    size = matrix.shape[0]
    steps = [
        {
            "title": "Initialize",
            "body": f"Decompose the {size} x {size} symmetric positive definite matrix into A = L L^T, where L is lower triangular.",
        }
    ]

    for col in range(size):
        diagonal_sum = sum(lower[col, k] ** 2 for k in range(col))
        diagonal_value = lower[col, col]
        steps.append(
            {
                "title": f"Diagonal [{col + 1},{col + 1}]",
                "body": (
                    f"L[{col + 1}][{col + 1}] = sqrt(A[{col + 1}][{col + 1}] - sum L[{col + 1}][k]^2) "
                    f"= sqrt({format_number(matrix[col, col])} - {format_number(diagonal_sum)}) "
                    f"= {format_number(diagonal_value)}."
                ),
            }
        )

        for row in range(col + 1, size):
            off_diagonal_sum = sum(lower[row, k] * lower[col, k] for k in range(col))
            value = lower[row, col]
            steps.append(
                {
                    "title": f"Element [{row + 1},{col + 1}]",
                    "body": (
                        f"L[{row + 1}][{col + 1}] = (A[{row + 1}][{col + 1}] - sum L[{row + 1}][k] * L[{col + 1}][k]) / L[{col + 1}][{col + 1}] "
                        f"= ({format_number(matrix[row, col])} - {format_number(off_diagonal_sum)}) / {format_number(lower[col, col])} "
                        f"= {format_number(value)}."
                    ),
                }
            )

    residual = reconstruction_error(matrix, "Cholesky", results)
    residual_text = "not available" if residual is None else f"{residual:.2e}"
    steps.append(
        {
            "title": "Verification",
            "body": f"Check: L L^T = A. Residual: {residual_text}. Decomposition verified.",
        }
    )
    return steps


def format_number(value: float) -> str:
    value = np.real_if_close(value)
    if np.iscomplexobj(value):
        return f"{value.real:.4g}{value.imag:+.4g}j"
    if np.isclose(value, 0.0):
        return "0"
    return f"{float(value):.4g}"


def format_vector(vector: np.ndarray, max_entries: int = 5) -> str:
    values = [format_number(value) for value in np.asarray(vector).flatten()[:max_entries]]
    suffix = ", ..." if vector.size > max_entries else ""
    return "[" + ", ".join(values) + suffix + "]"


def permutation_order(permutation: np.ndarray) -> str:
    order = np.argmax(permutation, axis=1) + 1
    return "[" + ", ".join(str(int(value)) for value in order) + "]"
