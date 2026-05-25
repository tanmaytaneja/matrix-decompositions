from __future__ import annotations

import numpy as np

from decomposition.base import MatrixDecomposition
from decomposition.cholesky import cholesky_decomposition
from decomposition.eigen import eigen_decomposition
from decomposition.lu import lu_decomposition
from decomposition.pca import pca_decomposition
from decomposition.qr import qr_decomposition
from decomposition.svd import svd_decomposition


class LUDecomposition(MatrixDecomposition):
    name = "LU"
    description = "LU factorizes a square matrix using P A = L U, where P is a permutation matrix, L is lower triangular, and U is upper triangular."
    labels = {
        "Permutation Matrix P": "Permutation Matrix P",
        "L": "Lower Triangular Matrix L",
        "U": "Upper Triangular Matrix U",
    }
    captions = {
        "Permutation Matrix P": "Permutation matrix used in the convention P A = L U.",
    }

    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        return lu_decomposition(matrix)


class QRDecomposition(MatrixDecomposition):
    name = "QR"
    description = "QR factorizes a matrix as A = Q R, where Q is an orthogonal matrix and R is an upper triangular matrix. For rank-deficient matrices, dependent directions may be shown as zeros."
    labels = {
        "Q": "Orthogonal Matrix Q",
        "R": "Upper Triangular Matrix R",
    }

    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        return qr_decomposition(matrix)


class EigenDecomposition(MatrixDecomposition):
    name = "Eigen"
    description = "Eigen decomposition writes A = V D V^-1, where D is the diagonal eigenvalue matrix and V contains eigenvectors. Eigenvector signs may differ between tools."
    labels = {
        "Eigenvalues": "Eigenvalues",
        "Eigenvectors": "Eigenvectors V",
    }

    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        return eigen_decomposition(matrix)


class SVDDecomposition(MatrixDecomposition):
    name = "SVD"
    description = "SVD factorizes a matrix as A = U Sigma V^T, where U and V are orthogonal matrices and Sigma stores singular values."
    labels = {
        "U": "Left Singular Vectors U",
        "Sigma": "Singular Values Sigma",
        "Singular Values": "Singular Values",
        "V": "Right Singular Vectors V",
    }

    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        return svd_decomposition(matrix)


class CholeskyDecomposition(MatrixDecomposition):
    name = "Cholesky"
    description = "Cholesky factorizes a symmetric positive definite matrix as A = L L^T, where L is lower triangular."
    labels = {
        "L": "Lower Triangular Matrix L",
        "L Transpose": "Transpose Matrix L^T",
    }

    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        return cholesky_decomposition(matrix)


class PCADecomposition(MatrixDecomposition):
    name = "PCA"
    description = "PCA centers the data matrix, uses SVD to find principal components, and reports how much variance each component explains."
    labels = {
        "Column Means": "Column Means",
        "Centered Data": "Centered Data",
        "Principal Components": "Principal Components",
        "Scores": "Projected Data Scores",
        "Explained Variance": "Explained Variance",
        "Explained Variance Ratio": "Explained Variance Ratio",
    }
    captions = {
        "Principal Components": "Rows are principal directions ordered by explained variance.",
    }

    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        return pca_decomposition(matrix)


def available_decompositions() -> dict[str, MatrixDecomposition]:
    decompositions: list[MatrixDecomposition] = [
        LUDecomposition(),
        QRDecomposition(),
        EigenDecomposition(),
        SVDDecomposition(),
        CholeskyDecomposition(),
        PCADecomposition(),
    ]
    return {decomposition.name: decomposition for decomposition in decompositions}
