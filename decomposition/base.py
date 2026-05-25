from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from utils.helpers import reconstruction_error
from utils.steps import decomposition_steps
from utils.validators import validate_matrix_for_method


class MatrixDecomposition(ABC):
    name: str
    description: str

    labels: dict[str, str] = {}
    captions: dict[str, str] = {}

    def validate(self, matrix: np.ndarray) -> None:
        validate_matrix_for_method(matrix, self.name)

    @abstractmethod
    def decompose(self, matrix: np.ndarray) -> dict[str, np.ndarray | float]:
        """Return the matrices/vectors produced by this decomposition."""

    def steps(
        self,
        matrix: np.ndarray,
        results: dict[str, np.ndarray | float],
    ) -> list[dict[str, str]]:
        return decomposition_steps(matrix, self.name, results)

    def reconstruction_error(
        self,
        matrix: np.ndarray,
        results: dict[str, np.ndarray | float],
    ) -> float | None:
        return reconstruction_error(matrix, self.name, results)

    def label(self, result_name: str) -> str:
        return self.labels.get(result_name, result_name)

    def caption(self, result_name: str) -> str | None:
        return self.captions.get(result_name)
