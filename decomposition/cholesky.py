from __future__ import annotations

import numpy as np


def cholesky_decomposition(matrix: np.ndarray) -> dict[str, np.ndarray]:
    lower = np.linalg.cholesky(matrix)
    return {
        "L": lower,
        "L Transpose": lower.T,
    }
