from __future__ import annotations

from time import perf_counter
import numpy as np
import pandas as pd

from decomposition.base import MatrixDecomposition
from utils.validators import MatrixValidationError


def build_performance_table(
    matrix: np.ndarray,
    decompositions: dict[str, MatrixDecomposition],
    trials: int,
) -> pd.DataFrame:
    rows = []
    for method_name, decomposition in decompositions.items():
        try:
            decomposition.validate(matrix)
            elapsed_ms = benchmark_method(decomposition, matrix, trials)
            rows.append(
                {
                    "Method": method_name,
                    "Status": "Valid",
                    "Average time (ms)": elapsed_ms,
                    "Notes": "",
                }
            )
        except MatrixValidationError as exc:
            rows.append(
                {
                    "Method": method_name,
                    "Status": "Skipped",
                    "Average time (ms)": np.nan,
                    "Notes": str(exc),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "Method": method_name,
                    "Status": "Error",
                    "Average time (ms)": np.nan,
                    "Notes": str(exc),
                }
            )

    return pd.DataFrame(rows)


def benchmark_method(
    decomposition: MatrixDecomposition,
    matrix: np.ndarray,
    trials: int,
) -> float:
    test_matrix = matrix.copy()
    decomposition.decompose(test_matrix)
    start = perf_counter()
    for _ in range(trials):
        decomposition.decompose(test_matrix)
    elapsed = perf_counter() - start
    return round((elapsed / trials) * 1000, 6)
