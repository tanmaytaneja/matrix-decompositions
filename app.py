from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from decomposition.base import MatrixDecomposition
from decomposition.methods import available_decompositions
from utils.helpers import (
    format_matrix,
    matrix_to_csv,
    render_heatmap,
)
from utils.performance import build_performance_table
from utils.validators import (
    MatrixValidationError,
    parse_manual_matrix,
    validate_csv_matrix,
)


DECOMPOSITIONS = available_decompositions()


st.set_page_config(
    page_title="Matrix Decomposition Visualizer",
    page_icon="",
    layout="wide",
)


def initialize_matrix(rows: int, cols: int) -> None:
    current = st.session_state.get("manual_matrix")
    if current is None or current.shape != (rows, cols):
        set_manual_matrix(np.eye(rows, cols))


def set_manual_matrix(matrix: np.ndarray) -> None:
    st.session_state.manual_matrix = matrix.astype(float)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            st.session_state[f"cell_{row}_{col}"] = f"{matrix[row, col]:g}"


def create_random_matrix(rows: int, cols: int, symmetric_positive_definite: bool) -> None:
    rng = np.random.default_rng()
    if symmetric_positive_definite:
        base = rng.integers(-5, 6, size=(rows, rows)).astype(float)
        matrix = base.T @ base + rows * np.eye(rows)
    else:
        matrix = rng.integers(-9, 10, size=(rows, cols)).astype(float)
    set_manual_matrix(matrix)


def cell_input_matrix(rows: int, cols: int) -> np.ndarray:
    values = []
    for row in range(rows):
        row_values = []
        columns = st.columns(cols)
        for col in range(cols):
            key = f"cell_{row}_{col}"
            if key not in st.session_state:
                st.session_state[key] = f"{st.session_state.manual_matrix[row, col]:g}"
            with columns[col]:
                value = st.text_input(
                    f"A{row + 1}{col + 1}",
                    key=key,
                    label_visibility="collapsed",
                )
            try:
                row_values.append(float(value))
            except ValueError as exc:
                raise MatrixValidationError(
                    f"Entry A{row + 1}{col + 1} must be numeric."
                ) from exc
        values.append(row_values)
    return np.array(values, dtype=float)


def matrix_input_section() -> np.ndarray | None:
    st.sidebar.header("Matrix")
    source = st.sidebar.radio("Input source", ["Manual entry", "CSV upload"], horizontal=True)
    rows = st.sidebar.number_input("Rows", min_value=1, max_value=10, value=3, step=1)
    cols = st.sidebar.number_input("Columns", min_value=1, max_value=10, value=3, step=1)

    if source == "CSV upload":
        uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV file or switch to manual entry.")
            return None
        try:
            dataframe = pd.read_csv(uploaded, header=None)
            return validate_csv_matrix(dataframe)
        except MatrixValidationError as exc:
            st.error(str(exc))
            return None
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            return None

    initialize_matrix(rows, cols)

    make_spd = rows == cols
    random_col, clear_col = st.sidebar.columns(2)
    if random_col.button("Random", use_container_width=True):
        create_random_matrix(rows, cols, symmetric_positive_definite=False)
    if clear_col.button("Identity", use_container_width=True):
        set_manual_matrix(np.eye(rows, cols))

    if make_spd and st.sidebar.button("Positive definite", use_container_width=True):
        create_random_matrix(rows, cols, symmetric_positive_definite=True)

    try:
        matrix = cell_input_matrix(rows, cols)
        matrix = parse_manual_matrix(pd.DataFrame(matrix))
        st.session_state.manual_matrix = matrix
        return matrix
    except MatrixValidationError as exc:
        st.error(str(exc))
        return None


def render_outputs(
    matrix: np.ndarray,
    results: dict[str, np.ndarray | float],
    decomposition: MatrixDecomposition,
    show_heatmaps: bool,
) -> None:
    view = st.radio(
        "Output view",
        ["Matrices", "Heatmaps", "Steps", "Performance", "Downloads"],
        horizontal=True,
        label_visibility="collapsed",
        key="output_view",
    )

    if view == "Matrices":
        for name, value in results.items():
            st.subheader(decomposition.label(name))
            caption = decomposition.caption(name)
            if caption:
                st.caption(caption)
            if np.isscalar(value):
                st.write(value)
            else:
                st.dataframe(format_matrix(np.asarray(value)), use_container_width=True)

    elif view == "Heatmaps":
        if not show_heatmaps:
            st.info("Enable 'Show heatmaps' in the sidebar to display matrix heatmaps.")
        else:
            columns = st.columns(min(3, len(results)))
            for index, (name, value) in enumerate(results.items()):
                if np.isscalar(value):
                    continue
                with columns[index % len(columns)]:
                    st.pyplot(render_heatmap(np.asarray(value), decomposition.label(name)))

    elif view == "Steps":
        render_steps(matrix, decomposition, results)

    elif view == "Performance":
        render_performance_comparison(matrix)

    elif view == "Downloads":
        for name, value in results.items():
            if np.isscalar(value):
                continue
            st.download_button(
                label=f"Download {name}",
                data=matrix_to_csv(np.asarray(value)),
                file_name=f"{decomposition.name.lower()}_{name.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True,
            )


def render_steps(
    matrix: np.ndarray,
    decomposition: MatrixDecomposition,
    results: dict[str, np.ndarray | float],
) -> None:
    steps = decomposition.steps(matrix, results)
    with st.expander("Show / hide steps", expanded=True):
        for index, step in enumerate(steps, start=1):
            st.markdown(f"**Step {index} - {step['title']}**")
            st.write(step["body"])


def render_performance_comparison(matrix: np.ndarray) -> None:
    st.caption("Times are measured on the current matrix. Invalid methods are skipped with the validation reason.")
    trials = st.slider("Benchmark repetitions", min_value=10, max_value=500, value=100, step=10)

    if st.button("Run performance comparison", use_container_width=True):
        st.session_state.performance_results = build_performance_table(matrix, DECOMPOSITIONS, trials)

    dataframe = st.session_state.get("performance_results")
    if dataframe is None:
        st.info("Click the button to time all valid methods on the current matrix.")
        return

    st.table(dataframe)

    chart_data = dataframe.dropna(subset=["Average time (ms)"])
    if not chart_data.empty:
        st.bar_chart(chart_data, x="Method", y="Average time (ms)")

def main() -> None:
    st.title("Matrix Decomposition Visualizer")

    matrix = matrix_input_section()
    method = st.sidebar.selectbox("Decomposition method", list(DECOMPOSITIONS))
    decomposition = DECOMPOSITIONS[method]
    show_heatmaps = st.sidebar.checkbox("Show heatmaps", value=True)
    show_reconstruction = st.sidebar.checkbox("Show reconstruction check", value=False)

    st.caption(decomposition.description)

    if matrix is None:
        return

    st.subheader("Original Matrix A")
    st.dataframe(format_matrix(matrix), use_container_width=True)

    computed = st.button("Compute decomposition", type="primary", use_container_width=True)

    if computed:
        try:
            decomposition.validate(matrix)
            results = decomposition.decompose(matrix)
            st.session_state.last_matrix = matrix.copy()
            st.session_state.last_method = method
            st.session_state.last_results = results
            st.session_state.performance_results = None
        except MatrixValidationError as exc:
            st.error(str(exc))
            return
        except np.linalg.LinAlgError as exc:
            st.error(f"Linear algebra error: {exc}")
            return
        except Exception as exc:
            st.error(f"Could not compute decomposition: {exc}")
            return

    results = st.session_state.get("last_results")
    stored_matrix = st.session_state.get("last_matrix")
    stored_method = st.session_state.get("last_method")

    if (
        results is None
        or stored_matrix is None
        or stored_method != method
        or stored_matrix.shape != matrix.shape
        or not np.allclose(stored_matrix, matrix)
    ):
        return

    render_outputs(matrix, results, decomposition, show_heatmaps)

    if show_reconstruction:
        error = decomposition.reconstruction_error(matrix, results)
        if error is None:
            st.info("Reconstruction check is not available for this method/output.")
        else:
            st.metric("Reconstruction error", f"{error:.6g}")
            st.caption("0 means the decomposed matrices reconstruct the original matrix exactly, within rounding.")


if __name__ == "__main__":
    main()
