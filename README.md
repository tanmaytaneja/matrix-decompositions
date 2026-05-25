# Matrix Decomposition Visualizer

An interactive Streamlit application for computing and visualizing common matrix decomposition methods.

## Open the App

### Hosted version

Open the app directly here:

- https://tanmay-taneja-matrix-decompositions.streamlit.app/

### Run locally

If you want to run it on your own machine, follow these steps:

1. Create a virtual environment.

```bash
python -m venv .venv
```

2. Activate the virtual environment.

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Run the app.

```bash
streamlit run app.py
```

## Features

- Manual matrix entry with stable per-cell inputs
- CSV upload for matrix input
- LU, QR, Eigenvalue, SVD, Cholesky, and PCA decomposition
- Input validation and clear error messages
- Original and decomposed matrix display
- Heatmap visualizations
- Formula-based step-by-step explanations for every decomposition method
- Performance comparison between valid methods
- Optional reconstruction error check
- CSV downloads for decomposed matrices
- Random matrix and positive definite matrix generators

## Setup Instructions

1. Create a virtual environment.

```bash
python -m venv .venv
```

2. Activate the virtual environment.

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Run the app.

```bash
streamlit run app.py
```

## Project Structure

```text
matrix-decomposition-app/
|-- app.py
|-- decomposition/
|   |-- __init__.py
|   |-- base.py
|   |-- cholesky.py
|   |-- eigen.py
|   |-- lu.py
|   |-- methods.py
|   |-- pca.py
|   |-- qr.py
|   `-- svd.py
|-- utils/
|   |-- __init__.py
|   |-- helpers.py
|   |-- performance.py
|   |-- steps.py
|   `-- validators.py
|-- requirements.txt
`-- README.md
```

## Decomposition Methods

### LU Decomposition

LU decomposition factorizes a square matrix using a permutation matrix `P`, lower triangular matrix `L`, and upper triangular matrix `U`.

```text
P A = L U
```

It is useful for solving systems of linear equations and computing determinants.

### QR Decomposition

QR decomposition factorizes a matrix into an orthogonal matrix `Q` and an upper triangular matrix `R`.

```text
A = Q R
```

It is commonly used in least squares problems and numerical linear algebra algorithms.

### Eigenvalue Decomposition

Eigenvalue decomposition computes eigenvalues and eigenvectors for a square matrix.

```text
A V = V D
```

When the eigenvector matrix is invertible, the matrix can be reconstructed as:

```text
A = V D V^-1
```

### Singular Value Decomposition

SVD factorizes a matrix into `U`, `Sigma`, and `V^T`.

```text
A = U Sigma V^T
```

SVD works for rectangular matrices and is widely used in dimensionality reduction, compression, and PCA.

### Cholesky Decomposition

Cholesky decomposition factorizes a symmetric positive definite matrix into a lower triangular matrix and its transpose.

```text
A = L L^T
```

This method is efficient for positive definite systems.

### PCA Using SVD

PCA treats rows as observations and columns as features. The app centers each column, applies SVD, and reports:

- Column means
- Centered data
- Principal components
- Projected data scores
- Explained variance
- Explained variance ratio

PCA is useful for dimensionality reduction and understanding which directions explain the most variation in a dataset.

## Screenshots

Run the app with `streamlit run app.py`, compute a decomposition, and add screenshots here before final submission if your course portal requires them.

## Notes

- LU, Eigenvalue, and Cholesky decompositions require square matrices.
- Cholesky also requires the matrix to be symmetric positive definite.
- SVD, QR, and PCA can work with rectangular matrices.
- PCA requires at least two rows of observations.
- Complex eigenvalues are displayed in readable text form.
- The manual input UI is capped at 10 x 10, which is above the assignment requirement of supporting at least 5 x 5.
- Performance timings are measured on the current machine and current input matrix, so they are best used for relative comparison inside one run.

## Rubric Coverage

- Correctness: Uses NumPy/SciPy decomposition routines with reconstruction checks.
- UI/UX: Streamlit interface supports manual entry, CSV upload, visual output views, heatmaps, downloads, and persistent output state.
- Code quality: Each decomposition is represented by a class with a shared interface for validation, decomposition, labels, steps, and reconstruction checks.
- Error handling: Invalid numeric input, incompatible matrix shapes, singular edge cases, and Cholesky requirements are handled with clear messages.
- Documentation: Setup, structure, features, method explanations, and notes are included in this README.
- Bonus features: Step-by-step explanations, heatmaps, downloads, random generators, PCA, reconstruction checks, and performance comparison are implemented.
