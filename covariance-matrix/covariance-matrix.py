import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here
    X_arr = np.asarray(X, dtype=float)
    N = X_arr.shape[0]

    mean = np.mean(X_arr, axis=0)
    X_centered = X_arr - mean

    cov = (X_centered.T @ X_centered) / (N-1)

    return cov