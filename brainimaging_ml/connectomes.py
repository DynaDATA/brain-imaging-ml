"""Conversion and correlation-transform utilities for functional connectomes."""

import numpy as np


def connectome_to_vector(connectomes, *, include_diagonal=False):
    """Extract unique connectome entries as vectors.

    Parameters
    ----------
    connectomes : array-like, shape (..., n_rois, n_rois)
        One or more square connectivity matrices.
    include_diagonal : bool, default=False
        Whether to include diagonal entries in the feature vectors.

    Returns
    -------
    ndarray, shape (..., n_features)
        Upper-triangle entries in NumPy's ``triu_indices`` order.
    """
    matrices = np.asarray(connectomes)
    if matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("connectomes must have shape (..., n_rois, n_rois) with square matrices")
    n_rois = matrices.shape[-1]
    if n_rois < 1:
        raise ValueError("connectomes must contain at least one ROI")
    rows, cols = np.triu_indices(n_rois, k=0 if include_diagonal else 1)
    return matrices[..., rows, cols]


def vector_to_connectome(vectors, *, n_rois, include_diagonal=False):
    """Reconstruct symmetric connectome matrices from upper-triangle vectors.

    Parameters
    ----------
    vectors : array-like, shape (..., n_features)
        Feature vectors in the order returned by :func:`connectome_to_vector`.
    n_rois : int
        Number of regions of interest in each reconstructed matrix.
    include_diagonal : bool, default=False
        Whether the vectors contain diagonal entries. If omitted, reconstructed
        diagonals are zero.

    Returns
    -------
    ndarray, shape (..., n_rois, n_rois)
        Symmetric matrices with vector values mirrored across the diagonal.
    """
    if not isinstance(n_rois, (int, np.integer)) or isinstance(n_rois, (bool, np.bool_)) or n_rois < 1:
        raise ValueError("n_rois must be a positive integer")
    values = np.asarray(vectors)
    if values.ndim < 1:
        raise ValueError("vectors must have shape (..., n_features)")
    rows, cols = np.triu_indices(n_rois, k=0 if include_diagonal else 1)
    if values.shape[-1] != len(rows):
        raise ValueError(
            "last dimension of vectors must be "
            f"{len(rows)} for n_rois={n_rois} and include_diagonal={include_diagonal}"
        )
    matrices = np.zeros(values.shape[:-1] + (n_rois, n_rois), dtype=values.dtype)
    matrices[..., rows, cols] = values
    matrices[..., cols, rows] = values
    return matrices


def fisher_z(correlations, *, eps=1e-7):
    """Apply Fisher's r-to-z transform after clipping to finite bounds."""
    if not 0 < eps < 1:
        raise ValueError("eps must be between 0 and 1")
    correlations = np.asarray(correlations)
    return np.arctanh(np.clip(correlations, -1 + eps, 1 - eps))


def fisher_r(z_values):
    """Apply the inverse Fisher transform (z-to-r)."""
    return np.tanh(np.asarray(z_values))
