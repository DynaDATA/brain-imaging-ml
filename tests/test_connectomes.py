import numpy as np
import pytest

from brainimaging_ml import connectome_to_vector, fisher_r, fisher_z, vector_to_connectome


def test_connectome_vector_round_trip_and_default_diagonal():
    matrices = np.array(
        [
            [[1.0, 0.2, -0.1], [0.2, 1.0, 0.4], [-0.1, 0.4, 1.0]],
            [[1.0, 0.3, 0.5], [0.3, 1.0, -0.2], [0.5, -0.2, 1.0]],
        ]
    )
    vectors = connectome_to_vector(matrices)
    assert vectors.shape == (2, 3)
    restored = vector_to_connectome(vectors, n_rois=3)
    np.testing.assert_allclose(restored, matrices * (1 - np.eye(3)))


def test_diagonal_included_and_single_roi():
    matrix = np.array([[0.7]])
    vector = connectome_to_vector(matrix, include_diagonal=True)
    np.testing.assert_array_equal(vector, [0.7])
    np.testing.assert_array_equal(
        vector_to_connectome(vector, n_rois=1, include_diagonal=True), matrix
    )
    assert connectome_to_vector(matrix).size == 0


def test_invalid_connectome_and_vector_shapes():
    with pytest.raises(ValueError, match="square"):
        connectome_to_vector(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="last dimension"):
        vector_to_connectome(np.zeros(4), n_rois=3)


def test_fisher_transform_round_trip_and_bounds():
    correlations = np.array([-1.0, -0.4, 0.0, 0.6, 1.0])
    z_values = fisher_z(correlations)
    assert np.isfinite(z_values).all()
    np.testing.assert_allclose(fisher_r(z_values[1:-1]), correlations[1:-1])
    with pytest.raises(ValueError, match="eps"):
        fisher_z([0.2], eps=1.0)
