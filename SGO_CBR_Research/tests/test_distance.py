import numpy as np

from src.distance import predict_from_distances, project_simplex


def test_simplex_projection():
    w = project_simplex(np.array([-2.0, 0.4, 2.0]))
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0)


def test_exact_match_prediction():
    p = predict_from_distances(np.array([0.0, 0.0, 1.0]), np.array([10.0, 20.0, 100.0]), 2)
    assert p == 15.0