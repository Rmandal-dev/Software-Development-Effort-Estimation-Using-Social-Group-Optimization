import numpy as np

from src.statistics import cliffs_delta, holm_correction, matched_pairs_rank_biserial


def test_holm_correction():
    adj, sig = holm_correction([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_cliffs_delta():
    assert cliffs_delta([3, 4, 5], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [3, 4, 5]) == -1.0


def test_rank_biserial():
    d = matched_pairs_rank_biserial(np.array([1, 2, 3]), np.array([2, 3, 4]))
    assert d == -1.0