import numpy as np
import pandas as pd

from src.preprocessing import fit_preprocessor


def test_ordinal_rank_scaling():
    train = pd.DataFrame({"rating": [1, 3, 5]})
    pp = fit_preprocessor(train, ["rating"], {"rating": "ordinal"})
    z = pp.transform(pd.DataFrame({"rating": [1, 3, 5]}))[:, 0].astype(float)
    assert np.allclose(z, [0.0, 0.5, 1.0])


def test_numeric_no_leakage():
    train = pd.DataFrame({"x": [0.0, 10.0]})
    pp = fit_preprocessor(train, ["x"], {"x": "numeric"})
    z = pp.transform(pd.DataFrame({"x": [20.0]}))[:, 0].astype(float)
    assert z[0] == 1.0