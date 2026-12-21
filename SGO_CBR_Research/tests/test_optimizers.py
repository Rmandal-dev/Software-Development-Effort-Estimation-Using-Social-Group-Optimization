import numpy as np

from src.optimizers import run_sgo


def test_sgo_budget_and_simplex():
    rng = np.random.default_rng(4)
    x, f, fe = run_sgo(lambda w: float(np.sum((w - 0.25) ** 2)),
                       dim=4, budget=37, pop_size=8, rng=rng)
    assert fe == 37
    assert np.all(x >= 0) and np.isclose(x.sum(), 1.0)
    assert np.isfinite(f)