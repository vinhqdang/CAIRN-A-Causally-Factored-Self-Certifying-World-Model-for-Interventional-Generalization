import numpy as np
import pytest

from cairn.baselines import cusum_path, tune_cusum


@pytest.mark.parametrize("change", [
    lambda x: x + 1.0, lambda x: x - 1.0, lambda x: 2.0 * x,
    lambda x: 0.3 * x])
def test_cusum_sees_mean_and_spread_in_both_directions(change):
    rng = np.random.default_rng(0)
    tuned = tune_cusum([rng.normal(size=(400, 2)) for _ in range(20)], 0.95)
    x = rng.normal(size=(800, 2))
    x[400:, 0] = change(x[400:, 0])
    p = cusum_path(x, tuned).max(0)
    assert p[0] > 1 and p[0] > 2 * p[1]


def test_cusum_threshold_rate_on_nominal_data():
    rng = np.random.default_rng(1)
    tuned = tune_cusum([rng.normal(size=(300, 1)) for _ in range(100)], 0.95)
    hits = [cusum_path(rng.normal(size=(300, 1)), tuned).max() > 1
            for _ in range(200)]
    assert np.mean(hits) < 0.12
