import numpy as np

from experiments.closed_loop import OFF, ON, losses, rank, stream
from experiments.input_gate import Motor, Synthetic


def test_streams_carry_their_true_mean_and_faults():
    for S in (Synthetic("even", np.random.default_rng(0)), Motor(None)):
        a, b = S.faults[0], S.faults[-1]
        w, mean, sd = stream(S, np.random.default_rng(1), [a, b])
        r = (w["y"].numpy() - mean) / sd
        assert np.abs(r.mean(0)).max() < .05 and np.abs(r.std(0) - 1).max() < .03
        h, mh, _ = stream(S, np.random.default_rng(1), [])
        assert np.allclose(mean[:ON[0]], mh[:ON[0]])
        i = S.target(a)[0]
        assert np.abs(mean[ON[0]:OFF, i] - mh[ON[0]:OFF, i]).max() > .05


def test_rank_is_uniform_and_losses_match_the_definition():
    r = np.random.default_rng(2)
    u = rank(r.normal(size=2000), r.normal(size=20000), r)
    assert abs(u.mean() - .5) < .03 and 0 < u.min() and u.max() < 1
    assert np.isclose(losses(np.zeros((1, 7)), [1.])[0], .5)
