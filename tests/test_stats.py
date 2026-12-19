import numpy as np

from sensoreval.stats import (
    bootstrap_mean_ci,
    brier,
    cluster_bootstrap_mean_ci,
    cohen_kappa,
    ece,
    holm,
    mcnemar_exact,
)


def test_bootstrap_contains_mean():
    x = np.random.default_rng(0).binomial(1, 0.7, 200)
    m, lo, hi = bootstrap_mean_ci(x, n_boot=500)
    assert lo <= m <= hi and hi - lo < 0.2


def test_cluster_bootstrap_wider_than_naive_for_correlated_data():
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(20), 10)
    vals = np.repeat(rng.binomial(1, 0.5, 20), 10).astype(float)  # perfectly correlated within cluster
    _, lo_c, hi_c = cluster_bootstrap_mean_ci(vals, clusters.astype(str), n_boot=500)
    _, lo_n, hi_n = bootstrap_mean_ci(vals, n_boot=500)
    assert hi_c - lo_c > 1.5 * (hi_n - lo_n)


def test_mcnemar():
    a = [True] * 10 + [False] * 0 + [True] * 5
    b = [False] * 10 + [True] * 0 + [True] * 5
    n10, n01, p = mcnemar_exact(a, b)
    assert (n10, n01) == (10, 0) and abs(p - 2 * 0.5**10) < 1e-12
    assert mcnemar_exact([True], [True])[2] == 1.0


def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_calibration_metrics():
    assert ece([1.0, 1.0, 0.0], [True, True, False]) == 0.0
    assert abs(ece([0.9] * 10, [True] * 5 + [False] * 5) - 0.4) < 1e-12
    assert brier([1.0, 0.0], [True, True]) == 0.5
    assert ece([np.nan], [True]) != ece([np.nan], [True])  # nan when no confidences


def test_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("abab"), list("aabb"))) < 1e-12
