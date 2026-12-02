import numpy as np
from scipy import optimize
from sklearn.linear_model import PoissonRegressor

from mcproject import learning as lrn
from mcproject import mixture as mix


def test_deviance_zero_at_saturated_and_minimised_by_mle():
    y = np.array([0, 1, 3, 0, 2])
    e = np.array([1.0, 0.5, 2.0, 0.3, 1.0])
    assert np.isclose(lrn.poisson_dev(y, np.where(y > 0, y, 1e-12)), 0, atol=1e-9)
    r = optimize.minimize_scalar(lambda lam: lrn.poisson_dev(y, lam * e), bounds=(1e-4, 10), method="bounded")
    assert np.isclose(r.x, y.sum() / e.sum(), rtol=1e-4)


def _toy_glm(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    e = rng.uniform(0.2, 1, n)
    beta = np.array([0.4, 0.0, -0.3, 0.0])
    y = rng.poisson(np.exp(-0.7 + X @ beta) * e)
    return X, y, e, beta


def test_lasso_small_penalty_equals_glm_and_large_penalty_is_empty():
    X, y, e, _ = _toy_glm()
    b0, b = lrn.poisson_lasso(X, y, e, 1e-7)
    ref = PoissonRegressor(alpha=0, solver="newton-cholesky").fit(X, y / e, sample_weight=e)
    assert np.allclose(b, ref.coef_, atol=2e-3)
    assert np.isclose(b0, ref.intercept_, atol=2e-3)
    lmax = lrn.lam_grid(X, y, e)[0]
    _, b_big = lrn.poisson_lasso(X, y, e, lmax * 1.01)
    assert np.all(b_big == 0)


def test_irls_matches_sklearn_and_sandwich_shape():
    X, y, e, _ = _toy_glm(seed=1)
    Xi = np.column_stack([np.ones(len(y)), X])
    beta, H, mu = lrn.irls_poisson(Xi, y[None, :], np.log(e))
    ref = PoissonRegressor(alpha=0, solver="newton-cholesky").fit(X, y / e, sample_weight=e)
    assert np.allclose(beta[0, 1:], ref.coef_, atol=1e-5)
    naive, robust = lrn.glm_covariances(Xi, y[None, :], mu, H)
    assert naive.shape == robust.shape == (1, 5, 5)
    # Poisson data: robust and naive variances agree roughly
    assert np.allclose(np.diag(robust[0]) / np.diag(naive[0]), 1, atol=0.25)


def test_gini_of_perfect_and_random_ranking():
    rng = np.random.default_rng(2)
    e = np.ones(20000)
    lam = rng.gamma(1, 0.5, 20000)
    y = rng.poisson(lam)
    _, _, g_true = lrn.lorenz_gini(y, e, lam)
    _, _, g_rand = lrn.lorenz_gini(y, e, rng.uniform(size=20000))
    assert g_true > 0.2 and abs(g_rand) < 0.03


def test_em_likelihood_never_decreases_and_recovers_components():
    rng = np.random.default_rng(3)
    z = np.r_[rng.normal(4, 0.5, 3000), rng.normal(7, 1.0, 1000)]
    fit = mix.em_lognormal(np.exp(z), K=2, n_init=3, rng=4)
    assert np.all(np.diff(fit["trace"]) > -1e-6)
    assert np.allclose(fit["m"], [4, 7], atol=0.1)
    assert np.allclose(fit["w"], [0.75, 0.25], atol=0.03)


def test_severity_sampler_and_risk_measures():
    rng = np.random.default_rng(5)
    model = {"atom_values": [100.0], "atom_probs": [0.3],
             "mixture": {"w": np.array([1.0]), "m": np.array([5.0]), "s": np.array([0.5])}}
    x = mix.sample_severity(model, 50000, rng)
    assert abs(np.mean(x == 100.0) - 0.3) < 0.01
    S, N = mix.aggregate_sim(np.full(50, 0.2), 20000, model, rng)
    assert abs(N.mean() - 10) < 0.1
    rm = mix.risk_measures(S)
    assert rm["VaR_lo"] <= rm["VaR"] <= rm["VaR_hi"] <= rm["TVaR"] + 1e-9
