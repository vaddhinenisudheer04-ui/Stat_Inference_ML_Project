import numpy as np
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests

from mcproject import simulation as sim


def test_summarize_mc_known_values():
    est = np.array([1.0, 2.0, 3.0, 4.0])
    s = sim.summarize_mc(est, true=2.0)
    assert np.isclose(s["bias"], 0.5)
    assert np.isclose(s["variance"], np.var(est, ddof=1))
    assert np.isclose(s["MSE"], np.mean((est - 2.0) ** 2))


def test_mle_poisson_unbiased_and_efficient():
    rng = np.random.default_rng(1)
    expo = rng.uniform(0.1, 1.0, 500)
    lam_hat, crb = sim.mc_mle_poisson(0.6, expo, n=300, R=4000, rng=rng)
    s = sim.summarize_mc(lam_hat, 0.6)
    assert abs(s["bias"]) < 4 * s["se_bias"]
    assert abs(s["variance"] / crb.mean() - 1) < 0.1


def test_nb_mle_recovers_parameters():
    rng = np.random.default_rng(2)
    Y, E = sim.sim_nb(0.5, 2.0, rng.uniform(0.2, 1, 1000), n=20000, R=1, rng=rng)
    lam, k, _ = sim.fit_nb(Y[0], E[0])
    assert abs(lam - 0.5) < 0.03
    assert abs(1 / k - 2.0) < 0.3


def test_lr_ci_solves_the_lr_equation():
    T, S = 37, 50.0
    lo, hi = sim.lr_ci(T, S)
    lam_hat = T / S

    def ll(lam):
        return T * np.log(lam) - lam * S

    c = stats.chi2.ppf(0.95, 1)
    f = lambda lam: 2 * (ll(lam_hat) - ll(lam)) - c  # noqa: E731
    assert np.isclose(lo[0], optimize.brentq(f, 1e-6, lam_hat), rtol=1e-6)
    assert np.isclose(hi[0], optimize.brentq(f, lam_hat, 10), rtol=1e-6)


def test_garwood_zero_count_upper_limit():
    lo, hi = sim.garwood_ci(np.array([0]), 1.0)
    assert lo[0] == 0 and np.isclose(hi[0], 3.6889, atol=1e-3)


def test_intervals_contain_mle():
    T, S = np.array([3, 40, 900]), np.array([5.0, 70.0, 1500.0])
    for lo, hi in sim.all_cis(T, S).values():
        assert np.all((lo <= T / S) & (T / S <= hi))


def test_bh_matches_statsmodels():
    rng = np.random.default_rng(3)
    P = rng.uniform(size=(200, 12)) ** 2
    ours = sim.bh_reject(P, 0.05)
    ref = np.array([multipletests(p, 0.05, method="fdr_bh")[0] for p in P])
    assert np.array_equal(ours, ref)


def test_bonferroni_controls_fwer_under_global_null():
    rng = np.random.default_rng(4)
    S_g = np.array([200.0, 500, 800, 1200, 3000, 50, 90, 400, 700, 2500])
    tab = sim.multiplicity_mc(S_g, 0.5, np.zeros(10, bool), 1.0, 5000, rng)
    assert tab.loc["Bonferroni", "FWER"] < 0.05 + 3 * tab.loc["Bonferroni", "se_FWER"]
    assert tab.loc["none", "FWER"] > 0.2


def test_eb_moments_recovers_prior_mean_and_variance():
    rng = np.random.default_rng(5)
    a, b = 4.0, 8.0                       # prior mean 0.5, variance 0.0625
    S = np.full(400, 200.0)
    lam = rng.gamma(a, 1 / b, size=400)
    T = rng.poisson(lam * S)
    ah, bh = sim.eb_moments(T, S)
    assert abs(ah[0] / bh[0] - 0.5) < 0.03
    assert abs(ah[0] / bh[0] ** 2 - 0.0625) < 0.015


def test_gamma_posterior_is_weighted_average():
    T, S, a, b = 12.0, 30.0, 2.0, 4.0
    p = sim.gamma_post(T, S, a, b)
    Z = S / (S + b)
    assert np.isclose(p["post_mean"], Z * T / S + (1 - Z) * a / b)
    assert p["lo"] < p["post_mean"] < p["hi"]
