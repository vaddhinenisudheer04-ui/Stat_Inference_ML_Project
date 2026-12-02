"""Part I: estimators, tests, intervals and Monte Carlo helpers (steps 2-5).

Every simulation function takes a numpy Generator `rng` so that each experiment
uses one numpy.random.default_rng(seed) with a reported seed.
"""
import numpy as np
import pandas as pd
from scipy import optimize, special, stats


# ---------------------------------------------------------------- step 2 ----
def nb_negll(params, y, e):
    """Negative log-likelihood of Y_i ~ NB(mean lam*e_i, size k); params = (log lam, log k)."""
    lam, k = np.exp(params)
    mu = lam * e
    ll = (special.gammaln(y + k) - special.gammaln(k) - special.gammaln(y + 1)
          + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))
    return -ll.sum()


def alpha_moments(y, e):
    """Moment estimator of the NB dispersion alpha = 1/k, around the Poisson MLE."""
    mu = y.sum() / e.sum() * e
    return np.sum((y - mu) ** 2 - y) / np.sum(mu ** 2)


def fit_nb(y, e, start=None):
    """NB MLE with L-BFGS-B on (log lam, log k). Returns (lam, k, negative log-lik)."""
    if start is None:
        a = max(alpha_moments(y, e), 1e-3)
        start = np.log([y.sum() / e.sum(), 1 / a])
    r = optimize.minimize(nb_negll, start, args=(y, e), method="L-BFGS-B",
                          bounds=[(-10, 5), (-10, 15)])
    lam, k = np.exp(r.x)
    return lam, k, r.fun


# ---------------------------------------------------------------- step 3 ----
def mc_mle_poisson(lam, expo_ref, n, R, rng, max_cells=2_000_000):
    """MC #1: MLE of lam = sum(Y)/sum(e) over R datasets of size n.

    Exposures are drawn with replacement from expo_ref. Returns (lam_hat, crb) where
    crb = lam / sum(e) is the Cramer-Rao bound of each simulated dataset.
    """
    lam_hat, crb = np.empty(R), np.empty(R)
    block = max(1, max_cells // n)
    for d in range(0, R, block):
        r = min(block, R - d)
        e_sim = rng.choice(expo_ref, size=(r, n), replace=True)
        y_sim = rng.poisson(lam * e_sim)
        lam_hat[d:d + r] = y_sim.sum(axis=1) / e_sim.sum(axis=1)
        crb[d:d + r] = lam / e_sim.sum(axis=1)
    return lam_hat, crb


def summarize_mc(est, true):
    """Bias, variance and MSE of an estimator with their Monte Carlo standard errors."""
    est = np.asarray(est, float)
    R = len(est)
    err = est - true
    var = est.var(ddof=1)
    return pd.Series({"bias": err.mean(), "se_bias": np.sqrt(var / R),
                      "variance": var, "se_var": var * np.sqrt(2 / (R - 1)),
                      "MSE": np.mean(err ** 2), "se_MSE": np.std(err ** 2, ddof=1) / np.sqrt(R)})


def sim_nb(lam, alpha, expo_ref, n, R, rng):
    """R x n negative binomial datasets as a Gamma-Poisson mixture: theta ~ Gamma(k, k), k = 1/alpha."""
    E = rng.choice(expo_ref, size=(R, n), replace=True)
    k = 1 / alpha
    theta = rng.gamma(shape=k, scale=1 / k, size=(R, n))
    return rng.poisson(theta * lam * E), E


def alpha_moments_rows(Y, E):
    """Moment estimator of alpha for every row of an R x n array (vectorised)."""
    lam_h = Y.sum(axis=1, keepdims=True) / E.sum(axis=1, keepdims=True)
    mu = lam_h * E
    return ((Y - mu) ** 2 - Y).sum(axis=1) / (mu ** 2).sum(axis=1)


# ---------------------------------------------------------------- step 4 ----
def lr_stat(y, e):
    """LR statistic of H0: Poisson (alpha = 0) against NB (alpha > 0), truncated at 0."""
    lam0 = y.sum() / e.sum()
    ll0 = stats.poisson.logpmf(y, lam0 * e).sum()
    _, _, negll = fit_nb(y, e)
    return max(2 * (-negll - ll0), 0.0)


def wald_ci(T, S, level=0.95):
    z = stats.norm.ppf(0.5 + level / 2)
    lam = np.asarray(T, float) / S
    w = z * np.sqrt(lam / S)
    return np.maximum(lam - w, 0), lam + w


def lr_ci(T, S, level=0.95):
    """Likelihood-ratio interval for a Poisson rate: 2T(t - 1 - log t) <= c with t = lam/lam_hat."""
    c = stats.chi2.ppf(level, 1)
    T = np.atleast_1d(np.asarray(T, float))
    S = np.atleast_1d(np.asarray(S, float))
    Ts = np.maximum(T, 1.0)
    h = c / (2 * Ts)

    def f(t):
        return t - 1 - np.log(t) - h

    def bisect(a, b):
        for _ in range(60):
            m = (a + b) / 2
            same = np.sign(f(m)) == np.sign(f(a))
            a, b = np.where(same, m, a), np.where(same, b, m)
        return (a + b) / 2

    lo = bisect(np.exp(-1 - h), np.ones_like(h)) * Ts / S
    hi = bisect(np.ones_like(h), 2 + 2 * h) * Ts / S
    return np.where(T == 0, 0.0, lo), np.where(T == 0, c / (2 * S), hi)


def garwood_ci(T, S, level=0.95):
    """Exact (Garwood) interval: Poisson-Gamma (chi-squared) link."""
    a = (1 - level) / 2
    T = np.asarray(T, float)
    lo = np.where(T > 0, stats.gamma.ppf(a, np.maximum(T, 1)) / S, 0.0)
    hi = stats.gamma.ppf(1 - a, T + 1) / S
    return lo, hi


def all_cis(T, S, level=0.95):
    return {"Wald": wald_ci(T, S, level), "LR": lr_ci(T, S, level),
            "Garwood": garwood_ci(T, S, level)}


def poisson_p(T, mu0):
    """Exact two-sided Poisson test of E[T] = mu0 (twice the smaller tail, capped at 1)."""
    return np.minimum(1, 2 * np.minimum(stats.poisson.cdf(T, mu0), stats.poisson.sf(T - 1, mu0)))


def bh_reject(P, alpha=0.05):
    """Benjamini-Hochberg decisions for every row of an R x G array of p-values."""
    P = np.atleast_2d(P)
    R, G = P.shape
    order = np.argsort(P, axis=1)
    Ps = np.take_along_axis(P, order, axis=1)
    ok = Ps <= alpha * np.arange(1, G + 1) / G
    k = np.where(ok.any(axis=1), G - np.argmax(ok[:, ::-1], axis=1), 0)
    rank = np.argsort(order, axis=1) + 1
    return rank <= k[:, None]


def multiplicity_mc(S_g, lam0, alt, effect, R, rng, alpha=0.05):
    """MC of FWER, FDR and power with no correction, Bonferroni and BH.

    Each group is tested against the baseline rate lam0 (H0_g: lam_g = lam0), so the null
    groups are exactly null. By sufficiency the group totals T_g ~ Poisson(lam_g * S_g)
    carry all the information.
    """
    G = len(S_g)
    lam_g = lam0 * np.where(alt, effect, 1.0)
    T = rng.poisson(lam_g * S_g, size=(R, G))
    P = poisson_p(T, lam0 * S_g)
    rules = {"none": P < alpha, "Bonferroni": P < alpha / G, "BH": bh_reject(P, alpha)}
    rows = []
    for name, rej in rules.items():
        V = (rej & ~alt).sum(axis=1)
        fdp = V / np.maximum(rej.sum(axis=1), 1)
        fwer = np.mean(V > 0)
        row = {"rule": name, "FWER": fwer, "se_FWER": np.sqrt(fwer * (1 - fwer) / R),
               "FDR": fdp.mean(), "se_FDR": fdp.std(ddof=1) / np.sqrt(R)}
        if alt.any():
            pw = rej[:, alt].mean(axis=1)
            row["power"] = pw.mean()
            row["se_power"] = pw.std(ddof=1) / np.sqrt(R)
        rows.append(row)
    return pd.DataFrame(rows).set_index("rule")


# ---------------------------------------------------------------- step 5 ----
def eb_moments(T, S):
    """Empirical Bayes Gamma(a, b) prior from group totals (moments, Buhlmann-Straub).

    T is 1-D (one dataset) or 2-D (rows = replicates). Returns arrays a, b (shape, rate).
    """
    T = np.atleast_2d(np.asarray(T, float))
    S = np.broadcast_to(np.asarray(S, float), T.shape)
    G = T.shape[1]
    m = T.sum(1) / S.sum(1)
    r = T / S
    num = (S * (r - m[:, None]) ** 2).sum(1) - (G - 1) * m
    den = S.sum(1) - (S ** 2).sum(1) / S.sum(1)
    v = np.maximum(num / den, 1e-8)
    return m ** 2 / v, m / v


def gamma_post(T, S, a, b, level=0.95):
    """Conjugate posterior Gamma(a + T, b + S): mean, MAP, equal-tailed interval, credibility Z."""
    A, B = a + T, b + S
    q = (1 - level) / 2
    return {"post_mean": A / B, "MAP": np.maximum(A - 1, 0) / B,
            "lo": stats.gamma.ppf(q, A, scale=1 / B), "hi": stats.gamma.ppf(1 - q, A, scale=1 / B),
            "Z": S / (S + b)}
