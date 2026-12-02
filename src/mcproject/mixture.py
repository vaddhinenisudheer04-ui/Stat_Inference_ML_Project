"""Step 11: EM for a mixture of log-normals, severity model and the aggregate quantity S."""
import numpy as np
from scipy import special, stats


def _norm_logpdf(z, m, s):
    return -0.5 * ((z - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)


def em_lognormal(x, K, n_init=10, max_iter=1500, tol=1e-4, rng=None, var_floor=1e-4):
    """EM by hand for a mixture of K log-normals (= Gaussian mixture on z = log x).

    The log-likelihood of x is recorded at every iteration (it includes the Jacobian
    -sum(log x)); EM guarantees it never decreases. Stops when it rises by less than
    `tol`. Several random starts, the best one is kept.
    Returns dict(w, m, s, loglik, trace, n_iter, BIC) with m, s on the log scale.
    """
    z = np.log(np.asarray(x, float))
    n = len(z)
    rng = np.random.default_rng(rng)
    best = None
    for _ in range(n_init):
        m = np.sort(rng.choice(z, K, replace=False))
        s = np.full(K, z.std())
        w = np.full(K, 1 / K)
        trace = []
        for it in range(max_iter):
            # E-step: responsibilities
            logp = np.log(w) + _norm_logpdf(z[:, None], m, s)
            ll_i = special.logsumexp(logp, axis=1)
            resp = np.exp(logp - ll_i[:, None])
            trace.append(ll_i.sum() - z.sum())
            if it > 0 and trace[-1] - trace[-2] < tol:
                break
            # M-step: weighted means and variances
            nk = resp.sum(0) + 1e-300
            w = nk / n
            m = (resp * z[:, None]).sum(0) / nk
            s = np.sqrt(np.maximum((resp * (z[:, None] - m) ** 2).sum(0) / nk, var_floor))
        if best is None or trace[-1] > best["loglik"]:
            order = np.argsort(m)
            best = {"w": w[order], "m": m[order], "s": s[order], "loglik": trace[-1],
                    "trace": np.array(trace), "n_iter": len(trace)}
    best["K"] = K
    best["n_par"] = 3 * K - 1
    best["BIC"] = -2 * best["loglik"] + best["n_par"] * np.log(n)
    return best


def mixture_logpdf(x, fit):
    """Log density of the log-normal mixture at x > 0."""
    z = np.log(np.asarray(x, float))
    logp = np.log(fit["w"]) + _norm_logpdf(z[:, None], fit["m"], fit["s"])
    return special.logsumexp(logp, axis=1) - z


def sample_severity(model, size, rng):
    """Draw claim amounts: atoms (repeated values) with their probabilities, else the mixture."""
    atoms = np.asarray(model["atom_values"], float)
    p_atoms = np.asarray(model["atom_probs"], float)
    fit = model["mixture"]
    out = np.empty(size)
    u = rng.random(size)
    cum = np.cumsum(p_atoms)
    which_atom = np.searchsorted(cum, u, side="right")      # == len(atoms) -> continuous part
    cont = which_atom == len(atoms)
    for j, v in enumerate(atoms):
        out[which_atom == j] = v
    nc = int(cont.sum())
    comp = rng.choice(len(fit["w"]), size=nc, p=fit["w"])
    out[cont] = np.exp(rng.normal(fit["m"][comp], fit["s"][comp]))
    return out


def aggregate_sim(mean_counts, n_periods, sev_model, rng, alpha=None, chunk=2000):
    """Total amount S of each period for a portfolio.

    mean_counts: array (P,) of expected claim counts per policy, or a function
    f(rng, m) -> (m, P) array of expected counts (used to add parameter uncertainty).
    alpha: None for Poisson counts, else NB dispersion (Gamma(1/alpha) frailty per policy).
    Returns arrays S (n_periods,) and N (n_periods,).
    """
    S = np.empty(n_periods)
    N = np.empty(n_periods, dtype=np.int64)
    for start in range(0, n_periods, chunk):
        m = min(chunk, n_periods - start)
        if callable(mean_counts):
            mu = mean_counts(rng, m)                         # m x P
        else:
            mu = np.broadcast_to(mean_counts, (m, len(mean_counts)))
        if alpha is None:
            n_tot = rng.poisson(mu.sum(1))                   # sum of Poissons is Poisson
        else:
            k = 1 / alpha
            theta = rng.gamma(k, 1 / k, size=mu.shape)
            n_tot = rng.poisson((mu * theta).sum(1))
        amounts = sample_severity(sev_model, int(n_tot.sum()), rng)
        period = np.repeat(np.arange(m), n_tot)
        S[start:start + m] = np.bincount(period, weights=amounts, minlength=m)
        N[start:start + m] = n_tot
    return S, N


def risk_measures(S, p=0.995, z=1.96):
    """Mean, p-quantile (VaR) and mean beyond it (TVaR) with Monte Carlo errors.

    The quantile interval uses order statistics (distribution-free).
    """
    S = np.sort(np.asarray(S, float))
    M = len(S)
    k = int(np.ceil(p * M)) - 1
    half = z * np.sqrt(M * p * (1 - p))
    lo = S[max(int(np.floor(M * p - half)), 0)]
    hi = S[min(int(np.ceil(M * p + half)), M - 1)]
    tail = S[k:]
    return {"mean": S.mean(), "se_mean": S.std(ddof=1) / np.sqrt(M),
            "VaR": S[k], "VaR_lo": lo, "VaR_hi": hi,
            "TVaR": tail.mean(), "se_TVaR": tail.std(ddof=1) / np.sqrt(len(tail))}
