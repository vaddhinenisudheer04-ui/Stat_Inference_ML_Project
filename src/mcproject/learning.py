"""Part II and III: losses, regularised Poisson GLMs and model comparison (steps 6-10)."""
import numpy as np
import pandas as pd
from scipy import special
from sklearn.linear_model import Lasso
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------- step 6 ----
def poisson_dev(y, mu):
    """Mean Poisson deviance per policy, with y*log(y) = 0 when y = 0.

    With y = mu* (true means) it returns the excess risk mean d(mu*, mu).
    """
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    ylog = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return 2 * np.mean(ylog - (y - mu))


def poisson_loglik(y, mu):
    y = np.asarray(y, float)
    return np.sum(y * np.log(mu) - mu - special.gammaln(y + 1))


# ---------------------------------------------------------------- step 8 ----
def poisson_lasso(X, y, e, lam, start=None, n_irls=50, tol=1e-6):
    """L1-penalised Poisson GLM with offset log(e):

        minimise  -(1/n) loglik(b0, b) + lam * sum_j |b_j|      (intercept not penalised)

    glmnet idea: repeat (1) quadratic approximation of the log-likelihood (IRLS, Session 9),
    (2) solve that weighted Lasso with scikit-learn. sklearn rescales the weights to sum
    to n, hence alpha = lam / mean(weights). Coordinate descent runs on the p x p Gram
    matrix (precompute=True) and starts from the previous coefficients (warm start): fast.
    Returns (b0, b).
    """
    off = np.log(e)
    if start is None:
        b0, b = np.log(y.sum() / e.sum()), np.zeros(X.shape[1])
    else:
        b0, b = start[0], np.array(start[1], float)
    las = Lasso(max_iter=10_000, tol=1e-7, precompute=True, warm_start=True)
    for _ in range(n_irls):
        eta = b0 + X @ b
        mu = np.exp(off + eta)
        z = eta + (y - mu) / mu                      # working response
        las.set_params(alpha=lam / mu.mean())
        las.coef_ = b.copy()                         # warm start
        las.fit(X, z, sample_weight=mu)              # weighted least squares + L1
        change = max(abs(las.intercept_ - b0), np.abs(las.coef_ - b).max())
        b0, b = las.intercept_, las.coef_.copy()
        if change < tol:
            break
    return b0, b


def lam_grid(X, y, e, k=15, ratio=1e-3):
    """Penalty grid from lam_max (every coefficient is 0) down to ratio * lam_max."""
    mu0 = y.sum() / e.sum() * e
    lmax = np.max(np.abs(X.T @ (y - mu0))) / len(y)
    return lmax * np.logspace(0, np.log10(ratio), k)


def lasso_path(X, y, e, lams):
    """Solutions along the grid, from strong to weak penalty, with warm starts."""
    out, start = [], None
    for lam in lams:
        start = poisson_lasso(X, y, e, lam, start)
        out.append(start)
    return out


def ic_table(path, X, y, e, lams):
    """AIC and BIC along a Lasso path; df = number of non-zero coefficients + intercept."""
    rows = []
    for lam, (b0, b) in zip(lams, path):
        mu = np.exp(np.log(e) + b0 + X @ b)
        df = 1 + int(np.sum(b != 0))
        ll = poisson_loglik(y, mu)
        rows.append({"lam": lam, "df": df, "loglik": ll,
                     "AIC": -2 * ll + 2 * df, "BIC": -2 * ll + np.log(len(y)) * df})
    return pd.DataFrame(rows)


def cv_lasso(X, y, e, lams, folds):
    """Mean validation deviance of every penalty, folds = list of (train_idx, valid_idx)."""
    err = np.zeros(len(lams))
    for tr_i, va_i in folds:
        path = lasso_path(X[tr_i], y[tr_i], e[tr_i], lams)
        for k, (b0, b) in enumerate(path):
            mu = np.exp(np.log(e[va_i]) + b0 + X[va_i] @ b)
            err[k] += poisson_dev(y[va_i], mu) * len(va_i)
    return err / sum(len(v) for _, v in folds)


# ---------------------------------------------------------------- step 9 ----
def irls_poisson(X, Y, offset, n_iter=50, tol=1e-9):
    """Poisson GLM MLE (log link, offset) for B datasets sharing the design X (n x p).

    Y is B x n. Newton = Fisher scoring = IRLS for the canonical link. Column 0 of X must be
    the intercept. Returns beta (B x p), the Fisher information H (B x p x p) and mu (B x n).
    """
    Y = np.atleast_2d(np.asarray(Y, float))
    B, n = Y.shape
    p = X.shape[1]
    XX = (X[:, :, None] * X[:, None, :]).reshape(n, p * p)
    beta = np.zeros((B, p))
    beta[:, 0] = np.log(np.maximum(Y.sum(1), 0.5) / np.exp(offset).sum())
    for _ in range(n_iter):
        mu = np.exp(offset + beta @ X.T)
        grad = (Y - mu) @ X
        H = (mu @ XX).reshape(B, p, p)
        step = np.linalg.solve(H, grad[..., None])[..., 0]
        step = np.clip(step, -5, 5)                  # guard against wild first steps
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    mu = np.exp(offset + beta @ X.T)
    H = (mu @ XX).reshape(B, p, p)
    return beta, H, mu


def glm_covariances(X, Y, mu, H):
    """Naive (inverse Fisher information) and robust sandwich covariance matrices."""
    Y = np.atleast_2d(Y)
    n, p = X.shape
    XX = (X[:, :, None] * X[:, None, :]).reshape(n, p * p)
    Hinv = np.linalg.inv(H)
    M = (((Y - mu) ** 2) @ XX).reshape(-1, p, p)
    return Hinv, Hinv @ M @ Hinv


# --------------------------------------------------------------- step 10 ----
def knn_rate(X_train, y_train, e_train, X_test, k):
    """k nearest neighbours as a local constant Poisson ERM: rate = sum(y) / sum(e) of the k neighbours."""
    nn = NearestNeighbors(n_neighbors=k).fit(X_train)
    idx = nn.kneighbors(X_test, return_distance=False)
    return y_train[idx].sum(1) / e_train[idx].sum(1)


def lorenz_gini(y, e, rate_pred):
    """Insurance Lorenz curve: policies sorted from the lowest to the highest predicted rate;
    x = cumulative share of exposure, y = cumulative share of claims. Gini = 1 - 2 * area."""
    y = np.asarray(y, float)
    e = np.asarray(e, float)
    order = np.argsort(rate_pred, kind="stable")
    ce = np.r_[0, np.cumsum(e[order]) / e.sum()]
    cy = np.r_[0, np.cumsum(y[order]) / y.sum()]
    trap = getattr(np, "trapezoid", None) or np.trapz
    return ce, cy, 1 - 2 * trap(cy, ce)


def calibration_table(y, e, mu, q=10):
    """Observed vs predicted claim rate by decile of the predicted rate."""
    df = pd.DataFrame({"y": y, "e": e, "mu": mu, "rate": np.asarray(mu) / np.asarray(e)})
    df["bin"] = pd.qcut(df["rate"].rank(method="first"), q, labels=False)
    g = df.groupby("bin").agg(y=("y", "sum"), e=("e", "sum"), mu=("mu", "sum"))
    g["observed"] = g["y"] / g["e"]
    g["predicted"] = g["mu"] / g["e"]
    return g
