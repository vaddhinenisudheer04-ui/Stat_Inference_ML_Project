# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Part II: Statistical learning theory (steps 6 to 9)
# Same data and cleaning as Part I (`mcproject.data.clean`). Each Monte Carlo states its
# reference world, seed, R and run time.

# %%
# Setup: works locally and in Google Colab (Colab clones the repository first)
import os, sys, subprocess, time, warnings
from pathlib import Path

REPO_URL = "https://github.com/vaddhinenisudheer04-ui/Stat_Inference_ML_Project.git"
if "google.colab" in sys.modules and not Path("src/mcproject").exists():
    if not Path("Stat_Inference_ML_Project").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL], check=True)
    os.chdir("Stat_Inference_ML_Project")
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize
from numpy.polynomial import legendre
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold
from mcproject import data as D, learning as lrn

SEED = 2026
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.width", 160)

data, _ = D.load_clean()
y = data["Y"].to_numpy(); e = data["e"].to_numpy()
CONT, CAT = D.CONT, D.CAT
lam_mle = y.sum() / e.sum()
poisson_dev = lrn.poisson_dev
print(data.shape, "| overall rate", round(lam_mle, 4))

# %% [markdown]
# ## Step 6: From statistical model to empirical risk
# ### 6.1 Minimising the Poisson deviance = maximising the likelihood
# $\ell(\lambda)=\sum_i[y_i\log\mu_i-\mu_i-\log y_i!]$ with $\mu_i=\lambda(x_i)e_i$ and
# $D(\lambda)=2\sum_i[y_i\log(y_i/\mu_i)-(y_i-\mu_i)] = 2[\ell_{sat}-\ell(\lambda)]$, where
# $\ell_{sat}=\sum_i[y_i\log y_i-y_i-\log y_i!]$ does not depend on λ.
# Hence $\arg\min D=\arg\max\ell$: the MLE is the empirical risk minimiser (ERM) for the loss
# $L(y,\mu)=2[y\log(y/\mu)-(y-\mu)]$.

# %%
res6 = optimize.minimize_scalar(lambda lam: poisson_dev(y, lam * e), bounds=(1e-4, 5), method="bounded")
print("argmin of the deviance:", round(res6.x, 6), "| MLE:", round(lam_mle, 6))

# %% [markdown]
# ### 6.2 Train (70%) / test (30%), split by customer ID (no customer in both sets)

# %%
is_tr = D.split_by_customer(data, 0.7, seed=SEED + 6)           # seed 2032
tr, te = data[is_tr], data[~is_tr]
ytr, etr, yte, ete = y[is_tr], e[is_tr], y[~is_tr], e[~is_tr]
print("train rows:", len(tr), "| test rows:", len(te), "| share:", round(is_tr.mean(), 3))
print("claim rate train:", round(ytr.sum() / etr.sum(), 4), "| test:", round(yte.sum() / ete.sum(), 4))

lam_tr = ytr.sum() / etr.sum()


def fit_class(col, df):
    r = df.groupby(col, observed=True).agg(T=("Y", "sum"), S=("e", "sum"))
    return r["T"] / r["S"]


def predict_class(rates, col, df, fallback):
    return df[col].map(rates).astype(float).fillna(fallback).to_numpy() * df["e"].to_numpy()


const_tr = poisson_dev(ytr, lam_tr * etr); const_te = poisson_dev(yte, lam_tr * ete)
rows = []
for col in CAT + ["AgeBand"]:
    rates = fit_class(col, tr)
    rows.append({"covariate": col, "levels": len(rates),
                 "train_dev": poisson_dev(ytr, predict_class(rates, col, tr, lam_tr)),
                 "test_dev": poisson_dev(yte, predict_class(rates, col, te, lam_tr))})
dev6 = pd.DataFrame(rows).sort_values("train_dev").reset_index(drop=True)
dev6["test_gain_vs_const_%"] = 100 * (1 - dev6["test_dev"] / const_te)
print(f"constant model: train {const_tr:.4f} | test {const_te:.4f}")
print(dev6.round(4).to_string(index=False))
best_cat = dev6.loc[0, "covariate"]
print("chosen covariate (best on TRAIN):", best_cat)
dev6.to_csv(RES / "step6_class_models.csv", index=False)

# %% [markdown]
# ### 6.3 Three losses: Poisson deviance, squared error, log-loss on "at least one claim"

# %%
def sq_loss(yy, mu):
    return np.mean((np.asarray(yy) - mu) ** 2)


def log_loss1(yy, mu):                                       # P(Y >= 1) = 1 - exp(-mu)
    z = (np.asarray(yy) >= 1).astype(float)
    return -np.mean(z * np.log(-np.expm1(-mu)) + (1 - z) * (-mu))


losses = {"deviance": poisson_dev, "squared": sq_loss, "logloss(Y>=1)": log_loss1}
lam_by = {name: optimize.minimize_scalar(lambda lam: L(ytr, lam * etr), bounds=(1e-4, 5), method="bounded").x
          for name, L in losses.items()}
tab6c = pd.DataFrame({f"test {n2}": {f"fit by {n1}": L2(yte, lam_by[n1] * ete) for n1 in losses}
                      for n2, L2 in losses.items()})
tab6c["fitted lambda"] = [lam_by[n] for n in losses]
print(tab6c.round(5).to_string())
tab6c.to_csv(RES / "step6_three_losses.csv")

rates = fit_class(best_cat, tr)
mu_cls = predict_class(rates, best_cat, te, lam_tr)
print(pd.DataFrame({n: {"constant": L(yte, lam_tr * ete), f"class {best_cat}": L(yte, mu_cls)}
                    for n, L in losses.items()}).round(5).to_string())

# %% [markdown]
# ### Monte Carlo: the oracle and the excess-risk decomposition
# **Reference world.** A gradient boosting model with Poisson loss, fitted on all the data, is the
# true rate $\lambda^*(x)$; real covariates and exposures are kept; $Y^*\sim\text{Poisson}(\lambda^*(x_i)e_i)$.
#
# $R(\hat h)-R^* = \underbrace{[R(\hat h)-R(h^*_{\mathcal H})]}_{\text{estimation}} + \underbrace{[R(h^*_{\mathcal H})-R^*]}_{\text{approximation}}$.
# With the Poisson deviance the excess risk of a prediction μ is exactly mean $d(\mu^*,\mu)$, so it is
# computed on the whole population without test noise. $h^*_{\mathcal H}$ = the same fit with $Y$
# replaced by its mean $\mu^*$ (infinite data).

# %%
feat = CONT + CAT
X_all = data[feat].copy()
for c in CAT:
    X_all[c] = X_all[c].astype("category").cat.codes
t0 = time.time()
oracle = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=300,
                                       max_leaf_nodes=15, min_samples_leaf=500,
                                       categorical_features=[c in CAT for c in feat], random_state=SEED)
oracle.fit(X_all, y / e, sample_weight=e)
lam_star = oracle.predict(X_all); mu_star = lam_star * e
print("oracle fit time:", round(time.time() - t0, 1), "s")
print("lambda*: mean", lam_star.mean().round(3), "| min", lam_star.min().round(3), "| max", lam_star.max().round(3))
print("sum mu* =", round(mu_star.sum()), "vs sum y =", y.sum())

# %%
Zc = (data[CONT] - data[CONT].mean()) / data[CONT].std()
Zd = pd.get_dummies(data[CAT + ["AgeBand"]].astype(str), drop_first=True, dtype=float)
X_glm = pd.concat([Zc, Zd], axis=1).to_numpy()
cls = data[best_cat].astype("category").cat.codes.to_numpy(); K = cls.max() + 1
n_par = {"constant": 1, "class": K, "GLM": X_glm.shape[1] + 1}


def fit_predict(kind, idx, Ysim):
    """Fit class `kind` on rows idx with responses Ysim; predict mu on the whole population."""
    ee = e[idx]
    if kind == "constant":
        return Ysim.sum() / ee.sum() * e
    if kind == "class":
        T = np.bincount(cls[idx], weights=Ysim, minlength=K)
        S = np.bincount(cls[idx], weights=ee, minlength=K)
        rate = np.where(S > 0, T / np.where(S > 0, S, 1), Ysim.sum() / ee.sum())
        return np.maximum(rate, 1e-6)[cls] * e
    m = PoissonRegressor(alpha=1e-4, solver="newton-cholesky", max_iter=300)
    m.fit(X_glm[idx], Ysim / ee, sample_weight=ee)
    return m.predict(X_glm) * e


kinds = ["constant", "class", "GLM"]
everyone = np.arange(len(e))
approx = {k: poisson_dev(mu_star, fit_predict(k, everyone, mu_star)) for k in kinds}
rng6b = np.random.default_rng(SEED + 61)                       # seed 2087
Yb = rng6b.poisson(mu_star, size=(20, len(e)))
bayes_risk = np.mean([poisson_dev(Yb[i], mu_star) for i in range(20)])

sizes6, R6 = [1_000, 5_000, 20_000], 1000
rows = []; t0 = time.time()
for n in sizes6:
    ex = {k: np.empty(R6) for k in kinds}
    for r in range(R6):
        idx = rng6b.choice(len(e), size=n, replace=False)
        Ysim = rng6b.poisson(mu_star[idx])
        for k in kinds:
            ex[k][r] = poisson_dev(mu_star, fit_predict(k, idx, Ysim))
    for k in kinds:
        tot = ex[k].mean()
        rows.append({"n": n, "model": k, "excess_risk": tot, "se_MC": ex[k].std(ddof=1) / np.sqrt(R6),
                     "approximation": approx[k], "estimation": tot - approx[k], "theory p/n": n_par[k] / n})
print("seed 2087, R = 1000, run time:", round(time.time() - t0, 1), "s")
print("Bayes risk R* (irreducible):", round(bayes_risk, 4))
tab6 = pd.DataFrame(rows); print(tab6.round(5).to_string(index=False))
tab6.to_csv(RES / "step6_excess_risk.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4)); w = 0.25
for i, k in enumerate(kinds):
    t = tab6[tab6.model == k]
    xx = np.arange(len(sizes6)) + (i - 1) * w
    ap, es = t["approximation"].to_numpy(), t["estimation"].to_numpy()
    ax.bar(xx, ap, w, color=f"C{i}", label=f"{k}: approximation")
    ax.bar(xx, es, w, bottom=ap, color=f"C{i}", alpha=0.35, hatch="//", label=f"{k}: estimation")
    ax.errorbar(xx, t["excess_risk"], yerr=1.96 * t["se_MC"].to_numpy(), fmt="none", color="k", capsize=3)
ax.set_xticks(np.arange(len(sizes6))); ax.set_xticklabels([f"n = {n:,}" for n in sizes6])
ax.set_ylabel("excess risk (Poisson deviance)"); ax.legend(fontsize=7, ncol=3)
ax.set_title("Excess risk = approximation + estimation (oracle world, 95% MC intervals)")
plt.savefig(FIG / "fig6_excess_risk.png"); plt.show()

# %% [markdown]
# ## Step 7: Bias-variance trade-off, Monte Carlo #3
# **Reference world.** True effect of age = oracle partial dependence: the average oracle rate when
# every policy is given age a. Ages and exposures drawn from the real data,
# $Y\sim\text{Poisson}(\lambda^*(\text{age})\,e)$. Models: Poisson GLM with a polynomial of degree
# 1 to 12 in age (Legendre basis for numerical stability). R = 500, n = 1,000 and 10,000.

# %%
sub = X_all.sample(2000, random_state=SEED)
age_fine = np.arange(np.floor(data["DrivAge"].min()), np.ceil(data["DrivAge"].max()) + 0.5, 0.5)
pd_rate = []
for a in age_fine:
    Xa = sub.copy(); Xa["DrivAge"] = a
    pd_rate.append(oracle.predict(Xa).mean())
log_f = np.log(np.array(pd_rate))


def f_true(a):
    return np.interp(a, age_fine, log_f)


grid = np.linspace(*np.quantile(data["DrivAge"], [0.025, 0.975]), 50)
truth_grid = f_true(grid)
plt.figure(figsize=(6, 3.5))
plt.plot(age_fine, np.exp(log_f), label="true rate"); plt.scatter(grid, np.exp(truth_grid), s=8, color="red", label="grid")
plt.xlabel("driver age"); plt.ylabel("λ*(age)"); plt.title("Reference world: true effect of age"); plt.legend()
plt.savefig(FIG / "fig7_truth.png"); plt.show()

age_all = data["DrivAge"].to_numpy()
amin, amax = age_all.min(), age_all.max()


def basis(a, d):
    return legendre.legvander(2 * (a - amin) / (amax - amin) - 1, d)[:, 1:]


B_grid = {d: basis(grid, d) for d in range(1, 13)}


def fit_poly(a, Y, ee, d):
    m = PoissonRegressor(alpha=0, solver="newton-cholesky", max_iter=500)
    m.fit(basis(a, d), Y / ee, sample_weight=ee)
    return m.intercept_ + B_grid[d] @ m.coef_


R7, sizes7, degrees = 500, [1_000, 10_000], range(1, 13)
rng7 = np.random.default_rng(SEED + 7)                         # seed 2033
fits = {}
t0 = time.time()
for n in sizes7:
    for d in degrees:
        fits[(n, d)] = np.empty((R7, len(grid)))
    for r in range(R7):
        idx = rng7.choice(len(age_all), size=n, replace=True)
        a, ee = age_all[idx], e[idx]
        Y = rng7.poisson(np.exp(f_true(a)) * ee)
        for d in degrees:
            fits[(n, d)][r] = fit_poly(a, Y, ee, d)
print("seed 2033, R = 500, run time:", round(time.time() - t0, 1), "s")

rows = []
for (n, d), F in fits.items():
    b = F.mean(0) - truth_grid
    v = F.var(0, ddof=1)
    per_rep = ((F - truth_grid) ** 2).mean(1)
    rows.append({"n": n, "degree": d, "bias2": np.mean(b ** 2), "variance": v.mean(),
                 "total": per_rep.mean(), "se_total": per_rep.std(ddof=1) / np.sqrt(R7),
                 "se_var": v.mean() * np.sqrt(2 / (R7 - 1))})
tab7 = pd.DataFrame(rows)
print(tab7.round(5).to_string(index=False))
print("\nbest degree:\n", tab7.loc[tab7.groupby("n")["total"].idxmin(), ["n", "degree", "total"]].to_string(index=False))
tab7.to_csv(RES / "step7_bias_variance.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a_, n in zip(ax, sizes7):
    t = tab7[tab7.n == n]
    a_.plot(t.degree, t.bias2, "o-", label="bias²")
    a_.plot(t.degree, t.variance, "s-", label="variance")
    a_.errorbar(t.degree, t.total, yerr=1.96 * t.se_total, fmt="^-", capsize=3, label="total error")
    best = t.loc[t.total.idxmin(), "degree"]
    a_.axvline(best, color="grey", ls="--", label=f"minimum: degree {best}")
    a_.set_yscale("log"); a_.set_xlabel("polynomial degree"); a_.set_title(f"n = {n:,}"); a_.legend()
ax[0].set_ylabel("error on log λ (mean over age grid)")
plt.tight_layout(); plt.savefig(FIG / "fig7_bias_variance.png"); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(14, 3.5), sharey=True)
for a_, d in zip(ax, [1, 4, 12]):
    for r in range(20):
        a_.plot(grid, np.exp(fits[(1_000, d)][r]), color="C0", alpha=0.3)
    a_.plot(grid, np.exp(truth_grid), "r", lw=2, label="truth")
    a_.set_title(f"degree {d}"); a_.set_xlabel("driver age"); a_.set_ylim(0, 2 * np.exp(truth_grid).max())
ax[0].set_ylabel("λ̂(age), 20 samples, n = 1,000"); ax[0].legend()
plt.tight_layout(); plt.savefig(FIG / "fig7_fits.png"); plt.show()

# %% [markdown]
# **Capacity and VC dimension (intuition).** A degree-d polynomial has d+1 parameters; for linear
# models the VC dimension grows like the number of parameters. More capacity lowers the bias but
# lets the model fit the noise (variance). PAC-type bounds read: test error ≤ train error +
# O(√(capacity / n)), so more data allows more capacity: the optimal degree moves right with n.

# %% [markdown]
# ## Step 8: Regularisation as inference, Monte Carlo #4
# ### 8.1-8.2 Design with several dozen coefficients, Ridge and Lasso Poisson GLMs
# Design: cubic splines (5 knots) of DrivAge, LicYears, VehAge + log Power, log Value, Weight +
# dummies of the 7 categorical covariates; all columns standardised on the training set.
#
# **8.3 Ridge = MAP with a Gaussian prior, Lasso = MAP with a Laplace prior.** The MAP maximises
# $\ell(\beta)+\log\pi(\beta)$. With $\beta_j\sim N(0,\tau^2)$, $\log\pi=-\sum\beta_j^2/(2\tau^2)+c$, so the
# MAP minimises $-\ell(\beta)+\frac{1}{2\tau^2}\|\beta\|_2^2$: Ridge with penalty $1/(2\tau^2)$. With
# $\beta_j\sim\text{Laplace}(0,s)$, $\pi(\beta_j)=\frac{1}{2s}e^{-|\beta_j|/s}$, $\log\pi=-\sum|\beta_j|/s+c$, so the
# MAP minimises $-\ell(\beta)+\frac1s\|\beta\|_1$: the Lasso. (Per-observation scaling: λ = 1/(n s).)
# The Laplace density has a kink at 0, so the MAP can be exactly 0 (selection); the Gaussian
# prior only shrinks. The posterior mean under a Laplace prior is never exactly 0: sparsity is a
# property of the MAP.

# %%
X8, names8 = D.design_matrix(data, is_tr)
Xtr, Xte = X8[is_tr], X8[~is_tr]
print("number of coefficients:", X8.shape[1])

t0 = time.time()
lams = lrn.lam_grid(Xtr, ytr, etr)
path_tr = lrn.lasso_path(Xtr, ytr, etr, lams)
ic = lrn.ic_table(path_tr, Xtr, ytr, etr, lams)
folds = list(GroupKFold(n_splits=5).split(Xtr, ytr, groups=tr["ID"]))
ic["CV_dev"] = lrn.cv_lasso(Xtr, ytr, etr, lams, folds)
print("Lasso path + 5-fold CV (by customer), run time:", round(time.time() - t0, 1), "s")
choice = {c: int(ic[c].idxmin()) for c in ["CV_dev", "AIC", "BIC"]}
print(ic.round(4).to_string())
rows = []
for c, k in choice.items():
    b0, b = path_tr[k]
    rows.append({"criterion": c, "lambda": lams[k], "non-zero": int(np.sum(b != 0)),
                 "test deviance": poisson_dev(yte, np.exp(np.log(ete) + b0 + Xte @ b))})
tab8sel = pd.DataFrame(rows); print(tab8sel.to_string(index=False))
ic.to_csv(RES / "step8_lasso_path.csv", index=False); tab8sel.to_csv(RES / "step8_lasso_choice.csv", index=False)

Bp = np.array([b for _, b in path_tr])
plt.figure(figsize=(8, 4))
plt.plot(np.log10(lams), Bp)
for c, col in [("CV_dev", "k"), ("AIC", "g"), ("BIC", "r")]:
    plt.axvline(np.log10(lams[choice[c]]), ls="--", color=col, label=c)
plt.gca().invert_xaxis(); plt.xlabel("log10 λ (strong penalty → weak)"); plt.ylabel("standardised coefficient")
plt.title("Lasso path (Poisson GLM)"); plt.legend(); plt.savefig(FIG / "fig8_lasso_path.png"); plt.show()

# %%
alphas = np.logspace(-6, -1, 11)
cv_r = []
for a in alphas:
    dev = 0
    for tr_i, va_i in folds:
        m = PoissonRegressor(alpha=a, solver="newton-cholesky", max_iter=500).fit(Xtr[tr_i], ytr[tr_i] / etr[tr_i], sample_weight=etr[tr_i])
        dev += poisson_dev(ytr[va_i], m.predict(Xtr[va_i]) * etr[va_i]) * len(va_i)
    cv_r.append(dev / len(ytr))
a_best = alphas[int(np.argmin(cv_r))]
ridge = PoissonRegressor(alpha=a_best, solver="newton-cholesky", max_iter=500).fit(Xtr, ytr / etr, sample_weight=etr)
glm0 = PoissonRegressor(alpha=0.0, solver="newton-cholesky", max_iter=500).fit(Xtr, ytr / etr, sample_weight=etr)
print("ridge CV deviance:", dict(zip(np.round(alphas, 7), np.round(cv_r, 5))))
print(f"best alpha = {a_best:.1e}  (prior sd tau = 1/sqrt(alpha * sum(e)) = {1 / np.sqrt(a_best * etr.sum()):.3f})")
k_cv = choice["CV_dev"]
tab8m = pd.DataFrame({"test deviance": {
    "GLM (no penalty)": poisson_dev(yte, glm0.predict(Xte) * ete),
    "Ridge (CV)": poisson_dev(yte, ridge.predict(Xte) * ete),
    "Lasso (CV)": poisson_dev(yte, np.exp(np.log(ete) + path_tr[k_cv][0] + Xte @ path_tr[k_cv][1]))}})
print(tab8m.round(5).to_string()); tab8m.to_csv(RES / "step8_test_deviance.csv")

coef = pd.DataFrame({"GLM (no penalty)": glm0.coef_, "Ridge (CV)": ridge.coef_, "Lasso (CV)": path_tr[k_cv][1]}, index=names8)
coef.plot.bar(figsize=(13, 4), width=0.8); plt.axhline(0, color="k", lw=0.5)
plt.ylabel("standardised coefficient"); plt.title("Ridge shrinks every coefficient, Lasso sets some to exactly 0")
plt.savefig(FIG / "fig8_coefs.png"); plt.show()
coef.to_csv(RES / "step8_coefficients.csv")

# %%
# our Lasso solver against statsmodels fit_regularized at the CV penalty (same objective:
# -loglik/n + alpha * |beta|_1, intercept not penalised)
lam_cv = lams[k_cv]
t0 = time.time()
glm_sm = sm.GLM(ytr, sm.add_constant(Xtr), family=sm.families.Poisson(), offset=np.log(etr))
res_sm = glm_sm.fit_regularized(method="elastic_net", alpha=np.r_[0.0, np.full(Xtr.shape[1], lam_cv)], L1_wt=1.0)
print("statsmodels run time:", round(time.time() - t0, 1), "s")
comp = pd.DataFrame({"ours": np.r_[path_tr[k_cv][0], path_tr[k_cv][1]], "statsmodels": np.asarray(res_sm.params)},
                    index=["const"] + names8)
print(comp.round(4).to_string())
print("max |difference|:", round(float(np.abs(comp["ours"] - comp["statsmodels"]).max()), 4),
      "| same zero pattern:", bool(np.array_equal(comp["ours"] == 0, np.abs(comp["statsmodels"]) < 1e-8)))

# %% [markdown]
# ### Monte Carlo #4: support recovery
# **Reference world.** GLM oracle: unpenalised Poisson GLM on all the data (same design), then the
# third of the coefficients with the smallest |β| set to 0. Covariates and exposures = real rows
# sampled without replacement (n = 10,000), $Y\sim\text{Poisson}(\mu^*)$. R = 300 (brief).
# Selectors: 5-fold CV, AIC, BIC on the Lasso path (df = non-zero coefficients + 1).
# Prediction error = excess deviance mean $d(\mu^*,\hat\mu)$ on the whole population.

# %%
glm_all = PoissonRegressor(alpha=0.0, solver="newton-cholesky", max_iter=500).fit(X8, y / e, sample_weight=e)
beta_true = glm_all.coef_.copy(); p8 = len(beta_true)
beta_true[np.argsort(np.abs(beta_true))[: p8 // 3]] = 0.0
b0_true = glm_all.intercept_
support = beta_true != 0
mu_true = np.exp(np.log(e) + b0_true + X8 @ beta_true)
print(f"{support.sum()} non-zero and {(~support).sum()} zero coefficients;",
      "smallest non-zero |beta|:", round(float(np.abs(beta_true[support]).min()), 4))

R8, n8, K8 = 300, 10_000, 5
rng8 = np.random.default_rng(SEED + 8)                         # seed 2034
crit = ["CV", "AIC", "BIC"]
res8 = {c: {"exact": [], "FPR": [], "TPR": [], "size": [], "pred": []} for c in crit}
t0 = time.time()
for r in range(R8):
    idx = rng8.choice(len(e), size=n8, replace=False)
    Xs, es = X8[idx], e[idx]
    Ys = rng8.poisson(mu_true[idx])
    lams_s = lrn.lam_grid(Xs, Ys, es)
    path_s = lrn.lasso_path(Xs, Ys, es, lams_s)
    ic_s = lrn.ic_table(path_s, Xs, Ys, es, lams_s)
    fold_id = rng8.integers(0, K8, size=n8)
    folds_s = [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(K8)]
    cv_s = lrn.cv_lasso(Xs, Ys, es, lams_s, folds_s)
    picks = {"CV": int(np.argmin(cv_s)), "AIC": int(ic_s["AIC"].idxmin()), "BIC": int(ic_s["BIC"].idxmin())}
    for c, k in picks.items():
        b0, b = path_s[k]
        sel = b != 0
        res8[c]["exact"].append(np.array_equal(sel, support))
        res8[c]["FPR"].append(np.mean(sel[~support]))
        res8[c]["TPR"].append(np.mean(sel[support]))
        res8[c]["size"].append(sel.sum())
        res8[c]["pred"].append(poisson_dev(mu_true, np.exp(np.log(e) + b0 + X8 @ b)))
print("seed 2034, R = 300, n = 10000, run time:", round(time.time() - t0, 1), "s")
rows = []
for c in crit:
    d = {k: np.array(v, float) for k, v in res8[c].items()}
    pe = d["exact"].mean()
    rows.append({"criterion": c, "P(exact support)": pe, "se": np.sqrt(pe * (1 - pe) / R8),
                 "false positive rate": d["FPR"].mean(), "se_FPR": d["FPR"].std(ddof=1) / np.sqrt(R8),
                 "true positive rate": d["TPR"].mean(), "se_TPR": d["TPR"].std(ddof=1) / np.sqrt(R8),
                 "model size": d["size"].mean(),
                 "excess deviance": d["pred"].mean(), "se_pred": d["pred"].std(ddof=1) / np.sqrt(R8)})
tab8 = pd.DataFrame(rows).set_index("criterion")
print(f"true model size: {support.sum()}")
print(tab8.round(4).to_string())
tab8.to_csv(RES / "step8_mc_selection.csv")

fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
for a_, (m, s) in zip(ax, [("P(exact support)", "se"), ("false positive rate", "se_FPR"),
                           ("true positive rate", "se_TPR"), ("excess deviance", "se_pred")]):
    a_.bar(tab8.index, tab8[m], yerr=1.96 * tab8[s], capsize=4, color=["C0", "C1", "C2"]); a_.set_title(m)
plt.tight_layout(); plt.savefig(FIG / "fig8_mc_selection.png"); plt.show()

# %% [markdown]
# **Why the best selector is not the best predictor.** One knob (λ) controls both selection and
# shrinkage. Removing every noise variable needs a large penalty (BIC: log n per parameter,
# consistent selection), but a large penalty also shrinks the true large coefficients, which costs
# prediction. Prediction prefers a smaller λ: a few small noise coefficients cost little, while
# shrinking strong effects costs a lot (AIC and CV are prediction-oriented, AIC ≈ leave-one-out).

# %% [markdown]
# ## Step 9: Full Poisson GLM, Monte Carlo #5
# ### 9.1 Poisson GLM with log link and offset log(e); coefficients as rate ratios

# %%
t0 = time.time()
glm_p = smf.glm(D.GLM_FORMULA, data=tr, family=sm.families.Poisson(), offset=np.log(tr["e"])).fit()
print("fit time:", round(time.time() - t0, 1), "s | n =", int(glm_p.nobs), "| parameters:", len(glm_p.params))
ci = glm_p.conf_int()
rr = pd.DataFrame({"coef": glm_p.params, "SE": glm_p.bse, "rate ratio": np.exp(glm_p.params),
                   "RR 95% lo": np.exp(ci[0]), "RR 95% hi": np.exp(ci[1]), "p-value": glm_p.pvalues})
print(rr.round(4).to_string())
rr.to_csv(RES / "step9_rate_ratios.csv")

# %% [markdown]
# ### 9.2 Wald tests and likelihood-ratio tests on blocks of variables

# %%
wald = glm_p.wald_test_terms(scalar=True).summary_frame()
terms = [t.strip() for t in D.GLM_FORMULA.split("~")[1].split(" + ")]
rows = []
for t in terms:
    reduced = "Y ~ " + " + ".join(x for x in terms if x != t)
    m_red = smf.glm(reduced, data=tr, family=sm.families.Poisson(), offset=np.log(tr["e"])).fit()
    lr = 2 * (glm_p.llf - m_red.llf); df_ = int(glm_p.df_model - m_red.df_model)
    rows.append({"term": t, "df": df_, "LR": lr, "p (LR)": stats.chi2.sf(lr, df_)})
lrt = pd.DataFrame(rows).set_index("term")
stat_col = "statistic" if "statistic" in wald.columns else "chi2"     # name differs across statsmodels versions
p_col = "pvalue" if "pvalue" in wald.columns else "P>chi2"
lrt["Wald chi2"] = wald[stat_col].reindex(lrt.index).to_numpy()
lrt["p (Wald)"] = wald[p_col].reindex(lrt.index).to_numpy()
print(lrt.round(4).to_string())
lrt.to_csv(RES / "step9_block_tests.csv")

# %% [markdown]
# ### 9.3 Diagnostics: residuals, dispersion, calibration by decile (test set)

# %%
phi = glm_p.pearson_chi2 / glm_p.df_resid
print(f"Pearson dispersion phi = {phi:.3f} | deviance / df = {glm_p.deviance / glm_p.df_resid:.3f}")
mu_tr = glm_p.fittedvalues.to_numpy()
mu_te = glm_p.predict(te, offset=np.log(te["e"])).to_numpy()
print("test deviance GLM:", round(poisson_dev(yte, mu_te), 5))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
binr = pd.qcut(pd.Series(mu_tr / etr).rank(method="first"), 20, labels=False)
rp = pd.DataFrame({"bin": binr, "pearson": glm_p.resid_pearson.to_numpy(), "deviance": glm_p.resid_deviance.to_numpy(),
                   "fit": mu_tr / etr}).groupby("bin").mean()
ax[0].plot(rp["fit"], rp["pearson"], "o-", label="Pearson"); ax[0].plot(rp["fit"], rp["deviance"], "s-", label="deviance")
ax[0].axhline(0, color="grey", ls="--"); ax[0].set_xlabel("fitted rate (20 bins)"); ax[0].set_ylabel("mean residual")
ax[0].set_title("Binned residuals (train)"); ax[0].legend()
cal = lrn.calibration_table(yte, ete, mu_te)
ax[1].plot(cal["predicted"], cal["observed"], "o-"); lim = [0, cal[["predicted", "observed"]].max().max() * 1.05]
ax[1].plot(lim, lim, "k--"); ax[1].set_xlabel("predicted rate"); ax[1].set_ylabel("observed rate")
ax[1].set_title("Calibration by decile (test)")
calx = te.assign(mu=mu_te).assign(bin=lambda d: pd.qcut(d["e"].rank(method="first"), 10, labels=False))
calx = calx.groupby("bin").agg(e_mean=("e", "mean"), y=("Y", "sum"), mu=("mu", "sum"))
ax[2].plot(calx["e_mean"], calx["y"] / calx["mu"], "o-"); ax[2].axhline(1, color="k", ls="--")
ax[2].set_xlabel("mean exposure (decile)"); ax[2].set_ylabel("observed / predicted claims")
ax[2].set_title("Proportionality to exposure (test)")
plt.tight_layout(); plt.savefig(FIG / "fig9_diagnostics.png"); plt.show()
print(cal[["observed", "predicted"]].round(4).T.to_string())
print("observed/predicted by exposure decile:", (calx["y"] / calx["mu"]).round(3).to_list())

# %% [markdown]
# ### 9.4 Overdispersion three ways: quasi-Poisson, robust (sandwich) SE, negative binomial GLM

# %%
glm_q = smf.glm(D.GLM_FORMULA, data=tr, family=sm.families.Poisson(), offset=np.log(tr["e"])).fit(scale="X2")
glm_r = smf.glm(D.GLM_FORMULA, data=tr, family=sm.families.Poisson(), offset=np.log(tr["e"])).fit(cov_type="HC0")
glm_c = smf.glm(D.GLM_FORMULA, data=tr, family=sm.families.Poisson(), offset=np.log(tr["e"])).fit(
    cov_type="cluster", cov_kwds={"groups": tr["ID"].to_numpy()})
t0 = time.time()
nb_glm = smf.negativebinomial(D.GLM_FORMULA, data=tr, offset=np.log(tr["e"])).fit(
    start_params=np.r_[glm_p.params.to_numpy(), 1.0], method="newton", maxiter=100, disp=0)
print("NB GLM fit time:", round(time.time() - t0, 1), "s | alpha =", round(nb_glm.params["alpha"], 4),
      "| converged:", nb_glm.mle_retvals["converged"])
se = pd.DataFrame({"Poisson naive": glm_p.bse, "quasi-Poisson": glm_q.bse, "robust HC0": glm_r.bse,
                   "cluster by customer": glm_c.bse, "NB GLM": nb_glm.bse.drop("alpha")})
print("ratio of standard errors to the naive Poisson SE (median over coefficients):")
print((se.div(se["Poisson naive"], axis=0)).median().round(3).to_string())
print(se.round(4).to_string())
se.to_csv(RES / "step9_standard_errors.csv")
mu_nb_te = nb_glm.predict(te, offset=np.log(te["e"])).to_numpy()
print(f"log-lik train: Poisson {glm_p.llf:.1f} | NB {nb_glm.llf:.1f};  AIC: Poisson {glm_p.aic:.1f} | NB {nb_glm.aic:.1f}")
print("test deviance: Poisson GLM", round(poisson_dev(yte, mu_te), 5), "| NB GLM mean", round(poisson_dev(yte, mu_nb_te), 5))

# %% [markdown]
# ### 9.5 Robustness to the dependence within a customer: one row per customer
# A customer has up to 4 yearly rows and their counts are strongly linked (step 1). We keep
# **one random row per customer** (all calendar years stay present), refit the same Poisson GLM
# and compare with the fit on all rows. If the conclusions are stable, the dependence mostly
# affects the standard errors (handled by the cluster-robust SE above), not the estimates.

# %%
rng95 = np.random.default_rng(SEED + 95)                        # seed 2121
one = tr.sample(frac=1.0, random_state=rng95).drop_duplicates("ID")
glm_one = smf.glm(D.GLM_FORMULA, data=one, family=sm.families.Poisson(), offset=np.log(one["e"])).fit()
glm_one_q = smf.glm(D.GLM_FORMULA, data=one, family=sm.families.Poisson(), offset=np.log(one["e"])).fit(scale="X2")
rob = pd.DataFrame({"coef all rows": glm_p.params, "SE cluster (all rows)": glm_c.bse,
                    "coef one row": glm_one.params, "SE quasi (one row)": glm_one_q.bse})
rob["difference / SE"] = (rob["coef one row"] - rob["coef all rows"]) / rob["SE quasi (one row)"]
rob["same sign"] = np.sign(rob["coef one row"]) == np.sign(rob["coef all rows"])
sig_all = glm_c.pvalues < 0.05; sig_one = glm_one_q.pvalues < 0.05
print(f"seed 2121 | rows: all {len(tr)}, one per customer {len(one)} | dispersion one row: "
      f"{glm_one.pearson_chi2 / glm_one.df_resid:.3f}")
print("correlation of the coefficients:", round(np.corrcoef(rob['coef all rows'][1:], rob['coef one row'][1:])[0, 1], 3),
      "| same sign:", int(rob["same sign"].sum()), "of", len(rob),
      "| |difference| < 2 SE:", int((rob["difference / SE"].abs() < 2).sum()), "of", len(rob))
print("significant at 5%: all rows (cluster SE)", int(sig_all.sum()), "| one row (quasi SE)", int(sig_one.sum()),
      "| agree on", int((sig_all == sig_one).sum()), "of", len(rob))
print(rob.round(4).to_string())
rob.to_csv(RES / "step9_one_row_per_customer.csv")

# %% [markdown]
# ### Monte Carlo #5: coverage of Wald intervals under an overdispersed oracle
# **Reference world.** NB GLM (12 coefficients, for computing time) fitted on all the data:
# $\mu_i=e_i\exp(x_i^\top\beta)$, $Y_i\sim NB(\mu_i,\alpha)$. Rows sampled with replacement
# (n = 2,000). Each replicate fits the **Poisson** GLM (its mean is correct, so β̂ is consistent)
# and builds 95% intervals: naive Wald, robust sandwich (HC0), parametric bootstrap
# (B = 200, percentile) from a Poisson world and from an NB world with α estimated by moments.
# R = 1,000.

# %%
def small_design(df):
    X = pd.DataFrame({
        "const": 1.0,
        "Van": (df["Type_risk"] == "Van").astype(float), "Motorbike": (df["Type_risk"] == "Motorbike").astype(float),
        "Half_yearly": (df["Payment"] == "Half-yearly").astype(float),
        "Y2017": (df["Year"] == "2017").astype(float), "Y2018": (df["Year"] == "2018").astype(float),
        "Urban": (df["Area"] == "Urban").astype(float), "Second_driver": (df["Second_driver"] == "Yes").astype(float),
        "Broker": (df["Channel"] == "Broker").astype(float),
        "log_Power_c": np.log(df["Power"]) - np.log(df["Power"]).mean(),
        "LicYears_10": (df["LicYears"] - df["LicYears"].mean()) / 10,
        "VehAge_10": (df["VehAge"] - df["VehAge"].mean()) / 10})
    return X


Xs_df = small_design(data); Xs_all = Xs_df.to_numpy(); pnames = list(Xs_df.columns)
nb_or = sm.NegativeBinomial(y, Xs_all, offset=np.log(e)).fit(method="newton", maxiter=100, disp=0)
beta_nb = nb_or.params[:-1]; alpha_or = nb_or.params[-1]
print("oracle alpha =", round(alpha_or, 4)); print(pd.Series(beta_nb, index=pnames).round(4).to_string())

R9, n9, B9 = 1000, 2000, 200
rng9 = np.random.default_rng(SEED + 9)                          # seed 2035
z975 = stats.norm.ppf(0.975)
methods = ["naive Wald", "robust (sandwich)", "bootstrap (Poisson world)", "bootstrap (NB world)"]
cover = {m: np.zeros((R9, len(pnames)), bool) for m in methods}
width = {m: np.zeros((R9, len(pnames))) for m in methods}
k_or = 1 / alpha_or
t0 = time.time()
for r in range(R9):
    idx = rng9.integers(0, len(e), n9)
    X, off = Xs_all[idx], np.log(e[idx])
    mu = np.exp(off + X @ beta_nb)
    Yr = rng9.poisson(mu * rng9.gamma(k_or, 1 / k_or, n9))
    bh, H, muh = lrn.irls_poisson(X, Yr[None, :], off)
    naive, robust = lrn.glm_covariances(X, Yr[None, :], muh, H)
    bh, muh = bh[0], muh[0]
    for m, V in [("naive Wald", naive[0]), ("robust (sandwich)", robust[0])]:
        s = np.sqrt(np.diag(V))
        lo, hi = bh - z975 * s, bh + z975 * s
        cover[m][r] = (lo <= beta_nb) & (beta_nb <= hi); width[m][r] = hi - lo
    a_mm = max(np.sum((Yr - muh) ** 2 - Yr) / np.sum(muh ** 2), 1e-6)
    for m, Yb in [("bootstrap (Poisson world)", rng9.poisson(muh, size=(B9, n9))),
                  ("bootstrap (NB world)", rng9.poisson(muh * rng9.gamma(1 / a_mm, a_mm, size=(B9, n9))))]:
        bb, _, _ = lrn.irls_poisson(X, Yb, off)
        lo, hi = np.quantile(bb, [0.025, 0.975], axis=0)
        cover[m][r] = (lo <= beta_nb) & (beta_nb <= hi); width[m][r] = hi - lo
print("seed 2035, R = 1000, B = 200, n = 2000, run time:", round(time.time() - t0, 1), "s")

cov9 = pd.DataFrame({m: cover[m].mean(0) for m in methods}, index=pnames)
cov9.loc["AVERAGE"] = cov9.mean()
se9 = np.sqrt(cov9 * (1 - cov9) / R9)
print("coverage of 95% intervals (MC se about", round(float(se9.iloc[:-1].max().max()), 3), ")")
print(cov9.round(3).to_string())
wid9 = pd.DataFrame({m: width[m].mean(0) for m in methods}, index=pnames)
print("\nmean width:\n", wid9.round(3).to_string())
cov9.to_csv(RES / "step9_mc_coverage.csv"); wid9.to_csv(RES / "step9_mc_width.csv")

plt.figure(figsize=(9, 4))
for i, m in enumerate(methods):
    plt.errorbar(np.arange(len(pnames)) + (i - 1.5) * 0.18, cov9[m].iloc[:-1], yerr=1.96 * se9[m].iloc[:-1],
                 fmt="o", capsize=2, label=m)
plt.axhline(0.95, color="k", ls="--"); plt.xticks(range(len(pnames)), pnames, rotation=45)
plt.ylabel("coverage"); plt.title("Coverage of 95% intervals, Poisson GLM under an NB world"); plt.legend(fontsize=8)
plt.savefig(FIG / "fig9_mc_coverage.png"); plt.show()
