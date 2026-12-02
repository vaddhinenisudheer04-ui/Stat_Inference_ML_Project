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
# # Part III: Bridge to machine learning (steps 10 to 12)
# Same data, cleaning and customer split as Parts I-II.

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
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from mcproject import data as D, learning as lrn, mixture as mix

SEED = 2026
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.width", 160)

data, _ = D.load_clean()
y = data["Y"].to_numpy(); e = data["e"].to_numpy()
CONT, CAT = D.CONT, D.CAT
poisson_dev = lrn.poisson_dev
is_tr = D.split_by_customer(data, 0.7, seed=SEED + 6)            # same split as step 6
tr, te = data[is_tr], data[~is_tr]
ytr, etr, yte, ete = y[is_tr], e[is_tr], y[~is_tr], e[~is_tr]
groups_tr = tr["ID"].to_numpy()
folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr)), ytr, groups=groups_tr))
print(data.shape, "| train", len(tr), "| test", len(te))

# %% [markdown]
# ## Step 10: Classical models vs machine learning, Monte Carlo #6
# Common loss: Poisson deviance (= negative log-likelihood up to a constant). Each model is
# "loss + regularisation":
#
# | Model | Loss | Regularisation / capacity control |
# |---|---|---|
# | Poisson GLM (step 9) | Poisson deviance | none (fixed small design: main effects) |
# | Ridge Poisson GLM (splines) | Poisson deviance | L2 penalty α‖β‖², α by CV |
# | Regression tree | Poisson deviance (split criterion) | number of leaves (by CV) |
# | Gradient boosting | Poisson deviance | learning rate, leaf size, early stopping |
# | k nearest neighbours | local Poisson deviance: the local MLE Σy/Σe of the k neighbours | k (by validation) |

# %%
preds, fit_times = {}, {}
lam_tr = ytr.sum() / etr.sum()
preds["constant"] = lam_tr * ete

# 1. classical Poisson GLM (step 9 formula)
t0 = time.time()
glm = smf.glm(D.GLM_FORMULA, data=tr, family=sm.families.Poisson(), offset=np.log(tr["e"])).fit()
preds["Poisson GLM"] = glm.predict(te, offset=np.log(te["e"])).to_numpy()
fit_times["Poisson GLM"] = time.time() - t0

# 2. ridge Poisson GLM on the spline design, alpha by grouped 5-fold CV
X8, names8 = D.design_matrix(data, is_tr)
Xtr8, Xte8 = X8[is_tr], X8[~is_tr]
t0 = time.time()
cv = {}
for a in [1e-5, 1e-4, 1e-3, 1e-2]:
    dev = 0
    for tr_i, va_i in folds:
        m = PoissonRegressor(alpha=a, solver="newton-cholesky", max_iter=500).fit(Xtr8[tr_i], ytr[tr_i] / etr[tr_i], sample_weight=etr[tr_i])
        dev += poisson_dev(ytr[va_i], m.predict(Xtr8[va_i]) * etr[va_i]) * len(va_i)
    cv[a] = dev / len(ytr)
a_best = min(cv, key=cv.get)
ridge = PoissonRegressor(alpha=a_best, solver="newton-cholesky", max_iter=500).fit(Xtr8, ytr / etr, sample_weight=etr)
preds["Ridge GLM"] = ridge.predict(Xte8) * ete
fit_times["Ridge GLM"] = time.time() - t0
print("ridge CV:", {k: round(v, 5) for k, v in cv.items()}, "-> alpha", a_best)

# tree-based models use the raw covariates (categories as integer codes)
feat = CONT + CAT
X_all = data[feat].copy()
for c in CAT:
    X_all[c] = X_all[c].astype("category").cat.codes
Xtr_t, Xte_t = X_all[is_tr], X_all[~is_tr]
is_cat = [c in CAT for c in feat]

# 3. regression tree with the Poisson criterion, number of leaves by CV
t0 = time.time()
cv = {}
for leaves in [8, 16, 32, 64, 128, 256]:
    dev = 0
    for tr_i, va_i in folds:
        m = DecisionTreeRegressor(criterion="poisson", max_leaf_nodes=leaves, min_samples_leaf=200, random_state=SEED)
        m.fit(Xtr_t.iloc[tr_i], ytr[tr_i] / etr[tr_i], sample_weight=etr[tr_i])
        dev += poisson_dev(ytr[va_i], np.maximum(m.predict(Xtr_t.iloc[va_i]), 1e-6) * etr[va_i]) * len(va_i)
    cv[leaves] = dev / len(ytr)
leaves_best = min(cv, key=cv.get)
tree = DecisionTreeRegressor(criterion="poisson", max_leaf_nodes=leaves_best, min_samples_leaf=200, random_state=SEED)
tree.fit(Xtr_t, ytr / etr, sample_weight=etr)
preds["Tree"] = np.maximum(tree.predict(Xte_t), 1e-6) * ete
fit_times["Tree"] = time.time() - t0
print("tree CV:", {k: round(v, 5) for k, v in cv.items()}, "-> leaves", leaves_best)

# 4. gradient boosting with the Poisson loss: leaf size by CV, number of trees by early stopping
t0 = time.time()
cv, iters = {}, {}
for leaves in [7, 15, 31]:
    dev, its = 0, []
    for tr_i, va_i in folds:
        m = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=1000, max_leaf_nodes=leaves,
                                          min_samples_leaf=200, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, categorical_features=is_cat, random_state=SEED)
        m.fit(Xtr_t.iloc[tr_i], ytr[tr_i] / etr[tr_i], sample_weight=etr[tr_i])
        dev += poisson_dev(ytr[va_i], m.predict(Xtr_t.iloc[va_i]) * etr[va_i]) * len(va_i); its.append(m.n_iter_)
    cv[leaves] = dev / len(ytr); iters[leaves] = int(np.mean(its))
gb_leaves = min(cv, key=cv.get); gb_iter = iters[gb_leaves]
gb_params = dict(loss="poisson", learning_rate=0.05, max_iter=gb_iter, max_leaf_nodes=gb_leaves, min_samples_leaf=200,
                 early_stopping=False, categorical_features=is_cat, random_state=SEED)
gbm = HistGradientBoostingRegressor(**gb_params).fit(Xtr_t, ytr / etr, sample_weight=etr)
preds["Gradient boosting"] = gbm.predict(Xte_t) * ete
fit_times["Gradient boosting"] = time.time() - t0
print("boosting CV:", {k: round(v, 5) for k, v in cv.items()}, "| trees:", iters, "-> leaves", gb_leaves, "trees", gb_iter)

# 5. k nearest neighbours on standardised covariates; k chosen on a customer hold-out inside train
Zk = pd.concat([(data[CONT] - data.loc[is_tr, CONT].mean()) / data.loc[is_tr, CONT].std(),
                pd.get_dummies(data[CAT].astype(str), drop_first=True, dtype=float)], axis=1).to_numpy()
Ztr, Zte = Zk[is_tr], Zk[~is_tr]
t0 = time.time()
tr_i, va_i = folds[0]
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=2000).fit(Ztr[tr_i])
idx = nn.kneighbors(Ztr[va_i], return_distance=False)
cv = {}
for k in [50, 100, 200, 500, 1000, 2000]:
    rate = ytr[tr_i][idx[:, :k]].sum(1) / etr[tr_i][idx[:, :k]].sum(1)
    cv[k] = poisson_dev(ytr[va_i], np.maximum(rate, 1e-6) * etr[va_i])
k_best = min(cv, key=cv.get)
preds["kNN"] = np.maximum(lrn.knn_rate(Ztr, ytr, etr, Zte, k_best), 1e-6) * ete
fit_times["kNN"] = time.time() - t0
print("kNN validation deviance:", {k: round(v, 5) for k, v in cv.items()}, "-> k", k_best)

# %%
rows = []
for name, mu in preds.items():
    ce, cy, gini = lrn.lorenz_gini(yte, ete, mu / ete)
    rows.append({"model": name, "test deviance": poisson_dev(yte, mu),
                 "deviance explained %": 100 * (1 - poisson_dev(yte, mu) / poisson_dev(yte, preds["constant"])),
                 "Gini": gini, "pred/obs total": mu.sum() / yte.sum(), "fit time s": fit_times.get(name, 0)})
tab10 = pd.DataFrame(rows).set_index("model")
print(tab10.round(4).to_string())
tab10.to_csv(RES / "step10_model_comparison.csv")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name, mu in preds.items():
    if name == "constant":
        continue
    cal = lrn.calibration_table(yte, ete, mu)
    ax[0].plot(cal["predicted"], cal["observed"], "o-", label=name)
    ce, cy, gini = lrn.lorenz_gini(yte, ete, mu / ete)
    ax[1].plot(ce, cy, label=f"{name} (Gini {gini:.3f})")
lim = [0, 1.6]
ax[0].plot(lim, lim, "k--"); ax[0].set_xlabel("predicted rate (decile)"); ax[0].set_ylabel("observed rate")
ax[0].set_title("Calibration by decile (test)"); ax[0].legend(fontsize=8)
ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set_xlabel("share of exposure (lowest predicted risk first)")
ax[1].set_ylabel("share of claims"); ax[1].set_title("Lorenz curves (test)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "fig10_calibration_lorenz.png"); plt.show()

# %% [markdown]
# ### Learning curves (GLM vs gradient boosting): bias or variance?

# %%
rng10 = np.random.default_rng(SEED + 10)                         # seed 2036
ids_tr = np.unique(groups_tr); rng10.shuffle(ids_tr)
rows = []; t0 = time.time()
for frac in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
    keep = np.isin(groups_tr, ids_tr[: int(frac * len(ids_tr))])
    m1 = PoissonRegressor(alpha=a_best, solver="newton-cholesky", max_iter=500).fit(Xtr8[keep], ytr[keep] / etr[keep], sample_weight=etr[keep])
    m2 = HistGradientBoostingRegressor(**gb_params).fit(Xtr_t[keep], ytr[keep] / etr[keep], sample_weight=etr[keep])
    for name, m, Xa, Xb in [("Ridge GLM", m1, Xtr8, Xte8), ("Gradient boosting", m2, Xtr_t, Xte_t)]:
        rows.append({"model": name, "train rows": int(keep.sum()),
                     "train deviance": poisson_dev(ytr[keep], m.predict(Xa[keep]) * etr[keep]),
                     "test deviance": poisson_dev(yte, m.predict(Xb) * ete)})
print("run time:", round(time.time() - t0, 1), "s")
lc = pd.DataFrame(rows); print(lc.round(5).to_string(index=False))
lc.to_csv(RES / "step10_learning_curves.csv", index=False)
plt.figure(figsize=(7, 4))
for i, name in enumerate(["Ridge GLM", "Gradient boosting"]):
    t = lc[lc.model == name]
    plt.plot(t["train rows"], t["train deviance"], "o--", color=f"C{i}", label=f"{name}: train")
    plt.plot(t["train rows"], t["test deviance"], "o-", color=f"C{i}", label=f"{name}: test")
plt.xscale("log"); plt.xlabel("training rows"); plt.ylabel("mean Poisson deviance"); plt.legend(fontsize=8)
plt.title("Learning curves"); plt.savefig(FIG / "fig10_learning_curves.png"); plt.show()

# %% [markdown]
# ### Monte Carlo #6: is the gap between the best model and the GLM significant?
# (1) Repeated random splits by customer (70/30), R = 50: refit both models, record the test
# deviance difference. The splits overlap, so the naive t-interval is too narrow; we also report the
# Nadeau-Bengio corrected interval (variance × (1/R + n_test/n_train)).
# (2) Paired bootstrap of the deviance difference on the main test set, resampling customers
# (B = 2,000).

# %%
best = tab10.drop("constant")["test deviance"].idxmin()
print("best model on the main test set:", best)
rng10b = np.random.default_rng(SEED + 101)                       # seed 2127
R10 = 50
diffs = []; t0 = time.time()
for r in range(R10):
    tr_r = D.split_by_customer(data, 0.7, seed=int(rng10b.integers(1e9)))
    d_tr, d_te = data[tr_r], data[~tr_r]
    g_r = smf.glm(D.GLM_FORMULA, data=d_tr, family=sm.families.Poisson(), offset=np.log(d_tr["e"])).fit()
    dev_glm = poisson_dev(y[~tr_r], g_r.predict(d_te, offset=np.log(d_te["e"])).to_numpy())
    b_r = HistGradientBoostingRegressor(**gb_params).fit(X_all[tr_r], y[tr_r] / e[tr_r], sample_weight=e[tr_r])
    dev_best = poisson_dev(y[~tr_r], b_r.predict(X_all[~tr_r]) * e[~tr_r])
    diffs.append(dev_glm - dev_best)
diffs = np.array(diffs)
print("seed 2127, R = 50 splits, run time:", round(time.time() - t0, 1), "s")
mdiff, sdiff = diffs.mean(), diffs.std(ddof=1)
naive_half = stats.t.ppf(0.975, R10 - 1) * sdiff / np.sqrt(R10)
nb_half = stats.t.ppf(0.975, R10 - 1) * sdiff * np.sqrt(1 / R10 + 0.3 / 0.7)
print(f"GLM deviance - boosting deviance: mean {mdiff:.5f}, sd {sdiff:.5f}, positive in {np.mean(diffs > 0):.0%} of splits")
print(f"naive 95% CI [{mdiff - naive_half:.5f}, {mdiff + naive_half:.5f}] | Nadeau-Bengio 95% CI [{mdiff - nb_half:.5f}, {mdiff + nb_half:.5f}]")

# paired bootstrap by customer on the main test set
d_i = None
y_te = yte.astype(float)
def unit_dev(yy, mu):
    ylog = np.where(yy > 0, yy * np.log(np.where(yy > 0, yy, 1) / mu), 0.0)
    return 2 * (ylog - (yy - mu))
d_i = unit_dev(y_te, preds["Poisson GLM"]) - unit_dev(y_te, preds["Gradient boosting"])
cust = pd.factorize(te["ID"])[0]
sum_c = np.bincount(cust, weights=d_i); n_c = np.bincount(cust)
B10 = 2000
rng10c = np.random.default_rng(SEED + 102)                       # seed 2128
boot = np.empty(B10)
for b in range(B10):
    w = np.bincount(rng10c.integers(0, len(n_c), len(n_c)), minlength=len(n_c))
    boot[b] = (w * sum_c).sum() / (w * n_c).sum()
print(f"paired bootstrap (B = 2000, seed 2128): mean difference {d_i.mean():.5f}, "
      f"95% CI [{np.quantile(boot, 0.025):.5f}, {np.quantile(boot, 0.975):.5f}], P(diff <= 0) = {np.mean(boot <= 0):.4f}")
pd.DataFrame({"split": np.arange(R10), "GLM minus boosting": diffs}).to_csv(RES / "step10_repeated_splits.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(diffs, bins=15); ax[0].axvline(0, color="k", ls="--"); ax[0].set_title("Repeated splits: GLM − boosting deviance")
ax[1].hist(boot, bins=40); ax[1].axvline(0, color="k", ls="--"); ax[1].set_title("Paired bootstrap of the difference")
plt.tight_layout(); plt.savefig(FIG / "fig10_mc_gap.png"); plt.show()

# %% [markdown]
# ## Step 11: Mixtures, EM and the aggregate quantity, Monte Carlo #7
# ### 11.1 Distribution of the amounts (one amount per claim: policies with exactly one claim)

# %%
x = D.claim_amounts(data)
desc = pd.Series({"n": len(x), "mean": x.mean(), "median": np.median(x), "sd": x.std(ddof=1),
                  "CV": x.std(ddof=1) / x.mean(), "skewness": stats.skew(x), "kurtosis (excess)": stats.kurtosis(x),
                  "q90": np.quantile(x, 0.9), "q99": np.quantile(x, 0.99), "q99.9": np.quantile(x, 0.999), "max": x.max(),
                  "skewness of log X": stats.skew(np.log(x))})
print(desc.round(3).to_string())
vc = pd.Series(x).value_counts()
print("\nmost repeated values:\n", vc.head(10).to_string())
print("distinct values:", len(vc), "| share of the 10 most repeated values:", round(vc.head(10).sum() / len(x), 3))
desc.to_csv(RES / "step11_amount_summary.csv")

atoms = vc[vc >= 0.01 * len(x)]                                   # repeated values >= 1% of claims
rest = x[~np.isin(x, atoms.index)]
print(f"atoms (fixed amounts, >= 1% each): {atoms.to_dict()} -> {atoms.sum() / len(x):.1%} of claims")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].hist(np.log(x), bins=150); ax[0].set_xlabel("log amount"); ax[0].set_title("log amounts: spikes = repeated values")
xs = np.sort(x); surv = 1 - np.arange(1, len(xs) + 1) / (len(xs) + 1)
ax[1].loglog(xs, surv, "."); ax[1].set_xlabel("amount"); ax[1].set_ylabel("P(X > x)"); ax[1].set_title("Survival (log-log): tail")
u = np.quantile(x, np.linspace(0.5, 0.995, 60))
ax[2].plot(u, [x[x > t].mean() - t for t in u], "o-"); ax[2].set_xlabel("threshold u"); ax[2].set_ylabel("mean excess E[X-u | X>u]")
ax[2].set_title("Mean excess function")
plt.tight_layout(); plt.savefig(FIG / "fig11_amounts.png"); plt.show()

# %% [markdown]
# ### 11.2-11.3 EM by hand for a mixture of K log-normals; K by BIC; GaussianMixture and k-means
# The repeated values are modelled as atoms (point masses with their observed frequencies); a
# continuous density would put infinite likelihood on them. EM runs on the other amounts.
# E-step: responsibilities $r_{ik}\propto w_k\,\phi(\log x_i;m_k,s_k)$; M-step: weighted means,
# variances and weights. Each iteration cannot decrease the log-likelihood.

# %%
t0 = time.time()
em_fits = {K: mix.em_lognormal(rest, K, n_init=5, rng=SEED + K) for K in range(1, 8)}
print("EM run time:", round(time.time() - t0, 1), "s")
bic = pd.DataFrame({K: {"loglik": f["loglik"], "parameters": f["n_par"], "BIC": f["BIC"], "iterations": f["n_iter"]}
                    for K, f in em_fits.items()}).T
print(bic.round(1).to_string())
K_best = int(bic["BIC"].idxmin())
fit = em_fits[K_best]
print(f"\nchosen K = {K_best}\nweights {np.round(fit['w'], 3)}\nmedians exp(m) {np.round(np.exp(fit['m']), 1)}\nsd of log {np.round(fit['s'], 3)}")
print("log-likelihood never decreases:", bool(np.all(np.diff(fit["trace"]) > -1e-6)))
bic.to_csv(RES / "step11_em_bic.csv")

zr = np.log(rest).reshape(-1, 1)
gm = GaussianMixture(n_components=K_best, n_init=5, random_state=SEED).fit(zr)
ll_gm = gm.score(zr) * len(rest) - np.log(rest).sum()
km = KMeans(n_clusters=K_best, n_init=10, random_state=SEED).fit(zr)
lab_em = np.argmax(np.log(fit["w"]) + stats.norm.logpdf(zr, fit["m"], fit["s"]), axis=1)
order_gm = np.argsort(gm.means_.ravel())
comp = pd.DataFrame({"EM weight": fit["w"], "EM median": np.exp(fit["m"]), "EM sd(log)": fit["s"],
                     "GMM weight": gm.weights_[order_gm], "GMM median": np.exp(gm.means_.ravel()[order_gm]),
                     "k-means share": np.bincount(km.labels_, minlength=K_best)[np.argsort(km.cluster_centers_.ravel())] / len(rest),
                     "k-means center": np.exp(np.sort(km.cluster_centers_.ravel()))})
print(comp.round(3).to_string())
print(f"log-lik: our EM {fit['loglik']:.1f} | sklearn GaussianMixture {ll_gm:.1f}")
print("adjusted Rand index, EM hard labels vs k-means:", round(adjusted_rand_score(lab_em, km.labels_), 3))
comp.to_csv(RES / "step11_em_vs_gmm_kmeans.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(fit["trace"]); ax[0].set_xlabel("EM iteration"); ax[0].set_ylabel("log-likelihood"); ax[0].set_title(f"EM, K = {K_best}: monotone")
ax[1].plot(bic.index, bic["BIC"], "o-"); ax[1].set_xlabel("K"); ax[1].set_title("BIC")
grid = np.linspace(np.log(rest).min(), np.log(rest).max(), 400)
ax[2].hist(np.log(rest), bins=120, density=True, alpha=0.5)
dens = np.exp(mix.mixture_logpdf(np.exp(grid), fit) + grid)        # density of log X
ax[2].plot(grid, dens, "r", label="mixture")
for k in range(K_best):
    ax[2].plot(grid, fit["w"][k] * stats.norm.pdf(grid, fit["m"][k], fit["s"][k]), "--", lw=1)
ax[2].set_xlabel("log amount (without atoms)"); ax[2].legend(); ax[2].set_title("Fitted mixture")
plt.tight_layout(); plt.savefig(FIG / "fig11_em.png"); plt.show()

# %% [markdown]
# **(Bonus) Generalised Pareto tail** above the 95% quantile.

# %%
u95 = np.quantile(x, 0.95)
exc = x[x > u95] - u95
xi, _, beta_gpd = stats.genpareto.fit(exc, floc=0)
sev_model = {"atom_values": atoms.index.to_numpy(float), "atom_probs": (atoms / len(x)).to_numpy(),
             "mixture": fit}
sim_x = mix.sample_severity(sev_model, 2_000_000, np.random.default_rng(SEED + 110))
for t in [5_000, 10_000, 20_000]:
    print(f"P(X > {t}): empirical {np.mean(x > t):.5f} | GPD {0.05 * stats.genpareto.sf(t - u95, xi, scale=beta_gpd):.5f} "
          f"| atoms + mixture {np.mean(sim_x > t):.5f}")
print(f"GPD threshold {u95:.0f}, shape xi = {xi:.3f} (xi > 0: heavy tail), scale {beta_gpd:.1f}")
print(f"severity model mean {sim_x.mean():.1f} vs empirical mean {x.mean():.1f}")

# %% [markdown]
# ### Main Monte Carlo #7: total amount S of the next year
# **Reference world.** Portfolio = 1,000 policies drawn from the 2018 rows (latest covariates),
# exposure 1 year each, covariates kept (Year = 2018). Frequency: three models fitted on all the
# data: Poisson GLM, negative binomial GLM (same covariates, dispersion α), gradient boosting
# (Poisson loss). Severity: atoms + K log-normals (EM). S = sum of the amounts of all simulated
# claims; 100,000 periods per model.

# %%
t0 = time.time()
glm_full = smf.glm(D.GLM_FORMULA, data=data, family=sm.families.Poisson(), offset=np.log(data["e"])).fit()
nb_full = smf.negativebinomial(D.GLM_FORMULA, data=data, offset=np.log(data["e"])).fit(
    start_params=np.r_[glm_full.params.to_numpy(), 1.0], method="newton", maxiter=100, disp=0)
gbm_full = HistGradientBoostingRegressor(**gb_params).fit(X_all, y / e, sample_weight=e)
alpha_nb = nb_full.params["alpha"]
print("fit time:", round(time.time() - t0, 1), "s | NB alpha =", round(alpha_nb, 4))

rng11 = np.random.default_rng(SEED + 11)                         # seed 2037
port = rng11.choice(np.where(data["Year"] == "2018")[0], 1000, replace=False)
X_nb = np.asarray(nb_full.model.exog)[port]                      # design rows of the portfolio
beta_nb = nb_full.params.drop("alpha").to_numpy()
mu_pois = np.exp(np.asarray(glm_full.model.exog)[port] @ glm_full.params.to_numpy())   # e = 1 year
mu_nb = np.exp(X_nb @ beta_nb)
mu_gbm = gbm_full.predict(X_all.iloc[port])
print("expected claims next year: Poisson GLM %.1f | NB GLM %.1f | boosting %.1f" % (mu_pois.sum(), mu_nb.sum(), mu_gbm.sum()))

M = 100_000
results, sims = {}, {}
t0 = time.time()
for name, mu, a in [("Poisson GLM", mu_pois, None), ("NB GLM", mu_nb, alpha_nb), ("Gradient boosting (Poisson)", mu_gbm, None)]:
    S, N = mix.aggregate_sim(mu, M, sev_model, rng11, alpha=a)
    results[name] = mix.risk_measures(S); sims[name] = S
# parameter uncertainty: beta ~ N(beta_hat, Cov) drawn once per period (NB GLM)
V_nb = nb_full.cov_params().drop(index="alpha", columns="alpha").to_numpy()
L_nb = np.linalg.cholesky(V_nb)
def mu_with_param_uncertainty(rng, m):
    betas = beta_nb + rng.standard_normal((m, len(beta_nb))) @ L_nb.T
    return np.exp(betas @ X_nb.T)
S, N = mix.aggregate_sim(mu_with_param_uncertainty, M, sev_model, rng11, alpha=alpha_nb)
results["NB GLM + parameter uncertainty"] = mix.risk_measures(S); sims["NB GLM + parameter uncertainty"] = S
print("seed 2037, 100,000 periods per model, run time:", round(time.time() - t0, 1), "s")
tab11 = pd.DataFrame(results).T
tab11["VaR / mean"] = tab11["VaR"] / tab11["mean"]
print(tab11.round(1).to_string())
tab11.to_csv(RES / "step11_aggregate.csv")

plt.figure(figsize=(9, 4))
for i, (name, S) in enumerate(sims.items()):
    plt.hist(S / 1000, bins=200, histtype="step", density=True, color=f"C{i}", label=name)
    plt.axvline(results[name]["VaR"] / 1000, color=f"C{i}", ls="--")
plt.xlabel("total amount S next year (thousand €), dashed = 99.5% quantile"); plt.ylabel("density")
plt.title("Aggregate amount of a 1,000-policy portfolio"); plt.legend(fontsize=8)
plt.savefig(FIG / "fig11_aggregate.png"); plt.show()

var_proc = sims["NB GLM"].var(); var_tot = sims["NB GLM + parameter uncertainty"].var()
print(f"Var(S): plug-in NB {var_proc:.4g} | with parameter uncertainty {var_tot:.4g} | epistemic share ≈ {max(var_tot - var_proc, 0) / var_tot:.1%}")

# %% [markdown]
# ## Step 12: Synthesis
# The synthesis and the recommendation are written in the report (section "Synthesis"), using the
# tables saved in `results/`. Key numbers are collected below.

# %%
summary = {
    "rows / customers": f"{len(data)} / {data['ID'].nunique()}",
    "overall claim rate (per policy-year)": round(y.sum() / e.sum(), 4),
    "variance / mean of Y": round(y.var(ddof=1) / y.mean(), 3),
    "best model (test deviance)": best,
    "Gini of best model": round(tab10.loc[best, "Gini"], 3),
    "GLM - boosting deviance (repeated splits)": f"{mdiff:.5f} ± {nb_half:.5f} (Nadeau-Bengio 95%)",
    "severity: atoms share / mixture K": f"{atoms.sum() / len(x):.1%} / {K_best}",
    "S mean, Poisson vs NB": f"{results['Poisson GLM']['mean']:.0f} vs {results['NB GLM']['mean']:.0f}",
    "S 99.5% quantile, Poisson vs NB": f"{results['Poisson GLM']['VaR']:.0f} vs {results['NB GLM']['VaR']:.0f}",
}
print(pd.Series(summary).to_string())
pd.Series(summary).to_csv(RES / "step12_key_numbers.csv")
