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
# # Part I: Statistical inference (steps 1 to 5)
# **Project: Inference and Monte Carlo on real data.** Data: a real Spanish motor-insurance
# portfolio (Lledó & Pavía 2024, Mendeley Data, doi:10.17632/5cxyb5fp4f.2, CC BY 4.0).
#
# **Guiding question.** Given past observations, how many claims should the insurer expect next
# year, what total cost do they represent, and how uncertain is that forecast? Which model,
# classical statistics or regularised machine learning, answers best?
#
# Notation: policy-year $i$, claim count $Y_i$, exposure $e_i$ (years at risk), covariates $x_i$,
# group $g(i)$ = driver age band (12 levels), claim amounts $X_{ij}$.
#
# Monte Carlo protocol (every experiment): explicit reference world, one
# `np.random.default_rng(seed)` per experiment (seed printed), R ≥ 1,000 unless the brief says
# otherwise, Monte Carlo standard errors, vectorised code, run time printed.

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
from statsmodels.stats.multitest import multipletests
from mcproject import data as D, simulation as sim

SEED = 2026
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.width", 160)

# %% [markdown]
# ## Step 1: Getting started and the statistical model
# ### 1.1 Load by script and check types, missing values, duplicates, exposure units

# %%
raw = D.load_raw()                       # downloads data/motor.csv the first time
print("shape:", raw.shape)
print("\ncolumn types:\n", raw.dtypes.value_counts().to_string())
miss = raw.isna().sum()
print("\nmissing values:\n", miss[miss > 0].to_string())
print("\nduplicated rows:", raw.duplicated().sum())
print("customers (ID):", raw["ID"].nunique())
print("rows per customer:", raw.groupby("ID").size().value_counts().sort_index().to_dict())
print("Power = 0 rows:", (raw["Power"] == 0).sum(), "| same rows as missing fuel:",
      ((raw["Power"] == 0) == raw["Type_fuel"].isna()).all())
print("dates are text dd/mm/yyyy, e.g.", raw["Date_last_renewal"].iloc[0])

# %% [markdown]
# **Exposure.** The raw file has no exposure column. One row = one policy and one insurance
# year, so we build $e_i$ (in years) from the dates:
# $e_i = [\min(\text{next renewal}, \text{lapse}, 31/12/2018) - \text{last renewal}] / 365.25$.
# Every cleaning step is logged below (this table goes in the data sheet).

# %%
data, clean_log = D.clean(raw)
print(clean_log.to_string(index=False))
clean_log.to_csv(RES / "step1_cleaning_log.csv", index=False)

# quarterly claim rate by renewal date (why renewals from July 2018 are removed)
tmp = raw.copy()
for c in ["Date_last_renewal", "Date_next_renewal", "Date_lapse"]:
    tmp[c] = pd.to_datetime(tmp[c], format="%d/%m/%Y")
stop = tmp[["Date_next_renewal", "Date_lapse"]].min(axis=1).clip(upper=pd.Timestamp("2018-12-31"))
tmp["e"] = (stop - tmp["Date_last_renewal"]).dt.days / 365.25
tmp = tmp[tmp["e"] > 0]
q = tmp.groupby(tmp["Date_last_renewal"].dt.to_period("Q")).apply(
    lambda d: pd.Series({"rows": len(d), "rate": d["N_claims_year"].sum() / d["e"].sum()}))
print(q.round(3).to_string())
del tmp

# %%
y = data["Y"].to_numpy()
e = data["e"].to_numpy()
CONT, CAT = D.CONT, D.CAT
print("final table:", data.shape, "| customers:", data["ID"].nunique())
print(f"mean Y = {y.mean():.4f}, var Y = {y.var(ddof=1):.4f}, total claims = {y.sum()}, "
      f"total exposure = {e.sum():.1f} years, mean e = {e.mean():.3f}")
print("AgeBand sizes:", data["AgeBand"].value_counts(sort=False).to_dict())
amounts = D.claim_amounts(data)
print("claim amounts (rows with exactly one claim):", len(amounts))

# %% [markdown]
# ### 1.2 Descriptive statistics

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
vc = data["Y"].value_counts().sort_index()
ax[0].bar(vc.index, vc.values); ax[0].set_yscale("log")
ax[0].set_xlabel("claims in the year (Y)"); ax[0].set_ylabel("policies (log scale)")
ax[0].set_title("Distribution of Y")
ax[1].hist(e, bins=50); ax[1].set_xlabel("exposure e (years)"); ax[1].set_title("Distribution of e")
plt.savefig(FIG / "fig1_Y_e.png"); plt.show()


def raw_rate(df, col, q=None):
    key = pd.qcut(df[col], q, duplicates="drop") if q else df[col]
    g = df.groupby(key, observed=True).agg(n=("Y", "size"), claims=("Y", "sum"), expo=("e", "sum"))
    g["rate"] = g["claims"] / g["expo"]
    return g


tables = []
for col in CAT + ["AgeBand"]:
    t = raw_rate(data, col); t.index = [f"{col} = {v}" for v in t.index]; tables.append(t)
for col in CONT:
    t = raw_rate(data, col, q=5); t.index = [f"{col} in {v}" for v in t.index]; tables.append(t)
rates1 = pd.concat(tables)
rates1.to_csv(RES / "step1_raw_rates.csv")
print(f"overall raw rate = {y.sum() / e.sum():.4f}")
print(rates1.round(3).to_string())

# %%
# dependence: the same customer appears in several years
d2 = data.sort_values(["ID", "Year"]).copy()
d2["pos"] = d2.groupby("ID").cumcount() + 1
d2["n_rows"] = d2.groupby("ID")["Y"].transform("size")
d2["Y_prev"] = d2.groupby("ID")["Y"].shift(1)
pairs = d2.dropna(subset=["Y_prev"])
print("rows with a previous year:", len(pairs),
      "| corr(Y, previous Y) =", round(pairs["Y"].corr(pairs["Y_prev"]), 3),
      "| share Y <= previous Y:", round((pairs["Y"] <= pairs["Y_prev"]).mean(), 3))
print(pd.crosstab(np.minimum(pairs["Y_prev"], 3), np.minimum(pairs["Y"], 3),
                  rownames=["previous Y (3 = 3+)"], colnames=["Y (3 = 3+)"]))
pos = d2.groupby(["n_rows", "pos"]).apply(lambda d: pd.Series({"rows": len(d), "rate": d["Y"].sum() / d["e"].sum()}))
print(pos.round(3).to_string())
pos.to_csv(RES / "step1_rate_by_position.csv")

# %% [markdown]
# **Known data-quality issue.** The documentation defines `N_claims_year` as the claims of the
# current year, but within a customer the count almost never increases from one row to the next
# (about 99% of consecutive pairs), and the claim rate falls with the position of the row in the
# customer's history (and with the calendar year). The yearly counts of one customer are therefore
# strongly dependent and the series is not stationary. We keep all rows (as documented) but:
# (i) `Year` is a covariate in every model, (ii) train/test splits and CV folds are made by
# customer, (iii) step 9 reports cluster-robust standard errors by customer and a robustness fit on
# one row per customer (the last one). This limit is discussed in step 12.

# %% [markdown]
# ### 1.3 Base model and assumptions
# $Y_i \sim \text{Poisson}(\lambda e_i)$, independent.
#
# | Assumption | Meaning | Doubtful here? | How it is tested |
# |---|---|---|---|
# | Independence | claims of different rows are independent | **yes**: one customer has up to 4 rows (correlation of Y with the previous year above) | lag correlation; split by customer (step 6); robust SE (step 9) |
# | Homogeneity | same rate λ for everyone | **yes**: raw rates vary strongly by age band, year, vehicle type | group tests (step 4), GLM (step 9) |
# | Proportional to exposure | E[Y] = λ e | doubtful for very short exposures (lapse) | rate by exposure class, offset log(e) checked in step 9 |
# | Poisson variance | Var = mean | **no**: variance ≈ 3 × mean | NB model (step 2), LR test (step 4) |
#
# ### 1.4 Sufficiency of $T = \sum Y_i$
# $L(\lambda) = \prod_i e^{-\lambda e_i}(\lambda e_i)^{y_i}/y_i! = \underbrace{e^{-\lambda \sum e_i}\lambda^{T}}_{g(T;\lambda)}\;\underbrace{\prod_i e_i^{y_i}/y_i!}_{h(y)}$.
# By the Fisher-Neyman factorisation, $T=\sum_i Y_i$ is sufficient for λ (exposures known).

# %% [markdown]
# ## Step 2: Point estimation
# MLE: $\ell(\lambda) = T\log\lambda - \lambda\sum e_i + c$, $\ell'(\lambda) = T/\lambda - \sum e_i = 0
# \Rightarrow \hat\lambda = \sum Y_i / \sum e_i$; $\ell''<0$ so it is a maximum.

# %%
lam_mle = y.sum() / e.sum()
res = optimize.minimize_scalar(lambda lam: -np.sum(stats.poisson.logpmf(y, lam * e)),
                               bounds=(1e-6, 5), method="bounded")
print(f"closed form MLE = {lam_mle:.6f} | numerical (scipy) = {res.x:.6f}")
lam_mm1 = y.sum() / e.sum()          # moments: E[sum Y] = lam * sum e  -> same as MLE
lam_mm2 = np.mean(y / e)             # moments on the rates Y/e (unstable for tiny e)
print(f"MoM (total) = {lam_mm1:.4f} | MoM (mean of Y/e) = {lam_mm2:.4f}")

alpha_mm = sim.alpha_moments(y, e)
lam_nb, k_nb, negll_nb = sim.fit_nb(y, e)
ll_pois = stats.poisson.logpmf(y, lam_mle * e).sum()
tab2 = pd.DataFrame({
    "lambda": [lam_mle, lam_mm2, lam_mle, lam_nb],
    "alpha (=1/k)": [0, 0, alpha_mm, 1 / k_nb],
    "log-lik": [ll_pois, np.nan, np.nan, -negll_nb]},
    index=["Poisson MLE", "Poisson MoM (mean of Y/e)", "NB moments", "NB MLE"])
print(tab2.round(4).to_string())
pearson = np.sum((y - lam_mle * e) ** 2 / (lam_mle * e)) / (len(y) - 1)
print(f"\nmean Y = {y.mean():.4f}, var Y = {y.var(ddof=1):.4f}, Pearson dispersion = {pearson:.3f}")
tab2.to_csv(RES / "step2_estimates.csv")

# %% [markdown]
# ## Step 3: Properties of estimators, Monte Carlo #1
# **Reference world.** λ = Poisson MLE of step 2 (and λ, α = NB MLE for 3.4); exposures drawn
# with replacement from the real ones; $Y_i \sim \text{Poisson}(\lambda e_i)$.

# %%
R3 = 5000
sizes3 = [200, 1_000, 5_000, len(data)]
rng3 = np.random.default_rng(SEED + 3)                       # seed 2029
res3, draws3 = {}, {}
t0 = time.time()
for n in sizes3:
    lh, crb = sim.mc_mle_poisson(lam_mle, e, n, R3, rng3)
    s = sim.summarize_mc(lh, lam_mle); s["cramer_rao"] = crb.mean()
    res3[n] = s; draws3[n] = (lh, crb)
print("seed 2029, R = 5000, run time:", round(time.time() - t0, 1), "s")
tab3 = pd.DataFrame(res3).T
tab3["var/CRB"] = tab3["variance"] / tab3["cramer_rao"]
print(tab3.to_string(float_format=lambda v: f"{v:.3g}"))
tab3.to_csv(RES / "step3_mc1_lambda.csv")

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
ns = tab3.index.to_numpy()
for a, (m, s) in zip(ax, [("bias", "se_bias"), ("variance", "se_var"), ("MSE", "se_MSE")]):
    a.errorbar(ns, tab3[m], yerr=1.96 * tab3[s], fmt="o-", capsize=3)
    a.set_xscale("log"); a.set_xlabel("n"); a.set_title(f"{m} of λ̂ (95% MC interval)")
ax[0].axhline(0, color="grey", ls="--")
ax[1].plot(ns, tab3["cramer_rao"], "r--", label="Cramér-Rao bound"); ax[1].legend()
ax[1].set_yscale("log"); ax[2].set_yscale("log")
plt.tight_layout(); plt.savefig(FIG / "fig3_bias_var_mse.png"); plt.show()

fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for a, n in zip(ax, sizes3):
    lh, crb = draws3[n]
    stats.probplot((lh - lam_mle) / np.sqrt(crb), dist="norm", plot=a); a.set_title(f"n = {n}")
plt.tight_layout(); plt.savefig(FIG / "fig3_qq.png"); plt.show()

# %% [markdown]
# **Why the variance equals the Cramér-Rao bound at every n.** Given the exposures,
# $\sum Y_i \sim \text{Poisson}(\lambda\sum e_i)$, so $\text{Var}(\hat\lambda) = \lambda/\sum e_i$.
# Fisher information $I(\lambda) = -E[\ell''] = \sum e_i/\lambda$, hence CRB $= \lambda/\sum e_i$:
# $\hat\lambda$ is unbiased and efficient for every n (it is a function of the sufficient statistic).
#
# ### 3.4 NB dispersion: moments vs MLE (R = 1,000: one optimisation per dataset)

# %%
R_nb = 1000
alpha_true = 1 / k_nb
rng3b = np.random.default_rng(SEED + 31)                     # seed 2057
rows = []; t0 = time.time()
for n in [200, 1_000, 5_000]:
    Y, E = sim.sim_nb(lam_nb, alpha_true, e, n, R_nb, rng3b)
    a_mm = sim.alpha_moments_rows(Y, E)
    a_ml = np.array([1 / sim.fit_nb(Y[r], E[r])[1] for r in range(R_nb)])
    for name, est in [("moments", a_mm), ("MLE", a_ml)]:
        s = sim.summarize_mc(est, alpha_true); s["n"] = n; s["method"] = name; rows.append(s)
print("seed 2057, R = 1000, run time:", round(time.time() - t0, 1), "s")
tab3nb = pd.DataFrame(rows).set_index(["n", "method"])
print(f"true alpha = {alpha_true:.4f}")
print(tab3nb.to_string(float_format=lambda v: f"{v:.3g}"))
tab3nb.to_csv(RES / "step3_mc1_alpha.csv")

# %% [markdown]
# ### 3.5 Risk under squared loss: $\hat\lambda$ vs the shrunk estimator $c\hat\lambda$
# $R(\lambda, c\hat\lambda) = c^2\lambda/\sum e + (c-1)^2\lambda^2$ (variance + bias²).

# %%
Se = 200 * e.mean()
lam_grid = np.linspace(0.02, 1.5, 200)
plt.figure(figsize=(6, 4))
for c in [1.0, 0.95, 0.9]:
    plt.plot(lam_grid, c ** 2 * lam_grid / Se + (c - 1) ** 2 * lam_grid ** 2, label=f"c = {c}")
plt.axvline(lam_mle, color="grey", ls="--", label="our λ̂")
plt.xlabel("true λ"); plt.ylabel("risk (MSE)"); plt.title("Squared-error risk, n = 200"); plt.legend()
plt.savefig(FIG / "fig3_risk.png"); plt.show()
print("c = 0.9 beats c = 1 only when lambda <", round((1 + 0.9) / ((1 - 0.9) * Se), 3))

# %% [markdown]
# ## Step 4: Hypothesis tests and confidence intervals, Monte Carlo #2
# ### 4.1 LR test of equidispersion (H0: α = 0, on the boundary)

# %%
LR_obs = 2 * (-negll_nb - ll_pois)
print(f"LR = {LR_obs:.1f}; p (½δ0 + ½χ²1) = {0.5 * stats.chi2.sf(LR_obs, 1):.3g}; "
      f"p (naive χ²1) = {stats.chi2.sf(LR_obs, 1):.3g}")
print("5% critical values: mixture", round(stats.chi2.ppf(0.90, 1), 3), "| naive", round(stats.chi2.ppf(0.95, 1), 3))

# parametric bootstrap under H0 (Poisson world), n = 1000
R_lr, n_lr = 2000, 1000
rng4a = np.random.default_rng(SEED + 41)                     # seed 2067
t0 = time.time()
E = rng4a.choice(e, size=(R_lr, n_lr), replace=True)
Y = rng4a.poisson(lam_mle * E)
LR_boot = np.array([sim.lr_stat(Y[r], E[r]) for r in range(R_lr)])
print("seed 2067, R = 2000, run time:", round(time.time() - t0, 1), "s")
p0 = np.mean(LR_boot < 1e-3)
rows = [{"critical value": "share LR = 0", "crit": 0, "value": p0, "se_MC": np.sqrt(p0 * (1 - p0) / R_lr), "theory": 0.5}]
for name, crit, th in [("mixture", stats.chi2.ppf(0.90, 1), 0.05), ("naive chi2", stats.chi2.ppf(0.95, 1), 0.025)]:
    s = np.mean(LR_boot > crit)
    rows.append({"critical value": f"size with {name}", "crit": crit, "value": s,
                 "se_MC": np.sqrt(s * (1 - s) / R_lr), "theory": th})
tab4a = pd.DataFrame(rows); print(tab4a.round(4).to_string(index=False))
tab4a.to_csv(RES / "step4_lr_bootstrap.csv", index=False)
print("bootstrap p-value on the real data <", round(1 / (R_lr + 1), 5))

xs = np.linspace(0, 8, 400)
plt.figure(figsize=(6, 4))
plt.step(np.sort(LR_boot), np.arange(1, R_lr + 1) / R_lr, where="post", label="parametric bootstrap")
plt.plot(xs, 0.5 + 0.5 * stats.chi2.cdf(xs, 1), label="½·δ0 + ½·χ²1 (theory)")
plt.plot(xs, stats.chi2.cdf(xs, 1), "--", label="naive χ²1")
plt.xlim(0, 8); plt.xlabel("LR statistic"); plt.ylabel("CDF"); plt.legend()
plt.title("LR test of equidispersion under H0 (n = 1000)")
plt.savefig(FIG / "fig4_lr_boot.png"); plt.show()

# %% [markdown]
# ### 4.2 Three 95% intervals for λ, and their coverage (MC)

# %%
for name, (lo, hi) in sim.all_cis(np.array([y.sum()]), np.array([e.sum()])).items():
    print(f"{name:8s} [{lo[0]:.5f}, {hi[0]:.5f}]  width {hi[0] - lo[0]:.5f}")

R4 = 5000
rng4 = np.random.default_rng(SEED + 4)                       # seed 2030
rows = []; t0 = time.time()
for world in ["Poisson", "NB"]:
    for n in [50, 200, 1000]:
        if world == "Poisson":
            E = rng4.choice(e, size=(R4, n), replace=True)
            Y = rng4.poisson(lam_mle * E); lam_true = lam_mle
        else:
            Y, E = sim.sim_nb(lam_nb, 1 / k_nb, e, n, R4, rng4); lam_true = lam_nb
        T, S = Y.sum(axis=1), E.sum(axis=1)
        for name, (lo, hi) in sim.all_cis(T, S).items():
            cov = np.mean((lo <= lam_true) & (lam_true <= hi))
            rows.append({"world": world, "n": n, "interval": name, "coverage": cov,
                         "se_MC": np.sqrt(cov * (1 - cov) / R4), "mean_width": np.mean(hi - lo)})
print("seed 2030, R = 5000, run time:", round(time.time() - t0, 1), "s")
cov4 = pd.DataFrame(rows)
print(cov4.pivot_table(index=["world", "n"], columns="interval", values="coverage").round(3))
cov4.to_csv(RES / "step4_coverage.csv", index=False)

# %% [markdown]
# ### 4.3 Each age band against the overall rate: Bonferroni and Benjamini-Hochberg

# %%
g = data.groupby("AgeBand", observed=True).agg(n=("Y", "size"), T=("Y", "sum"), S=("e", "sum"))
g["rate"] = g["T"] / g["S"]
g["ratio_to_all"] = g["rate"] / lam_mle
g["p_raw"] = sim.poisson_p(g["T"].to_numpy(), lam_mle * g["S"].to_numpy())
g["p_bonf"] = multipletests(g["p_raw"], method="bonferroni")[1]
g["p_BH"] = multipletests(g["p_raw"], method="fdr_bh")[1]
for c in ["raw", "bonf", "BH"]:
    g["rej_" + c] = g["p_" + c] < 0.05
print(g.round(4).to_string())
print("rejected:", g[["rej_raw", "rej_bonf", "rej_BH"]].sum().to_dict())
g.to_csv(RES / "step4_group_tests.csv")

lo, hi = sim.garwood_ci(g["T"].to_numpy(), g["S"].to_numpy())
r = g["rate"].to_numpy(); xg = np.arange(len(g))
plt.figure(figsize=(8, 4))
plt.errorbar(xg, r, yerr=[r - lo, hi - r], fmt="o", capsize=3)
plt.axhline(lam_mle, color="grey", ls="--", label="overall rate")
plt.xticks(xg, g.index.astype(str), rotation=45); plt.ylabel("claims per policy-year")
plt.title("Claim rate by driver age band (95% exact CI)"); plt.legend()
plt.savefig(FIG / "fig4_group_rates.png"); plt.show()

# %%
# multiplicity MC: by sufficiency, simulate the 12 group totals only
S_g = g["S"].to_numpy(); G = len(S_g)
R_mt = 10_000
rng4c = np.random.default_rng(SEED + 43)                     # seed 2069
alt0 = np.zeros(G, bool)
alt1 = np.zeros(G, bool); alt1[[0, 5, 11]] = True            # 18-24, 45-49, 75+ differ
effect = 1.10
t0 = time.time()
tab_null = sim.multiplicity_mc(S_g, lam_mle, alt0, effect, R_mt, rng4c)
tab_alt = sim.multiplicity_mc(S_g, lam_mle, alt1, effect, R_mt, rng4c)
print("seed 2069, R = 10000, run time:", round(time.time() - t0, 2), "s")
print("GLOBAL NULL\n", tab_null.round(4), "\n\n3 BANDS +10%\n", tab_alt.round(4))
pd.concat({"global null": tab_null, "3 bands +10%": tab_alt}).to_csv(RES / "step4_multiplicity.csv")

# %% [markdown]
# ## Step 5: Bayesian inference
# $T_g\mid\lambda_g \sim \text{Poisson}(\lambda_g S_g)$, prior $\lambda_g \sim \text{Gamma}(a,b)$ ⇒
# posterior $\text{Gamma}(a+T_g,\, b+S_g)$; posterior mean $= Z_g\hat\lambda_g + (1-Z_g)\,a/b$ with
# $Z_g = S_g/(S_g+b)$ (credibility factor); MAP $= (a+T_g-1)/(b+S_g)$.
#
# **Expert prior.** Spanish market data (ICEA 2019, via Statista): own-damage claim frequency
# ≈ 29% (cars 28.6%, vans 31.1%), third-party material damage ≈ 7.4%. Our Y counts all claim
# types (glass, assistance, ...), and not every policy has own-damage cover: an expert expects
# about 0.5 claims per policy-year, plausibly 0.2 to 1.0 ⇒ mean 0.5, sd 0.2 ⇒ Gamma(6.25, 12.5).
# **Empirical Bayes prior:** moments of the 12 band rates (Bühlmann-Straub).

# %%
T_g = g["T"].to_numpy(); bands = g.index.astype(str)
m0, s0 = 0.5, 0.2
a_ex, b_ex = m0 ** 2 / s0 ** 2, m0 / s0 ** 2
a_eb, b_eb = (x.item() for x in sim.eb_moments(T_g, S_g))
for name, a, b in [("expert", a_ex, b_ex), ("EB", a_eb, b_eb)]:
    print(f"{name:6s} Gamma({a:.2f}, {b:.2f})  mean {a / b:.3f}  sd {np.sqrt(a) / b:.3f}  "
          f"95% [{stats.gamma.ppf(.025, a, scale=1 / b):.3f}, {stats.gamma.ppf(.975, a, scale=1 / b):.3f}]")


def bayes_table(T, S, priors, index):
    tab = pd.DataFrame({"T": T, "S": S, "MLE": T / S}, index=index)
    for name, (a, b) in priors.items():
        p = sim.gamma_post(T, S, a, b)
        for k in ["post_mean", "MAP", "lo", "hi", "Z"]:
            tab[f"{name}_{k}"] = p[k]
    return tab


tab5 = bayes_table(T_g, S_g, {"EB": (a_eb, b_eb), "expert": (a_ex, b_ex)}, bands)
print(tab5[["T", "S", "MLE", "EB_post_mean", "EB_MAP", "EB_lo", "EB_hi", "EB_Z", "expert_post_mean"]].round(4).to_string())
tab5.to_csv(RES / "step5_posterior_full.csv")

# small portfolio (3,000 policy-years): shrinkage becomes visible
small = data.sample(n=3000, random_state=SEED + 5)
gs = small.groupby("AgeBand", observed=False).agg(T=("Y", "sum"), S=("e", "sum"))
gs = gs[gs["S"] > 0]
Ts, Ss = gs["T"].to_numpy(), gs["S"].to_numpy()
a_s, b_s = (x.item() for x in sim.eb_moments(Ts, Ss))
tab_s = bayes_table(Ts, Ss, {"EB": (a_s, b_s), "expert": (a_ex, b_ex)}, gs.index.astype(str))
print(f"\nEB prior (small portfolio): Gamma({a_s:.2f}, {b_s:.2f})")
print(tab_s[["T", "S", "MLE", "EB_post_mean", "EB_Z", "expert_post_mean"]].round(3).to_string())
tab_s.to_csv(RES / "step5_posterior_small.csv")

fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, (tab, title) in zip(ax, [(tab5, "full data"), (tab_s, "small portfolio (3,000 rows)")]):
    xx = np.arange(len(tab))
    a_.vlines(xx, tab["MLE"], tab["EB_post_mean"], color="grey")
    a_.scatter(xx, tab["MLE"], s=20 + 200 * tab["S"] / tab["S"].max(), label="MLE (size = exposure)")
    a_.scatter(xx, tab["EB_post_mean"], marker="x", color="red", label="EB posterior mean")
    a_.axhline(tab["T"].sum() / tab["S"].sum(), ls="--", color="grey", label="overall rate")
    a_.set_xticks(xx); a_.set_xticklabels(tab.index, rotation=45); a_.set_title(title)
ax[0].set_ylabel("claims per policy-year"); ax[0].legend()
plt.tight_layout(); plt.savefig(FIG / "fig5_shrinkage.png"); plt.show()

# %% [markdown]
# ### Monte Carlo: two reference worlds
# * **Real world (fixed rates):** true λ_g = the 12 full-data band rates, kept fixed; band
#   exposures scaled to a portfolio of n policies; T_g ~ Poisson(λ_g S_g) (sufficiency).
# * **Exchangeable world:** each replicate draws new λ_g ~ Gamma(a_EB, b_EB) (the EB prior is true).
#
# In both worlds the EB prior is re-estimated in every replicate. The comparison shows when
# Bayesian intervals are calibrated and when shrinkage helps.

# %%
lam_true_g = tab5["MLE"].to_numpy()


def bayes_mc(n_small, R, rng, world="real"):
    S = S_g * n_small / len(data)
    if world == "real":
        lam = np.broadcast_to(lam_true_g, (R, len(S)))
    else:
        lam = rng.gamma(a_eb, 1 / b_eb, size=(R, len(S)))
    T = rng.poisson(lam * S)
    a, b = sim.eb_moments(T, S)
    return {"lam": lam, "T": T, "S": S, "MLE": T / S,
            "EB": sim.gamma_post(T, S, a[:, None], b[:, None]), "expert": sim.gamma_post(T, S, a_ex, b_ex)}


R5, n_small = 10_000, 3000
rng5b = np.random.default_rng(SEED + 51)                     # seed 2077
t0 = time.time()
mc_real = bayes_mc(n_small, R5, rng5b, "real")
mc_exch = bayes_mc(n_small, R5, rng5b, "exchangeable")
print("seed 2077, R = 10000 per world, run time:", round(time.time() - t0, 2), "s")

cov5 = pd.DataFrame({"true_rate": lam_true_g, "exposure": mc_real["S"]}, index=bands)
for wname, mc in [("real", mc_real), ("exch", mc_exch)]:
    for prior in ["EB", "expert"]:
        p = mc[prior]
        c = ((p["lo"] <= mc["lam"]) & (mc["lam"] <= p["hi"])).mean(axis=0)
        cov5[f"{wname}_{prior}"] = c
print("coverage of 95% credible intervals (MC se <= 0.005)")
print(cov5.round(3).to_string())
print("average coverage:", cov5.iloc[:, 2:].mean().round(3).to_dict())
cov5.to_csv(RES / "step5_credible_coverage.csv")

# %%
rows = []
for wname, mc in [("real", mc_real), ("exchangeable", mc_exch)]:
    tot = {k: ((v - mc["lam"]) ** 2).sum(1) for k, v in
           [("MLE", mc["MLE"]), ("EB", mc["EB"]["post_mean"]), ("expert", mc["expert"]["post_mean"])]}
    for k, v in tot.items():
        rows.append({"world": wname, "estimator": k, "total risk": v.mean(), "se": v.std(ddof=1) / np.sqrt(R5)})
    dd = tot["EB"] - tot["MLE"]
    rows.append({"world": wname, "estimator": "EB - MLE (paired)", "total risk": dd.mean(), "se": dd.std(ddof=1) / np.sqrt(R5)})
tab5r = pd.DataFrame(rows); print(tab5r.round(6).to_string(index=False))
tab5r.to_csv(RES / "step5_total_risk.csv", index=False)
risk_real = pd.DataFrame({k: ((v - mc_real["lam"]) ** 2).mean(0) for k, v in
                          [("MLE", mc_real["MLE"]), ("EB", mc_real["EB"]["post_mean"]), ("expert", mc_real["expert"]["post_mean"])]},
                         index=bands)
print(risk_real.round(6).to_string())

sizes5 = [500, 1_000, 3_000, 10_000, 30_000, len(data)]
rng5c = np.random.default_rng(SEED + 52)                     # seed 2078
rows = []
for wname in ["real", "exchangeable"]:
    for n_s in sizes5:
        mc = bayes_mc(n_s, 5000, rng5c, wname)
        lm = ((mc["MLE"] - mc["lam"]) ** 2).sum(1); le = ((mc["EB"]["post_mean"] - mc["lam"]) ** 2).sum(1)
        r_ = le.mean() / lm.mean()
        rows.append({"world": wname, "n": n_s, "risk EB / MLE": r_,
                     "se": np.std(le - r_ * lm, ddof=1) / (lm.mean() * np.sqrt(len(lm)))})
stein = pd.DataFrame(rows); print(stein.round(4).to_string(index=False))
stein.to_csv(RES / "step5_stein.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
xb = np.arange(len(bands))
ax[0].bar(xb, risk_real["EB"] / risk_real["MLE"]); ax[0].axhline(1, color="grey", ls="--")
ax[0].set_xticks(xb); ax[0].set_xticklabels(bands, rotation=45)
ax[0].set_title(f"real world: risk EB / risk MLE per band (n = {n_small})")
for wname, col in [("real", "C0"), ("exchangeable", "C1")]:
    t = stein[stein.world == wname]
    ax[1].errorbar(t["n"], t["risk EB / MLE"], yerr=1.96 * t["se"], fmt="o-", capsize=3, color=col, label=f"{wname} world")
ax[1].axhline(1, color="grey", ls="--"); ax[1].set_xscale("log"); ax[1].legend()
ax[1].set_xlabel("portfolio size n"); ax[1].set_title("total risk EB / MLE (95% MC interval)")
plt.tight_layout(); plt.savefig(FIG / "fig5_stein.png"); plt.show()

# %% [markdown]
# ### Posterior predictive of a band's count next period (same exposure), vs the plug-in Poisson

# %%
band = tab_s["S"].idxmin()
T0, S0 = tab_s.loc[band, "T"], tab_s.loc[band, "S"]
preds = {"plug-in Poisson": stats.poisson(max(T0, 1e-9))}
for prior, (a, b) in [("predictive, EB prior", (a_s, b_s)), ("predictive, expert prior", (a_ex, b_ex))]:
    A, B = a + T0, b + S0
    preds[prior] = stats.nbinom(A, B / (B + S0))             # Gamma-Poisson = negative binomial
kk = np.arange(0, int(preds["predictive, expert prior"].ppf(0.999)) + 1)
plt.figure(figsize=(8, 4))
for i, (name, d) in enumerate(preds.items()):
    plt.bar(kk + (i - 1) * 0.28, d.pmf(kk), width=0.28, label=name)
plt.xlabel(f"claims next period, band {band} (small portfolio)"); plt.ylabel("probability"); plt.legend()
plt.savefig(FIG / "fig5_predictive.png"); plt.show()
for name, d in preds.items():
    print(f"{name:26s} mean {d.mean():.2f}  sd {d.std():.2f}  95% PI [{d.ppf(0.025):.0f}, {d.ppf(0.975):.0f}]")

# MC check: coverage of 95% prediction intervals for this band (real world, n = 3000)
j = list(bands).index(band)
Sj = mc_real["S"][j]; Tj = mc_real["T"][:, j]
a_r, b_r = sim.eb_moments(mc_real["T"], mc_real["S"])
T_next = rng5b.poisson(lam_true_g[j] * Sj, size=R5)
dists = {"plug-in Poisson": stats.poisson(np.maximum(Tj, 1e-9)),
         "predictive, EB prior": stats.nbinom(a_r + Tj, (b_r + Sj) / (b_r + 2 * Sj)),
         "predictive, expert prior": stats.nbinom(a_ex + Tj, (b_ex + Sj) / (b_ex + 2 * Sj))}
rows = []
for name, d in dists.items():
    lo_, hi_ = d.ppf(0.025), d.ppf(0.975)
    c = np.mean((lo_ <= T_next) & (T_next <= hi_))
    rows.append({"interval": name, "coverage": c, "se_MC": np.sqrt(c * (1 - c) / R5), "mean_width": np.mean(hi_ - lo_)})
tab5p = pd.DataFrame(rows); print(f"band {band}, true rate {lam_true_g[j]:.3f}, exposure {Sj:.1f}")
print(tab5p.round(4).to_string(index=False))
tab5p.to_csv(RES / "step5_predictive_coverage.csv", index=False)
