# Model note (one page)

## Notation
- Unit i = one policy-year, i = 1..n (n = 74,688 after cleaning).
- Y_i = number of claims in the year (count), e_i = exposure in years (0 < e_i ≤ 1).
- x_i = covariates (driver age, licence years, vehicle age, power, value, weight, vehicle type,
  area, channel, payment, second driver, fuel, year of renewal).
- g(i) = driver age band, 12 groups of unequal size.
- Z_ij = cost of claim j of unit i; S = Σ_i Σ_{j ≤ N_i} Z_ij = aggregate amount of a portfolio.
- μ_i = E[Y_i | x_i, e_i] = e_i λ(x_i): the expected count is proportional to exposure.

## Models and their assumptions

| Model | Assumption | How it is checked |
|---|---|---|
| M0: Y_i ~ Poisson(λ e_i), one common rate | equidispersion Var = mean; independence; homogeneity | dispersion index, LR test M0 vs NB (bootstrap null), group rates (step 2, 4) |
| M1: Y_i ~ NB(mean λ e_i, shape k), Gamma frailty | extra variation from unobserved risk | MLE vs moments, MC of the dispersion estimators (step 3) |
| M2: Y_i ~ Poisson(λ_g e_i), group rates | groups differ, Poisson inside a group | 12 tests with Bonferroni/BH (step 4) |
| M3: λ_g ~ Gamma(a, b) a priori | groups exchangeable, conjugate prior | coverage of credible intervals in a real world and an exchangeable world (step 5) |
| M4: log μ_i = log e_i + x_iᵀβ (Poisson GLM with offset) | log-linear effects, offset coefficient = 1, Poisson variance | Wald/LR tests, residuals, calibration, exposure check, dispersion φ̂ (step 9) |
| M5: same with Lasso / Ridge penalty (MAP Laplace / Gaussian) | sparse or small coefficients | CV / AIC / BIC, support recovery by MC (step 8) |
| M6: Poisson tree, gradient boosting, kNN | flexible λ(x) | test deviance, Gini, calibration, repeated splits (step 10) |
| Severity: log Z ~ mixture of K normals + atoms at repeated amounts | i.i.d. amounts, independent of counts | EM + BIC, Q-Q plots, GPD tail (step 11) |
| Aggregate: N_i from M4 or NB, Z i.i.d. from the severity model | counts independent of amounts, policies independent | VaR / TVaR by simulation, parameter uncertainty (step 11) |

## Main estimators
- Poisson rate: λ̂ = ΣY_i / Σe_i (MLE, unbiased, sufficient statistic ΣY_i, reaches the
  Cramér-Rao bound λ / Σe_i).
- NB shape: method of moments and MLE (numerical, L-BFGS-B).
- Empirical Bayes: (a, b) from the between-group variance of the rates (Bühlmann-Straub
  moments); posterior Gamma(a + T_g, b + S_g); credibility factor Z_g = S_g / (S_g + b).
- GLM: IRLS; standard errors naive (Fisher), quasi-Poisson (× √φ̂), sandwich HC0, clustered by
  customer, and NB GLM; parametric bootstrap.
- Learning: empirical risk minimisation with the Poisson deviance
  D(y, μ) = 2 Σ [y log(y/μ) − (y − μ)], equal to −2 log-likelihood up to a constant, so
  ERM = MLE.

## Known violations and what is done about them
1. **Overdispersion** (variance ≈ 3 × mean): NB models, quasi-Poisson and sandwich errors, NB
   world in the Monte Carlo studies.
2. **Dependence within a customer** (up to 4 rows per ID, counts almost never increase from one
   row to the next): split and cross-validate by customer, cluster-robust errors, fit on one row
   per customer as a check.
3. **Non-stationarity** (rate falls by calendar year): Year is a covariate; the forecast uses 2018
   rows.
4. **Heterogeneous groups** (age bands are not exchangeable: the rate falls with age): explains why
   empirical Bayes shrinkage loses in the real world and wins in an exchangeable world (step 5).
5. **Repeated amounts** (882 € and small fixed amounts): atoms in the severity model.
