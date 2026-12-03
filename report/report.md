<div class="title">
<h1>How many claims next year, what will they cost, and how sure are we?</h1>
<p class="sub">Inference and Monte Carlo on a real motor-insurance portfolio</p>
<p class="authors">Statistical Inference &amp; Machine Learning, EDC Paris Business School, MSc2 DSBA · Group: Sudheer Vaddhineni, Vishnu Teja Kalasikam · December 2026</p>
<p class="authors">Code, notebooks and results: <code>github.com/vaddhinenisudheer04-ui/Stat_Inference_ML_Project</code></p>
</div>

<div class="abstract" markdown="1">

**Guiding question.** Given past observations, how many claims should an insurer expect next year for a portfolio
of motor policies, what total cost do they represent, and how uncertain is that forecast? Which model, classical
statistics or regularised machine learning, answers best?

**Answer in short.** For a portfolio of 1,000 policies renewed in 2018 we expect about **365 claims** and a total
cost of about **188,000 €** (Monte Carlo s.e. 80 €). The 99.5% quantile is **264,000 €** with a Poisson frequency
and **271,000 €** with a negative binomial frequency. Gradient boosting predicts claim counts slightly better than
the Poisson GLM (test deviance 1.573 vs 1.597, a gap that is significant over 50 splits), but the GLM is almost as
good, is well calibrated, and can be explained. The counts are strongly overdispersed (variance ≈ 3 × mean), so
naive Poisson intervals and tests are far too optimistic. We also found a serious problem in the data: the yearly
claim counts of one customer almost never increase from one year to the next. We treat it as dependence and
non-stationarity, and it limits every conclusion.

</div>

## 1. Data and statistical model (step 1)

**Source.** *Dataset of an actual motor vehicle insurance portfolio*, Lledó &amp; Pavía (2024), Mendeley Data V2,
DOI 10.17632/5cxyb5fp4f.2, licence CC BY 4.0, downloaded on 2 December 2026 by `scripts/download_data.py`
(the raw file is not in the repository). A Spanish insurer's motor portfolio, November 2015 to December 2018:
105,555 rows, 30 columns, 53,502 customers, one row per policy and insurance year. The full data sheet (dictionary,
column roles, quality issues) is in `docs/data_sheet.md`; the model note in `docs/model_note.md`.

**Roles.** Unit i = one policy-year. Y<sub>i</sub> = `N_claims_year` (0 to 25, mostly 0 and 1).
There is **no exposure column**: we build e<sub>i</sub> = [min(next renewal, lapse date, 31/12/2018) − last renewal] / 365.25
years (mean 0.92). Covariates: driver age, licence years, vehicle age, power, value, weight (continuous); vehicle
type, area, channel, payment, second driver, fuel, renewal year (categorical). Group g(i) = driver age band, 12
unequal levels (938 to 9,746 rows). Amount = cost of the claim when a policy-year has exactly one claim (8,943 amounts).
Three columns are excluded because they are built from claims (leakage): `Premium`, `N_claims_history`, `R_Claims_history`.

**Cleaning (quantified).** No duplicate rows; dates are text (dd/mm/yyyy); missing values: `Date_lapse` (70,408 =
not cancelled), `Type_fuel` (1,764), `Length` (10,329, column not used); `Power = 0` on exactly the 1,764 rows with
missing fuel (set to the median power of the vehicle type).

| Step | Rows before | Removed | Reason |
|---|---:|---:|---|
| exposure &gt; 0 | 105,555 | 14,836 | cancelled at the renewal date or renewal after the window: no time at risk |
| renewal before 1 July 2018 | 90,719 | 15,355 | reporting delay: the rate falls to 0.22 (2018 Q3) and 0.06 (2018 Q4) |
| licence date ≤ renewal date | 75,364 | 29 | impossible dates |
| drop agricultural vehicles | 75,335 | 647 | tiny class, almost no claims |
| **final table** | **74,688** | | 42,850 customers, 40,754 claims, 68,859 policy-years |

**Descriptives.** Mean of Y = 0.546, variance = 1.629. Raw rates ΣY/Σe vary strongly: van 0.82, car 0.59,
motorbike 0.22; half-yearly payment 0.87 vs annual 0.46; diesel 0.68 vs petrol 0.45; age 18-24 0.77 vs 75+ 0.31;
renewal year 2015 0.88, 2016 0.82, 2017 0.44, 2018 0.36 (figure 1 and `results/step1_raw_rates.csv`).

**A data-quality problem.** Among the 31,838 rows that have a previous year for the same customer, the
correlation between Y and the previous Y is 0.815 and **Y ≤ previous Y in 98.4% of the pairs**. For customers with
three rows, the rate is 0.75, 0.29 and 0.17 in their first, second and third years. Real yearly claim counts do not
behave like this; the column probably mixes claims of earlier years or follows a reporting rule that the
documentation does not state. We cannot fix it, so we (i) add the renewal year as a covariate, (ii) split and
cross-validate **by customer**, (iii) report cluster-robust standard errors, and (iv) refit on one row per customer
(step 9).

**Base model and assumptions.** Y<sub>i</sub> ~ Poisson(λ e<sub>i</sub>), independent. Doubtful here:
*independence* (up to 4 linked rows per customer, see above), *homogeneity* (rates range from 0.22 to 0.88 across
classes), *stationarity* (the rate halves between 2016 and 2018). *Proportionality to exposure* is checked in step 9.

**Sufficiency.** P(Y = y | λ) = ∏ (λe<sub>i</sub>)<sup>y<sub>i</sub></sup> e<sup>−λe<sub>i</sub></sup> / y<sub>i</sub>!
= λ<sup>Σy<sub>i</sub></sup> e<sup>−λΣe<sub>i</sub></sup> · ∏ e<sub>i</sub><sup>y<sub>i</sub></sup>/y<sub>i</sub>!.
By the factorisation theorem T = ΣY<sub>i</sub> is sufficient for λ (the second factor does not depend on λ).
Steps 4 and 5 use this: group totals (T<sub>g</sub>, S<sub>g</sub> = Σe) are simulated directly.

<figure><img src="../figures/fig1_Y_e.png" style="width:82%"><figcaption>Figure 1. Distribution of the claim count Y and of the exposure e (cleaned data).</figcaption></figure>

## 2. Point estimation (step 2)

ℓ(λ) = ΣY<sub>i</sub> log λ − λ Σe<sub>i</sub> + const, so ℓ'(λ) = ΣY/λ − Σe = 0 gives
**λ̂ = ΣY<sub>i</sub> / Σe<sub>i</sub> = 0.5918** claims per policy-year; `scipy.optimize` gives the same value.
The method of moments with the total also gives ΣY/Σe; the moment estimator "mean of Y<sub>i</sub>/e<sub>i</sub>"
gives 0.5991 (it over-weights short exposures). The negative binomial (Gamma-Poisson: Y | Θ ~ Poisson(λeΘ),
Θ ~ Gamma(k, k), Var Y = μ + μ²/k, α = 1/k) was fitted by moments and by MLE.

| Model | λ | α = 1/k | log-likelihood |
|---|---:|---:|---:|
| Poisson, MLE | 0.5918 | 0 | −88,581.8 |
| Poisson, moments (mean of Y/e) | 0.5991 | 0 | |
| NB, moments | 0.5918 | 3.50 | |
| NB, MLE | 0.5922 | 3.75 | −70,255.4 |

**First reading.** The variance exceeds the mean by far: the Pearson dispersion statistic is 3.02 and the NB
log-likelihood is 18,326 points higher. The rate is well estimated, but the Poisson model understates the spread.

## 3. Properties of the estimators, Monte Carlo #1 (step 3)

**Reference world.** λ = 0.5918 (Poisson) or (λ, α) = (0.5922, 3.75) (NB); exposures drawn with replacement from
the 74,688 real ones; R = 5,000 (Poisson, seed 2029) and R = 1,000 (NB, seed 2057; each replicate needs a numerical MLE).

| n | bias (s.e.) | variance | Cramér-Rao λ/Σe | variance / CRB |
|---:|---:|---:|---:|---:|
| 200 | 0.00001 (0.0008) | 0.003226 | 0.003211 | 1.004 |
| 1,000 | −0.0001 (0.0004) | 0.000631 | 0.000642 | 0.984 |
| 5,000 | 0.0001 (0.0002) | 0.000127 | 0.000128 | 0.986 |
| 74,688 | 0.00005 (0.00004) | 8.54e-6 | 8.60e-6 | 0.994 |

The bias is within its Monte Carlo error and the variance equals the Cramér-Rao bound at every n (ratio 0.98-1.00,
MC s.e. of the variance about 2%): λ̂ is unbiased and efficient, because E[λ̂ | e] = λ and
Var(λ̂ | e) = λ/Σe = 1/I(λ) exactly. QQ-plots of (λ̂ − λ)/√CRB are straight from n = 200 (`fig3_qq.png`).

**NB dispersion α = 3.75.** At n = 200, moments: bias −0.15 (s.e. 0.04), MSE 1.43; MLE: bias −0.003 (0.03),
MSE 0.93. At n = 1,000: MSE 0.29 vs 0.16; at n = 5,000: 0.061 vs 0.033. **The MLE has the smaller MSE at every n**,
and the moment estimator is biased downward at small n. Unlike λ̂, α̂ has no exact finite-sample theory: this is
where simulation is needed.

**Decision theory.** Under squared loss, R(λ, cλ̂) = c²λ/Σe + (c − 1)²λ². With n = 200, the shrunk estimator
0.9 λ̂ beats λ̂ only if λ &lt; 0.103 (`fig3_risk.png`); at our λ ≈ 0.59 the unbiased MLE is the better choice.

<figure><img src="../figures/fig3_bias_var_mse.png" style="width:92%"><figcaption>Figure 2. Monte Carlo #1: bias, variance and MSE of λ̂ against n with 95% Monte Carlo intervals; the dashed line is the Cramér-Rao bound.</figcaption></figure>

## 4. Tests and confidence intervals, Monte Carlo #2 (step 4)

**Equidispersion test.** H0: α = 0 (Poisson) vs H1: α &gt; 0 (NB). α = 0 lies on the boundary of the parameter space,
so the LR statistic tends to ½δ<sub>0</sub> + ½χ²<sub>1</sub> (5% critical value 2.706, not 3.841). On the data
**LR = 36,653**, p ≈ 0 under both laws: overdispersion is overwhelming.
*Parametric bootstrap under H0* (Poisson world, λ̂, real exposures, R = 2,000, seed 2067): LR = 0 in 53.7% of the
replicates (theory 50%, MC s.e. 1.1%); the size is 0.048 (s.e. 0.005) with the mixture critical value and 0.027 with
the naive χ²<sub>1</sub> value, which is conservative (figure 3).

**Intervals for λ** on the data: Wald [0.5861, 0.5976], LR [0.5861, 0.5976], Garwood [0.5861, 0.5976] (width 0.0115):
with 40,754 claims the three agree. Coverage (seed 2030, R = 5,000, MC s.e. ≤ 0.007):

| world | n | Wald | LR | Garwood |
|---|---:|---:|---:|---:|
| Poisson | 50 | 0.940 | 0.948 | 0.958 |
| Poisson | 200 | 0.945 | 0.946 | 0.952 |
| Poisson | 1,000 | 0.948 | 0.947 | 0.949 |
| NB (α = 3.75) | 50 | 0.724 | 0.740 | 0.767 |
| NB (α = 3.75) | 1,000 | 0.743 | 0.745 | 0.751 |

In a Poisson world, Wald under-covers at n = 50, LR is close to 95% and the exact Garwood interval is conservative,
as theory says. **Under the real overdispersion all three cover only about 74%, whatever n**: they assume
Var = mean, so they are about √3 too narrow. The interval is only as good as the model behind it.

**Comparing the 12 age bands with the overall rate** (exact Poisson test of T<sub>g</sub> given S<sub>g</sub>):
10 of 12 bands differ at 5% with no correction, Bonferroni and BH alike (only 35-39 and 40-44 do not): the effect
of age is huge compared with the noise (`results/step4_group_tests.csv`, figure in `fig4_group_rates.png`).
*Monte Carlo* (seed 2069, R = 10,000, simulation of the sufficient totals T<sub>g</sub>; MC s.e. ≤ 0.005):

| world | rule | FWER | FDR | power |
|---|---|---:|---:|---:|
| global null (all bands = λ̂) | none | 0.457 | 0.457 | |
| | Bonferroni | 0.046 | 0.046 | |
| | BH | 0.047 | 0.047 | |
| 3 bands +10% | none | 0.361 | 0.123 | 0.790 |
| | Bonferroni | 0.036 | 0.014 | 0.567 |
| | BH | 0.109 | 0.037 | 0.649 |

Without correction, 12 tests give a 46% chance of at least one false discovery (theory 1 − 0.95¹² = 0.46).
Bonferroni controls the FWER, BH controls the FDR (0.037 ≤ 0.05) and is more powerful (0.65 vs 0.57).

<div class="two">
<figure style="flex:1.38"><img src="../figures/fig4_lr_boot.png"><figcaption>Figure 3. Bootstrap law of the LR statistic under H0 vs the ½δ<sub>0</sub> + ½χ²<sub>1</sub> mixture and the naive χ²<sub>1</sub>.</figcaption></figure>
<figure style="flex:1.74"><img src="../figures/fig4_group_rates.png"><figcaption>Figure 4. Claim rate by age band with 95% Garwood intervals; dashed: overall rate.</figcaption></figure>
</div>

<figure><img src="../figures/fig5_stein.png" style="width:88%"><figcaption>Figure 5. Monte Carlo of step 5: risk per band (left) and total risk of empirical Bayes / MLE against portfolio size, real and exchangeable worlds (right).</figcaption></figure>

## 5. Bayesian inference (step 5)

**Model.** T<sub>g</sub> | λ<sub>g</sub> ~ Poisson(λ<sub>g</sub>S<sub>g</sub>), λ<sub>g</sub> ~ Gamma(a, b) ⇒
λ<sub>g</sub> | data ~ Gamma(a + T<sub>g</sub>, b + S<sub>g</sub>); posterior mean = Z<sub>g</sub>λ̂<sub>g</sub> + (1 − Z<sub>g</sub>) a/b
with credibility factor Z<sub>g</sub> = S<sub>g</sub>/(S<sub>g</sub> + b); MAP = (a + T<sub>g</sub> − 1)/(b + S<sub>g</sub>).
**Expert prior:** Spanish market statistics (ICEA 2019) give own-damage claim frequencies near 29% and third-party
material damage near 7.4%; our Y counts all claim types (glass, assistance, …), so an expert expects about 0.5
claims per policy-year, plausibly 0.2 to 1.0 ⇒ mean 0.5, s.d. 0.2 ⇒ **Gamma(6.25, 12.5)**.
**Empirical Bayes:** Bühlmann-Straub moments of the 12 band rates ⇒ Gamma(41.1, 69.5) (mean 0.59, s.d. 0.09).

On the full data Z<sub>g</sub> ≥ 0.92: the bands are so large that the posterior is the MLE. In a *small portfolio*
of 3,000 rows, Z<sub>g</sub> falls to 0.44-0.89 and small bands are pulled toward the mean: 75+ moves from 0.41 to 0.51,
18-24 from 0.49 to 0.55 (`fig5_shrinkage.png`).

**Monte Carlo** (seed 2077, R = 10,000 per world; portfolio of 3,000 policies; EB prior re-estimated in every replicate).
*Real world:* the 12 band rates are fixed at their full-data values. *Exchangeable world:* new λ<sub>g</sub> are
drawn from the EB prior in each replicate, so the Bayesian model is true.

| | real world, EB | real world, expert | exchangeable, EB | exchangeable, expert |
|---|---:|---:|---:|---:|
| average coverage of 95% credible intervals | 0.808 | 0.952 | 0.909 | 0.953 |
| coverage, band 75+ | 0.086 | 0.957 | 0.888 | 0.962 |
| total squared-error risk ×10³ (MLE in brackets) | 79.1 (46.9) | 40.7 | 33.3 (54.5) | 42.1 |

**Stein effect, and when it fails.** In the exchangeable world EB beats the MLE everywhere (risk ratio 0.28 at
n = 500, 0.62 at 3,000, 0.98 on the full data). In the real world it wins only for very small portfolios (0.70 at
n = 500) and *loses* for 1,000 to 75,000 policies (ratio up to 1.81). The reason is that the age bands are not
exchangeable: the youngest and oldest bands are systematically far from the mean, and shrinking them toward the mean
creates a bias that does not go away (coverage of 75+ = 9%). The weak expert prior keeps 95% coverage in both worlds.
*Posterior predictive* for the claims of band 75+ next period (exposure 34.4, 10,000 replicates): plug-in Poisson
interval covers 86%, the EB predictive 76% (shrinkage bias), the expert-prior predictive 97% (it adds parameter
uncertainty and NB-like spread). Lesson: **the predictive distribution is right only if the prior is right**.

## 6. From statistical model to empirical risk (step 6)

**MLE = ERM.** For one unit, d(y, μ) = 2[y log(y/μ) − (y − μ)] = 2[ℓ(y; y) − ℓ(μ; y)], with
ℓ(μ; y) = y log μ − μ − log y!. The saturated term ℓ(y; y) does not depend on the model, so
argmin (1/n)Σ d(y<sub>i</sub>, μ<sub>i</sub>) = argmax Σ ℓ(μ<sub>i</sub>; y<sub>i</sub>): minimising the
mean deviance (empirical risk) **is** maximum likelihood. Numerically, the deviance-minimising constant rate equals
λ̂ = ΣY/Σe on the training set.

**Split and simple models.** 70% train / 30% test, **by customer** (52,375 / 22,313 rows), so the linked rows of a
customer never sit on both sides. Test deviance of the constant model: 1.7805. The best single covariate on the
training set is the **renewal year** (test gain 3.9%), then payment (3.0%) and vehicle type (2.2%); the 12 age bands
gain only 0.9%.

**Three losses** (one rate λ fitted by each loss on train, evaluated by each loss on test):

| fitted by | λ | test deviance | test squared error | test log-loss (Y ≥ 1) |
|---|---:|---:|---:|---:|
| Poisson deviance | 0.587 | **1.7805** | 1.7408 | 0.6224 |
| squared error | 0.589 | 1.7804 | **1.7407** | 0.6230 |
| log-loss on Y ≥ 1 | 0.318 | 1.9656 | 1.8121 | **0.5645** |

Deviance and squared error both target the mean and agree. The log-loss on "at least one claim" fits
P(Y ≥ 1) = 1 − e<sup>−λe</sup> and gives λ = 0.32, about half the mean rate: with overdispersion there are many more
zeros than a Poisson with the right mean predicts. **The loss defines what is estimated.**

**Monte Carlo: the oracle** (seed 2087, R = 1,000). *Reference world:* a gradient boosting model with Poisson loss
fitted on all the data is the true rate λ\*(x); real covariates and exposures; Y\* ~ Poisson(λ\*(x)e). With the
deviance, the excess risk of a prediction μ̂ equals mean d(μ\*, μ̂), computed on the whole population (no test noise).
Approximation error = fit of the class with Y replaced by μ\* (infinite data); estimation error = the rest.

| n | constant | class (year) | Poisson GLM (29 parameters) |
|---:|---|---|---|
| 1,000 | 0.2174 = 0.2161 + **0.0012** (p/n = 0.0010) | 0.1604 = 0.1557 + **0.0048** (0.004) | 0.0786 = 0.0444 + **0.0341** (0.029) |
| 5,000 | 0.2164 = 0.2161 + **0.0002** (0.0002) | 0.1566 = 0.1557 + **0.0009** (0.0008) | 0.0507 = 0.0444 + **0.0062** (0.0058) |
| 20,000 | 0.2162 = 0.2161 + **0.00006** (0.00005) | 0.1559 = 0.1557 + **0.0002** (0.0002) | 0.0460 = 0.0444 + **0.0015** (0.0015) |

(excess risk = approximation + **estimation**; theory for the estimation error in brackets; MC s.e. ≤ 0.0004.)
The estimation error follows the theory p/n (2 KL ≈ χ²<sub>p</sub>/n) and vanishes as n grows; the
approximation error does not move with n. The GLM has the smallest total from n = 1,000 because its
approximation error (0.044) is five times smaller than that of the constant; at n = 1,000 its estimation error is
still 43% of its excess risk.

<figure><img src="../figures/fig6_excess_risk.png" style="width:66%"><figcaption>Figure 6. Excess risk split into approximation and estimation error, three classes, three sample sizes, with 95% MC intervals.</figcaption></figure>

## 7. Bias-variance trade-off, Monte Carlo #3 (step 7)

**Reference world.** The true effect of age is the oracle's partial dependence on driver age (average λ\* when every
policy is given age a); ages and exposures are drawn from the data and Y ~ Poisson(λ\*(age)e). We fit Poisson GLMs
with a polynomial of degree 1 to 12 in age (Legendre basis), R = 500, n = 1,000 and 10,000 (seed 2033), and measure
on a grid of 50 ages the squared bias, the variance and the total error of log λ̂.

| degree | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| n = 1,000: bias² ×10³ | 4.5 | 1.6 | 1.2 | 0.7 | 0.3 | 0.3 | 0.5 |
| n = 1,000: variance ×10³ | 3.7 | 5.7 | 7.0 | 8.3 | 12.0 | 15.1 | 23.1 |
| n = 1,000: **total** ×10³ | 8.2 | **7.3** | 8.1 | 9.0 | 12.3 | 15.3 | 23.6 |
| n = 10,000: **total** ×10³ | 5.0 | 2.3 | 2.1 | 1.5 | **1.4** | 1.7 | 2.2 |

Bias² falls and variance rises with the degree; the variance is about 10 times smaller at n = 10,000. **The minimum
moves from degree 2 (n = 1,000) to degree 6 (n = 10,000; total 1.39 ×10⁻³ ± 0.04, degree 4: 1.50 ± 0.03)**: more data supports a
richer model. Capacity: a polynomial of degree d in one variable has d + 1 free parameters (VC dimension of the
corresponding classifier ≈ d + 1), and the estimation error grows roughly like (d + 1)/n, the same p/n law as in
step 6. At degree 12 with n = 1,000 the fits oscillate at the age extremes where data are scarce (`fig7_fits.png`).

<figure><img src="../figures/fig7_bias_variance.png" style="width:84%"><figcaption>Figure 7. Squared bias, variance and total error against the degree (log scale), n = 1,000 and 10,000; dashed: minimum.</figcaption></figure>

## 8. Regularisation as inference, Monte Carlo #4 (step 8)

**Design.** Cubic splines (5 knots) of driver age, licence years and vehicle age, log power, log value, weight and the
dummies of the 7 categorical covariates: 32 standardised columns (splines and scaling fitted on the training set).

**Ridge = MAP with a Gaussian prior, Lasso = MAP with a Laplace prior.** With β<sub>j</sub> ~ N(0, τ²) independent,
−log p(β | y) = −ℓ(β) + Σβ<sub>j</sub>²/(2τ²) + const, so the MAP minimises −(1/n)ℓ(β) + λ‖β‖²<sub>2</sub> with
λ = 1/(2nτ²). With β<sub>j</sub> ~ Laplace(0, b), p(β<sub>j</sub>) ∝ e<sup>−|β<sub>j</sub>|/b</sup>, so the MAP
minimises −(1/n)ℓ(β) + λ‖β‖<sub>1</sub> with λ = 1/(nb). The Laplace prior has a peak at 0, which is why the
Lasso sets coefficients exactly to zero; the Gaussian prior only shrinks. The intercept gets a flat prior.

**Fits.** Ridge: `PoissonRegressor` (penalty by 5-fold CV). Lasso: our IRLS + weighted coordinate descent solver
(glmnet idea), checked against `statsmodels fit_regularized` at the CV penalty (same objective): the main effects agree to
0.002 and all coefficients to 0.02; the two solvers disagree on zero / non-zero only for 4 small, correlated spline
and year coefficients (|β| &lt; 0.02), where the objective is flat (statsmodels stops after 50 coordinate sweeps by
default). Penalty chosen on a path of 15 values by
5-fold CV **grouped by customer**, AIC and BIC (df = non-zero coefficients + 1): CV keeps 26 of 32 coefficients,
AIC 27, BIC 26. Test deviance: GLM 1.5943, ridge 1.5946, Lasso 1.5941. With 52,000 rows and 32 columns the penalty
barely matters for prediction, but it matters for the coefficients: the unpenalised spline coefficients are
huge and unstable (up to 2.7, because the standardised B-spline columns are almost collinear), while ridge and
Lasso keep them below 0.1 (`results/step8_coefficients.csv`, `fig8_coefs.png`).

**Monte Carlo #4: support recovery** (seed 2034, R = 300, n = 10,000 rows drawn from the data). *Reference world:*
unpenalised Poisson GLM on all the data with the third of the coefficients with the smallest |β| set to 0
(22 non-zero, 10 zero); Y ~ Poisson(μ\*). Each replicate computes the whole Lasso path and picks λ by 5-fold CV,
AIC and BIC. Prediction error = excess deviance mean d(μ\*, μ̂) on the whole population.

| criterion | P(exact support) | false positive rate | true positive rate | model size (true: 22) | excess deviance ×10³ |
|---|---:|---:|---:|---:|---:|
| CV | 0.000 (s.e. 0) | 0.674 (0.010) | 0.710 (0.004) | 22.4 | **2.74** (0.04) |
| AIC | 0.000 | 0.668 (0.011) | 0.704 (0.004) | 22.2 | 2.77 (0.04) |
| BIC | 0.000 | **0.405** (0.009) | 0.618 (0.003) | 17.7 | 3.81 (0.09) |

No criterion ever finds the exact support: several true coefficients are tiny compared with the noise at
n = 10,000, and the spline columns are strongly correlated, so the Lasso exchanges one column for its neighbour (the
"irrepresentable" condition for consistent selection fails). BIC, with its log n penalty, keeps the fewest false
variables (FPR 0.41 vs 0.67) but predicts worst (excess deviance +39%). **Why the best selector is not the best
predictor:** one knob λ controls both selection and shrinkage. Removing noise variables needs a large λ, and a large
λ also shrinks the true, large coefficients toward 0, which costs bias. CV chooses λ for prediction: it keeps some
noise variables with very small coefficients, which cost almost nothing in deviance, and shrinks the important ones
less.

<figure><img src="../figures/fig8_mc_selection.png" style="width:92%"><figcaption>Figure 8. Monte Carlo #4: exact-support probability, false and true positive rates and excess deviance for CV, AIC and BIC (95% MC intervals).</figcaption></figure>

## 9. Full Poisson GLM, Monte Carlo #5 (step 9)

**Model.** log μ<sub>i</sub> = log e<sub>i</sub> + x<sub>i</sub><sup>T</sup>β (offset coefficient fixed at 1), age band,
vehicle type, area, channel, payment, second driver, fuel and year as factors, licence years, vehicle age, log power,
log value and weight as numbers: 28 parameters, fitted by IRLS on the training set (52,375 rows).
**Rate ratios** exp(β) (95% CI), other covariates fixed: half-yearly payment **1.64** (1.60-1.68), second driver
1.39 (1.34-1.44), van vs car 1.28, motorbike vs car 1.17, urban 1.16, broker 1.11, petrol vs diesel 0.86, +10 years of
licence 0.88, +10 years of vehicle age 1.20, log vehicle value 1.42; 2017 vs 2016 **0.54**, 2018 vs 2016 **0.44**;
age 18-24 vs 40-44 1.22 and 50-54 vs 40-44 1.26. Power is not significant once value and weight are in the model
(p = 0.63). Note that motorbikes have a *higher* adjusted rate than cars although their raw rate is lower (0.22):
they are light, cheap vehicles, and value and weight carry the raw difference.
(`results/step9_rate_ratios.csv`)

**Wald and LR tests on blocks.** Each block (e.g. the 11 age-band dummies) is tested by the LR statistic
2(ℓ<sub>full</sub> − ℓ<sub>reduced</sub>) ~ χ²<sub>df</sub> and by the Wald statistic; Wald and LR agree closely: renewal year LR = 3,335 vs Wald = 3,230 (3 df), payment 1,584 vs 1,609 (1 df),
second driver 355 vs 379, age bands 195 vs 197 (11 df), vehicle type 169 vs 174 (2 df). Every block is significant
except log power (LR = 0.23, p = 0.63). Dividing each statistic by φ̂ = 2.56 (quasi-likelihood correction) keeps
all the others significant; the weakest is weight (25.3 / 2.56 = 9.9, p = 0.002)
(`results/step9_block_tests.csv`). These tests assume the Poisson variance: with overdispersion every χ² is
inflated by about φ (see below).

**Diagnostics.** Pearson dispersion **φ̂ = 2.56**, deviance/df 1.55 (Poisson: 1). Binned Pearson residuals stay within ±0.07 of 0
along the fitted rate (no trend, so the log link and the covariate effects are adequate); deviance residuals have a
constant negative mean (about −0.35), normal for counts with many zeros. *Calibration by decile* on the test set is good (observed vs
predicted rate: 0.18 vs 0.17 in the lowest decile, 1.36 vs 1.38 in the highest; largest gap decile 9: 1.03 vs 0.93).
*Proportionality to exposure* fails at the short end: in the decile of smallest exposures (mean e = 0.52), observed claims
are **1.32 ×** the predicted ones (other deciles, mostly full years: 0.93-1.22). Policies that lapse early have more claims per year at risk,
probably because a claim triggers the cancellation: the offset log e is too simple for them.

<figure><img src="../figures/fig9_diagnostics.png" style="width:100%"><figcaption>Figure 9. GLM diagnostics: binned residuals (train), calibration by decile and observed/predicted claims by exposure decile (test).</figcaption></figure>

**Overdispersion three ways.** Median ratio of standard errors to the naive Poisson ones: quasi-Poisson (× √φ̂)
**1.60**, sandwich HC0 **1.66**, NB GLM (α̂ = 2.87) **1.67**, and **2.06** when clustering by customer (the linked
rows of a customer add dependence on top of overdispersion). The NB GLM has a much better AIC (94,960 vs 114,176) but
the same test deviance as the Poisson GLM (1.5994 vs 1.5966): it changes the uncertainty, not the mean.
*Robustness to the dependence* (seed 2121): keeping one random row per customer (29,994 rows) gives coefficients
that correlate at 0.985 with the full fit; 26 of 28 have the same sign and differ by less than 2 s.e.; the 5%
significance decisions agree for 27 of 28. The dependence mainly affects the standard errors, which the cluster
correction handles.

**Monte Carlo #5: coverage under overdispersion** (seed 2035, R = 1,000, run time 9 min). *Reference world:* NB GLM
with 12 coefficients (vehicle type, payment, year, area, second driver, channel, log power, licence years, vehicle
age) fitted on all the data, α = 2.98; n = 2,000 rows resampled from the data; Y ~ NB(μ, α). Each replicate fits the
**Poisson** GLM (its mean is right, so β̂ is consistent) and builds 95% intervals: naive Wald, sandwich (HC0), and
percentile bootstrap (B = 200) from a Poisson world and from an NB world with α estimated by moments.

| interval | naive Wald | sandwich HC0 | bootstrap, Poisson world | bootstrap, NB world |
|---|---:|---:|---:|---:|
| average coverage (12 coefficients) | **0.740** | **0.943** | 0.725 | 0.936 |
| range over the coefficients | 0.68-0.80 | 0.935-0.952 | 0.67-0.77 | 0.928-0.945 |
| width relative to naive Wald | 1 | 1.7 | 0.98 | 1.7 |

(MC s.e. ≤ 0.015 per coefficient.) The naive intervals assume Var Y = μ and cover only 74%. The sandwich estimator
(H<sup>−1</sup>[Σ(y − μ)²x x<sup>T</sup>]H<sup>−1</sup>) uses the observed residuals and recovers 94%, slightly
below 95% because HC0 is biased downward at n = 2,000. A parametric bootstrap is only as good as its world: from a
Poisson world it reproduces the wrong variance (72.5%); from an NB world it is close to nominal (93.6%).

<figure><img src="../figures/fig9_mc_coverage.png" style="width:64%"><figcaption>Figure 10. Monte Carlo #5: coverage of the four 95% intervals for each coefficient, with 95% MC intervals.</figcaption></figure>



## 10. Classical models vs machine learning, Monte Carlo #6 (step 10)

All models minimise the **Poisson deviance** (same loss) plus a model-specific regularisation: GLM = linear predictor,
no penalty; ridge GLM = ‖β‖²<sub>2</sub> penalty (α = 0.01 by 5-fold CV); Poisson tree = number of leaves (32 by CV);
gradient boosting (HGB, Poisson loss) = shrinkage 0.05, 7 leaves, 761 trees by early stopping; kNN = local Poisson MLE
ΣY/Σe over the k = 200 nearest neighbours (k by hold-out). Training 70% / test 30%, split by customer.

| model | test deviance | deviance explained | Gini | predicted / observed claims |
|---|---:|---:|---:|---:|
| constant | 1.7805 | 0% | 0.02 | 0.976 |
| Poisson GLM | 1.5966 | 10.3% | 0.324 | 0.980 |
| ridge GLM | 1.5949 | 10.4% | 0.324 | 0.980 |
| Poisson tree | 1.6277 | 8.6% | 0.298 | 0.983 |
| **gradient boosting** | **1.5732** | **11.6%** | **0.338** | 0.978 |
| kNN (k = 200) | 1.6086 | 9.7% | 0.318 | 0.878 |

Boosting ranks and predicts best; the GLMs are close; the tree is too coarse; kNN ranks reasonably (Gini 0.32) but
**under-predicts the total by 12%**: averaging neighbours in a standardised space with many dummies is badly
calibrated at the edges. All models predict about 2% fewer claims than observed in the test set (calibration-in-the-large error). **Learning curves** (seed 2036): on 2,600 rows the ridge GLM wins (1.646 vs 1.755, boosting
over-fits: train deviance 0.91); the curves cross near 20,000 rows; with 52,000 rows boosting is ahead and its
train-test gap (1.40 vs 1.57) shows it is still variance-limited, while the GLM (1.54 vs 1.59) is bias-limited.

**Monte Carlo #6: is the gap significant?** (i) 50 random 70/30 splits by customer (seed 2127): GLM − boosting
deviance = 0.0239 on average, s.d. 0.0057, positive in 50 of 50 splits. The naive 95% interval [0.0223, 0.0255]
ignores that the training sets overlap; the **Nadeau-Bengio corrected** interval [0.0162, 0.0316] is wider but
still excludes 0. (ii) Paired bootstrap of the test deviance difference, resampling **customers** (B = 2,000, seed
2128): mean 0.0234, 95% CI [0.0094, 0.0375], P(difference ≤ 0) = 0.0005. The gain is real but small (1.5% of the
deviance, +0.014 Gini).

<figure><img src="../figures/fig10_calibration_lorenz.png" style="width:96%"><figcaption>Figure 11. Calibration by decile and Lorenz curves of the models (test set).</figcaption></figure>

<figure><img src="../figures/fig10_learning_curves.png" style="width:52%"><figcaption>Figure 12. Learning curves: train and test deviance against training size.</figcaption></figure>

## 11. Mixtures, EM and the aggregate amount, Monte Carlo #7 (step 11)

**Amounts** (8,943 claims): mean 525 €, median 183 €, s.d. 1,291 €, skewness 13, excess kurtosis 257, max 37,469 €;
log X is almost symmetric (skewness 0.50). **Repeated values:** 882 € appears 1,185 times and five amounts near
50-67 € appear 93 to 393 times; these six fixed amounts (each ≥ 1% of claims) carry **24.7% of the claims**. They
look like flat-rate settlements (e.g. glass or assistance), not like draws from a continuous law, so we model them as
**atoms** and fit the mixture to the other 75.3%.

**EM by hand** for a mixture of K log-normals (= Gaussian mixture on log X): E-step responsibilities, M-step weighted
means/variances, 5 random starts per K, variance floor. The log-likelihood never decreases (checked at every iteration,
figure 13). BIC chooses **K = 6** (BIC 91,065; K = 5: 91,081; K = 7: 91,078); for K ≥ 5 EM stops at 1,500 iterations
with tiny remaining changes (flat likelihood: components trade mass slowly). Our EM reaches a higher log-likelihood
than `sklearn.GaussianMixture` (−45,457.5 vs −45,514.4). The two solutions differ (EM puts narrow components at
61 €, 84 € and 636 €, close to remaining repeated amounts); k-means on log X agrees only partly with the EM labels
(adjusted Rand index 0.43): k-means cuts by distance, EM models overlapping densities with different variances.
**Tail (bonus):** a generalised Pareto above 1,566 € has shape ξ = 0.54 (heavy tail, infinite third moment). The
atoms + mixture model matches P(X &gt; 5,000) (0.0094 vs 0.0085 empirical) but underestimates P(X &gt; 20,000)
(0.0003 vs 0.0008): the 99.5% results below are a lower bound for the severity tail.

**Main Monte Carlo** (seed 2037, 100,000 periods per model). Portfolio: 1,000 policies drawn from the 2018 renewals,
one year of exposure each. Frequency from three models fitted on all data: Poisson GLM, NB GLM (α = 2.90) and boosting;
plus the NB GLM with **parameter uncertainty** (β drawn from N(β̂, V̂) in each period). Severity: atoms + K = 6 mixture.
Amounts are independent of counts. S = Σ<sub>policies</sub> Σ<sub>j ≤ N<sub>i</sub></sub> X<sub>ij</sub>.

| frequency model | E[S] (s.e.) | VaR 99.5% [95% CI] | TVaR 99.5% (s.e.) |
|---|---:|---:|---:|
| Poisson GLM | 187,739 (75) | 264,085 [262,485; 266,017] | 281,993 (946) |
| NB GLM | 188,198 (83) | 270,557 [269,538; 272,038] | 287,160 (916) |
| gradient boosting | 189,369 (75) | 265,357 [264,126; 266,705] | 281,724 (875) |
| NB GLM + parameter uncertainty | 188,374 (84) | 270,296 [269,081; 271,469] | 286,499 (772) |

Expected claims: 364 (Poisson GLM), 365 (NB), 367 (boosting). **The three models agree on the mean (within 0.9%)
but not on the tail:** the NB quantile is 6,500 € (2.5%) higher than the Poisson one, and the gap is many times the
MC error. Boosting moves the mean, not the shape. **Aleatoric vs epistemic:** parameter uncertainty adds only 1.8% to
Var(S) and does not move the quantile beyond its MC error: with 74,688 rows the coefficients are precise, and almost
all the risk is the randomness of claims and amounts. The VaR/mean ratio is 1.4 for all models.

<figure><img src="../figures/fig11_em.png" style="width:100%"><figcaption>Figure 13. EM: log-likelihood by iteration (never decreases), BIC by K, fitted density of log X.</figcaption></figure>

<figure><img src="../figures/fig11_aggregate.png" style="width:72%"><figcaption>Figure 14. Simulated law of S for the four frequency models; dashed: 99.5% quantile.</figcaption></figure>

## 12. Synthesis

**1. Deviance, likelihood and cross-entropy.** D(y, μ) = 2[ℓ(y; y) − ℓ(μ; y)] and ℓ(y; y) does not depend on the
parameters, so minimising the mean deviance is maximising the likelihood: the Poisson MLE is an ERM (step 6). In
deep learning, the cross-entropy −Σ y log p is the negative log-likelihood of a categorical model, and the
"Poisson loss" of Keras/PyTorch is μ − y log μ, our deviance up to a constant. Training a neural network with these
losses is maximum likelihood with a very flexible mean function, so the overdispersion, calibration and dependence
problems of this report apply to it too.

**2. Aleatoric vs epistemic uncertainty.** For a 1,000-policy portfolio, the s.d. of S is about 26,000 €; parameter
uncertainty adds 1.8% to its variance. The model choice (Poisson vs NB frequency, severity tail) matters more than the
estimation error: model uncertainty is the main epistemic part here.

**3. Calibration ≠ ranking.** kNN has a Gini of 0.32, close to the GLM, but predicts 12% too few claims in total;
EB shrinkage in the real world gives smaller variance but 9% coverage for the oldest drivers. A good ranking is
enough to select risks; pricing and reserving need the level, which must be checked by calibration tables.

**4. Limits of the data.** (i) *Collection:* the count column behaves as if claims carried over between years
(Y ≤ previous Y in 98% of pairs), which the documentation does not explain; (ii) *selection:* 30% of rows are removed
(no exposure or reporting delay), and lapsed customers leave the portfolio, maybe because of claims; (iii)
*dependence:* up to 4 rows per customer: we split, cross-validate, cluster and resample by customer; (iv)
*non-stationarity:* the rate halves between 2016 and 2018, so any forecast for 2019 extrapolates a trend;
(v) one insurer in one country: results do not transfer to other portfolios without checks.

**5. Recommendation for the insurer.** Price with the **Poisson (or NB) GLM with offset**: it is nearly as accurate as
boosting (1.5% of deviance), well calibrated and explainable to a regulator; use boosting as a challenger to find
missing interactions. For capital, use an **overdispersed frequency (NB)** and a severity model with a **heavy tail**:
the Poisson frequency understates the 99.5% quantile by about 2.5%, and our severity mixture understates very large
claims. Never quote naive Poisson standard errors or intervals on these data: they cover about 74% instead of 95%.
Before production, **ask the data provider how `N_claims_year` is built**: if it carries claims across years, every
frequency estimate above is biased.

## Appendix: reproducibility and Monte Carlo protocol

`README.md` reruns everything (`pip install -r requirements.txt`, `python scripts/download_data.py`, `pytest`,
then the three notebooks; each also opens in Google Colab and clones the repository). Simulation and estimation
functions are in the tested module `src/mcproject` (16 unit tests). Every experiment states its reference world, uses
its own `numpy.random.default_rng(seed)` and reports run time and MC standard errors (√(p(1−p)/R) for proportions).
Run times on a laptop: Part I 41 s, Part II 20 min, Part III 10 min.

| step | experiment | seed | R |
|---|---|---:|---:|
| 3 | bias / variance / MSE of λ̂; NB dispersion | 2029, 2057 | 5,000; 1,000 |
| 4 | LR bootstrap; interval coverage; FWER/FDR/power | 2067, 2030, 2069 | 2,000; 5,000; 10,000 |
| 5 | credible coverage, Stein effect, predictive | 2077, 2078 | 10,000 / 5,000 |
| 6 | approximation vs estimation error | 2087 | 1,000 |
| 7 | bias-variance of polynomial fits | 2033 | 500 |
| 8 | Lasso support recovery | 2034 | 300 |
| 9 | Wald / sandwich / bootstrap coverage | 2035 | 1,000 (B = 200) |
| 10 | repeated splits; paired bootstrap | 2127, 2128 | 50; 2,000 |
| 11 | aggregate amount S | 2037 | 100,000 periods |

*Use of AI tools.* An AI assistant (Claude) helped to write and check code and text. The group ran, checked and
interpreted all analyses and can explain every step.
