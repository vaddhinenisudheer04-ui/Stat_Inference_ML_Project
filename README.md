# Inference and Monte Carlo on Real Data: claims of a motor-insurance portfolio

Course project, *Statistical Inference & Machine Learning*, EDC Paris Business School, MSc2 DSBA.

**Guiding question.** Given past observations, how many claims should an insurer expect next year
for a portfolio of policies, what total cost do they represent, and how uncertain is that forecast?
Which model, classical statistics or regularised machine learning, answers best?

## Data

| | |
|---|---|
| Source | Lledó, J. & Pavía, J. M. (2024). *Dataset of an actual motor vehicle insurance portfolio*. Mendeley Data, V2 |
| DOI | [10.17632/5cxyb5fp4f.2](https://doi.org/10.17632/5cxyb5fp4f.2) |
| Licence | CC BY 4.0 |
| Raw file | 105,555 rows × 30 columns, one row per policy and insurance year (Nov 2015 to Dec 2018) |
| After cleaning | 74,688 policy-years, 42,850 customers |
| Roles | Y = `N_claims_year`; e = exposure in years built from the renewal and lapse dates; 6 continuous and 7 categorical covariates; group = driver age band (12 unequal levels); amount = cost of the claim for policies with exactly one claim (8,943 amounts) |

The raw file is **not** committed. `scripts/download_data.py` (or the first notebook cell)
downloads it into `data/`. See [docs/data_sheet.md](docs/data_sheet.md) for the data
dictionary, the cleaning log and the known quality issues.

## Repository

```
README.md               this file: how to rerun everything
requirements.txt        Python packages
scripts/download_data.py  downloads the raw CSV into data/ (not committed)
src/mcproject/          tested module
    data.py             download, cleaning, train/test split by customer, design matrices
    simulation.py       Part I: estimators, intervals, tests, multiplicity, empirical Bayes (steps 2-5)
    learning.py         Part II/III: deviance, Poisson Lasso (IRLS), batched IRLS + sandwich, Gini, kNN (steps 6-10)
    mixture.py          step 11: EM for log-normal mixtures, severity sampler, aggregate loss, VaR/TVaR
tests/                  pytest unit tests of the module
notebooks/              01 Part I (steps 1-5), 02 Part II (steps 6-9), 03 Part III (steps 10-12)
                        each .ipynb has a paired .py (jupytext) for readable diffs
figures/                every figure of the report (created by the notebooks)
results/                every table of the report as CSV (created by the notebooks)
docs/                   data sheet and one-page model note
report/                 report.md (source), build_report.py, report.pdf (final report)
slides/                 Claims_Forecast_Defence.pptx (20-minute defence, speaker notes on every slide)
```

## How to rerun everything

**Locally** (Python 3.10+):

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_data.py   # raw data -> data/motor.csv
pytest                            # unit tests of src/mcproject
jupyter nbconvert --to notebook --execute --inplace notebooks/01_part1_inference.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_part2_learning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_part3_ml_bridge.ipynb
```

**In Google Colab:** open a notebook from GitHub (*File → Open notebook → GitHub*, paste this
repository's URL) or use the links below, then *Runtime → Run all*. The first cell clones the
repository and downloads the data automatically.

- [Part I: steps 1-5](https://colab.research.google.com/github/vaddhinenisudheer04-ui/Stat_Inference_ML_Project/blob/main/notebooks/01_part1_inference.ipynb)
- [Part II: steps 6-9](https://colab.research.google.com/github/vaddhinenisudheer04-ui/Stat_Inference_ML_Project/blob/main/notebooks/02_part2_learning.ipynb)
- [Part III: steps 10-12](https://colab.research.google.com/github/vaddhinenisudheer04-ui/Stat_Inference_ML_Project/blob/main/notebooks/03_part3_ml_bridge.ipynb)
- [All three parts in one notebook](https://colab.research.google.com/github/vaddhinenisudheer04-ui/Stat_Inference_ML_Project/blob/main/notebooks/00_run_all.ipynb)
  (`notebooks/00_run_all.ipynb`, generated from the three notebooks; about one hour in Colab)

Approximate run times on a laptop: Part I about 1 minute, Part II about 15 minutes,
Part III about 10 minutes (Colab is slower: allow about twice as long).

**Report:** `report/report.pdf`. To rebuild it from `report/report.md` (needs Chrome or Edge):

```bash
pip install markdown
python report/build_report.py
```

## Monte Carlo protocol

Every experiment writes its reference world before the code, uses its own
`np.random.default_rng(seed)` (seeds derived from 2026 and printed), uses R ≥ 1,000 replications
unless the brief fixes R (step 7: 500, step 8: 300, step 10: 50 splits), reports Monte Carlo
standard errors (`se_MC = sqrt(p(1-p)/R)` for proportions), simulates (R × n) arrays where
possible, and prints its run time.

| Step | Experiment | Seed | R |
|---|---|---|---|
| 3 | bias / variance / MSE of the MLE, Cramér-Rao | 2029 | 5,000 |
| 3 | NB dispersion, moments vs MLE | 2057 | 1,000 |
| 4 | LR test under H0 (parametric bootstrap) | 2067 | 2,000 |
| 4 | coverage of Wald / LR / Garwood intervals | 2030 | 5,000 |
| 4 | FWER / FDR / power (none, Bonferroni, BH) | 2069 | 10,000 |
| 5 | credible-interval coverage, Stein effect, predictive | 2077, 2078 | 10,000 / 5,000 |
| 6 | oracle: approximation vs estimation error | 2087 | 1,000 |
| 7 | bias-variance of polynomial fits | 2033 | 500 |
| 8 | Lasso support recovery (CV, AIC, BIC) | 2034 | 300 |
| 9 | coverage under overdispersion (naive, sandwich, bootstrap) | 2035 | 1,000 (B = 200) |
| 10 | GLM vs boosting: repeated splits, paired bootstrap | 2127, 2128 | 50 / 2,000 |
| 11 | aggregate amount S (3 frequency models + parameter uncertainty) | 2037 | 100,000 periods |

## Use of AI tools

An AI assistant (Claude) was used to help draft and check code and explanations. All analyses
were run, checked and interpreted by the group, who can explain every step.
