"""Inference and Monte Carlo on a real motor-insurance portfolio (EDC Paris, MSc2 DSBA).

Modules
-------
data        download, load and clean the raw data
simulation  Part I: estimators, tests, intervals, Bayes (steps 2-5)
learning    Part II/III: deviance, Lasso, IRLS, model comparison (steps 6-10)
mixture     step 11: EM for log-normal mixtures and the aggregate quantity
"""
from . import data, learning, mixture, simulation  # noqa: F401
