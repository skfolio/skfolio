r"""
=================================
Nonlinear Shrinkage of Covariance
=================================

This tutorial compares the
:class:`~skfolio.moments.NonlinearShrinkageCovariance` estimator with other
covariance estimators in a Minimum Variance optimization.

When the number of assets is large relative to the number of observations, the
eigenvalues of the sample covariance are too dispersed: the smallest ones are too
small and the largest ones too large. A Minimum Variance portfolio loads on the
directions with the smallest estimated variance, so it is the most exposed to this
error.

:class:`~skfolio.moments.LedoitWolf` corrects the eigenvalues by pulling all of them
towards their mean with a single coefficient.
:class:`~skfolio.moments.NonlinearShrinkageCovariance` keeps the sample eigenvectors
and shrinks each eigenvalue by its own amount, using the Quadratic-Inverse Shrinkage
(QIS) formula of Ledoit and Wolf (2022).

To measure the quality of each estimator, we simulate returns from a known
covariance matrix. This lets us compute the true out-of-sample variance of each
portfolio, instead of a noisy estimate from a finite test set.
"""

# %%
# Data
# ====
# We build a true covariance matrix for 100 assets with eigenvalues spread over
# more than two orders of magnitude, including one large market eigenvalue, and
# random eigenvectors:
import numpy as np
import pandas as pd
import plotly.express as px
from plotly.io import show

from skfolio.moments import (
    DenoiseCovariance,
    EmpiricalCovariance,
    LedoitWolf,
    NonlinearShrinkageCovariance,
)
from skfolio.optimization import MeanRisk
from skfolio.prior import EmpiricalPrior

rng = np.random.default_rng(42)
n_assets = 100
eigenvectors, _ = np.linalg.qr(rng.standard_normal((n_assets, n_assets)))
eigenvalues = np.geomspace(0.25, 4.0, n_assets) * 1e-4
eigenvalues[-1] *= 10
true_covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
cholesky = np.linalg.cholesky(true_covariance)


def true_variance(weights: np.ndarray) -> float:
    """Return the true variance of a portfolio."""
    return float(weights @ true_covariance @ weights)


# %%
# Models
# ======
# We create one unconstrained Minimum Variance model per covariance estimator. The
# oracle model is the Minimum Variance portfolio of the true covariance, which is the
# best any estimator can achieve:
covariance_estimators = {
    "Empirical": EmpiricalCovariance(),
    "Ledoit-Wolf": LedoitWolf(),
    "Denoise": DenoiseCovariance(),
    "Nonlinear Shrinkage": NonlinearShrinkageCovariance(),
}


def min_variance(covariance_estimator) -> MeanRisk:
    """Create an unconstrained Minimum Variance model."""
    return MeanRisk(
        min_weights=None,
        max_weights=None,
        prior_estimator=EmpiricalPrior(covariance_estimator=covariance_estimator),
    )


ones = np.ones(n_assets)
oracle_weights = np.linalg.solve(true_covariance, ones)
oracle_weights /= oracle_weights.sum()
oracle_variance = true_variance(oracle_weights)

# %%
# Simulation
# ==========
# For each number of observations, we simulate several samples of returns, fit every
# model and record the ratio between the true variance of its portfolio and the
# oracle variance. A ratio of one means the estimator is as good as knowing the true
# covariance:
n_trials = 10
rows = []
for n_observations in [60, 120, 250, 500]:
    for _ in range(n_trials):
        X = pd.DataFrame(rng.standard_normal((n_observations, n_assets)) @ cholesky.T)
        for name, covariance_estimator in covariance_estimators.items():
            model = min_variance(covariance_estimator).fit(X)
            rows.append(
                {
                    "Number of observations": n_observations,
                    "Estimator": name,
                    "Variance ratio": true_variance(model.weights_) / oracle_variance,
                }
            )

results = (
    pd.DataFrame(rows)
    .groupby(["Number of observations", "Estimator"], as_index=False)
    .mean()
)
results.pivot(
    index="Number of observations", columns="Estimator", values="Variance ratio"
)

# %%
# Results
# =======
# Nonlinear shrinkage gives the lowest out-of-sample variance for every sample
# size. The gain over Ledoit-Wolf is largest when there are few observations per
# asset and shrinks as the sample grows. The empirical estimator is worst when the
# number of observations is close to the number of assets. With 60 observations for
# 100 assets, the sample covariance is singular and the empirical estimator relies on
# the nearest positive definite repair, which raises the warnings above:
fig = px.line(
    results,
    x="Number of observations",
    y="Variance ratio",
    color="Estimator",
    markers=True,
    log_y=True,
    title="True variance of Minimum Variance portfolios relative to the oracle",
)
show(fig)

# %%
# Conclusion
# ==========
# With few assets and many observations, the sample eigenvalues are accurate and the
# choice of estimator matters little. As the number of assets grows relative to the
# number of observations, shrinking each eigenvalue by its own amount gives more
# accurate Minimum Variance portfolios than a single shrinkage coefficient.
