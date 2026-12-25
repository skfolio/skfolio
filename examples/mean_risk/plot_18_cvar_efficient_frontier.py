"""
=======================
CVaR Efficient Frontier
=======================

This tutorial uses the :class:`~skfolio.optimization.MeanRisk` optimization to find an
ensemble of portfolios belonging to the Mean-CVaR efficient frontier (Pareto front) and
compares it with the Mean-Variance efficient frontier.

Conditional Value at Risk (CVaR), also known as Expected Shortfall, measures the average
loss in the worst ``alpha`` fraction of outcomes. Unlike variance, it focuses on the tail
of the return distribution, which makes it a popular choice for downside risk control.
"""

# %%
# Data
# ====
# We load the S&P 500 :ref:`dataset <datasets>` composed of the daily prices of 20
# assets from the S&P 500 Index composition starting from 1990-01-02 up to 2022-12-28.
# Prices are transformed into linear returns (see :ref:`data preparation
# <data_preparation>`) and split into a training set and a test set without shuffling to
# avoid :ref:`data leakage <data_leakage>`.

from plotly.io import show
from sklearn.model_selection import train_test_split

from skfolio import PerfMeasure, RatioMeasure, RiskMeasure
from skfolio.datasets import load_sp500_dataset
from skfolio.optimization import MeanRisk
from skfolio.preprocessing import prices_to_returns

prices = load_sp500_dataset()

X = prices_to_returns(prices)
X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

# %%
# Mean-CVaR Model
# ===============
# We create a Mean-CVaR model with ``efficient_frontier_size=30`` to find 30 portfolios
# spread across the entire efficient frontier. The ``risk_measure`` is set to
# :attr:`~skfolio.measures.RiskMeasure.CVAR`, and ``alpha=0.95`` (the default) targets
# the average loss in the worst 5% of days:
model_cvar = MeanRisk(
    risk_measure=RiskMeasure.CVAR,
    efficient_frontier_size=30,
    portfolio_params=dict(name="CVaR"),
)
model_cvar.fit(X_train)
print(model_cvar.weights_.shape)

# %%
# We do the same with the variance risk measure so that we can compare both frontiers on
# the same axes:
model_variance = MeanRisk(
    risk_measure=RiskMeasure.VARIANCE,
    efficient_frontier_size=30,
    portfolio_params=dict(name="Variance"),
)
model_variance.fit(X_train)

# %%
# Prediction
# ==========
# We predict both models on the test set. Each ``predict`` call returns a
# :class:`~skfolio.population.Population` of 30 :class:`~skfolio.portfolio.Portfolio`:
population_cvar = model_cvar.predict(X_test)
population_variance = model_variance.predict(X_test)

# %%
# Analysis
# ========
# We plot the two frontiers using CVaR on the x-axis and annualized mean return on the
# y-axis, colored by the annualized CVaR ratio. This makes it easy to see how the
# Mean-CVaR frontier dominates the Mean-Variance frontier in terms of tail risk:
population_cvar.set_portfolio_params(tag="CVaR")
population_variance.set_portfolio_params(tag="Variance")
population = population_cvar + population_variance

fig = population.plot_measures(
    x=RiskMeasure.CVAR,
    y=PerfMeasure.ANNUALIZED_MEAN,
    color_scale=RatioMeasure.CVAR_RATIO,
    hover_measures=[
        RiskMeasure.MAX_DRAWDOWN,
        RiskMeasure.ANNUALIZED_STANDARD_DEVIATION,
    ],
)
show(fig)

# %%
# Let's print the CVaR ratio of the 30 portfolios of the Mean-CVaR frontier on the test
# set:
population_cvar.measures(measure=RatioMeasure.CVAR_RATIO)

# %%
# Finally, we display a full summary of the CVaR frontier evaluated on the test set:
population_cvar.summary()

# %%
# Instead of ``efficient_frontier_size=30``, you can also supply an array of lower bounds
# for the expected return with ``min_return``. Below we find the 5 portfolios that
# minimize CVaR under a minimum annualized return constraint of 15%, 20%, 25%, 30%, and
# 35%:
import numpy as np

model = MeanRisk(
    risk_measure=RiskMeasure.CVAR,
    min_return=np.array([0.15, 0.20, 0.25, 0.30, 0.35]) / 252,
    portfolio_params=dict(name="CVaR"),
)

population = model.fit_predict(X_train)

population.plot_measures(
    x=RiskMeasure.CVAR,
    y=PerfMeasure.ANNUALIZED_MEAN,
    color_scale=RatioMeasure.CVAR_RATIO,
    hover_measures=[
        RiskMeasure.MAX_DRAWDOWN,
        RiskMeasure.ANNUALIZED_STANDARD_DEVIATION,
    ],
)
