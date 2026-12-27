"""
============================
Distributionally Robust CVaR
============================

This tutorial introduces the :class:`~skfolio.optimization.DistributionallyRobustCVaR`
model.

The model maximizes the worst-case value of expected return minus `risk_aversion` times
CVaR over all distributions in a Wasserstein ball. In this example, the ball is centered
on the empirical distribution of daily asset returns, with equal probability assigned
to each day in the training set.

The radius of the Wasserstein ball is controlled by `wasserstein_ball_radius`.
Increasing the radius allows for more uncertainty about the distribution of returns.
In this example, the weights get closer to those of the equally weighted portfolio as
the radius increases.

Mohajerin Esfahani and Kuhn (2018) showed how to reformulate the worst-case optimization
over a Wasserstein ball as a finite convex program. With the piecewise linear
representation of CVaR by Rockafellar and Uryasev (2000), the problem is a linear
program.
"""

# %%
# Data
# ====
# We load the S&P 500 :ref:`dataset <datasets>` composed of the daily prices of 20
# assets from the S&P 500 Index composition starting from 2020-01-02 up to 2022-12-28:
from plotly.io import show
from sklearn.model_selection import train_test_split

from skfolio import Population
from skfolio.datasets import load_sp500_dataset
from skfolio.optimization import DistributionallyRobustCVaR, EqualWeighted
from skfolio.preprocessing import prices_to_returns

prices = load_sp500_dataset()
prices = prices["2020":]

X = prices_to_returns(prices)
X_train, X_test = train_test_split(X, test_size=0.5, shuffle=False)

# %%
# Model
# =====
# We fit four distributionally robust CVaR models on the same training set, varying
# only the radius of the Wasserstein ball:
model1 = DistributionallyRobustCVaR(
    wasserstein_ball_radius=0.1,
    portfolio_params=dict(name="Distributionally Robust CVaR - 0.1"),
)
model1.fit(X_train)

model2 = DistributionallyRobustCVaR(
    wasserstein_ball_radius=0.01,
    portfolio_params=dict(name="Distributionally Robust CVaR - 0.01"),
)
model2.fit(X_train)

model3 = DistributionallyRobustCVaR(
    wasserstein_ball_radius=0.001,
    portfolio_params=dict(name="Distributionally Robust CVaR - 0.001"),
)
model3.fit(X_train)

model4 = DistributionallyRobustCVaR(
    wasserstein_ball_radius=0.0001,
    portfolio_params=dict(name="Distributionally Robust CVaR - 0.0001"),
)
model4.fit(X_train)
model4.weights_

# %%
# We use :class:`~skfolio.optimization.EqualWeighted` as our benchmark.
bench = EqualWeighted()
bench.fit(X_train)
bench.weights_

# %%
# Prediction
# ==========
# We predict the models and the benchmark on the test set:
ptf_model1_test = model1.predict(X_test)
ptf_model2_test = model2.predict(X_test)
ptf_model3_test = model3.predict(X_test)
ptf_model4_test = model4.predict(X_test)
ptf_bench_test = bench.predict(X_test)

# %%
# Analysis
# ========
# We load all predicted portfolios into a :class:`~skfolio.population.Population` and
# plot their compositions:
population = Population(
    [ptf_model1_test, ptf_model2_test, ptf_model3_test, ptf_model4_test, ptf_bench_test]
)
population.plot_composition()

# %%
# At a radius of 0.0001, the largest weight is about 44%. As the radius increases,
# the weights get closer to those of the equally weighted portfolio. At a radius of
# 0.1, each of the 20 assets has a weight of 5%.
#
# We can now compare the cumulative returns of the five portfolios:
fig = population.plot_cumulative_returns()
show(fig)
