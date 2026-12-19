"""
=================
Custom Constraint
=================

This tutorial shows how to use the `add_constraints` parameter of
:class:`~skfolio.optimization.MeanRisk` to define a custom constraint in CVXPY.

In this example, we maximize the Sharpe ratio of a long-only portfolio of
20 stocks subject to the *UCITS 5/10/40 concentration rule*.

The rule imposes two limits on the portfolio's exposure to issuers:

* The maximum weight per issuer is 10%.
* The sum of all issuer weights strictly above 5% cannot exceed 40%.

The optimizer must determine both the asset weights and which issuers exceed
the 5% threshold, making this a mixed-integer program (MIP).

Skfolio provides built-in MIP constraints through `cardinality`,
`group_cardinalities`, `threshold_long` and `threshold_short`. For more
specific constraints such as the UCITS 5/10/40 rule, we use `add_constraints`.
"""

# %%
# Data
# ====
# We load the S&P 500 :ref:`dataset <datasets>` composed of the daily prices of
# 20 stocks from 1990-01-02 to 2022-12-28. We then convert the prices to returns.

import cvxpy as cp
import numpy as np
import pandas as pd
from plotly.io import show

from skfolio import RiskMeasure
from skfolio.datasets import load_sp500_dataset
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.preprocessing import prices_to_returns

prices = load_sp500_dataset()
X = prices_to_returns(prices)

# %%
# Exposure per Issuer
# ===================
# To illustrate how to aggregate asset weights by issuer, we assume that
# AAPL and AMD share a common issuer, as do KO and PFE. These assignments
# are hypothetical. We use the tickers as issuer identifiers for the
# remaining stocks.
issuer_by_asset = X.columns.to_series()
issuer_by_asset.loc[["AAPL", "AMD"]] = "Issuer A"
issuer_by_asset.loc[["KO", "PFE"]] = "Issuer B"

# %%
# We create a binary matrix with one row per issuer and one column per asset.
# The product of this matrix and the vector of asset weights gives the portfolio
# exposure to each issuer.
issuer_matrix = pd.get_dummies(issuer_by_asset, dtype=float).T
issuer_matrix.loc[["Issuer A", "Issuer B"], ["AAPL", "AMD", "KO", "PFE"]]

# %%
# Maximum Sharpe Ratio
# ====================
# We first fit a Maximum Sharpe Ratio model with a 10% limit per asset.
model = MeanRisk(
    objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
    risk_measure=RiskMeasure.STANDARD_DEVIATION,
    max_weights=0.10,
)
portfolio = model.fit_predict(X)

portfolio.name = "Baseline"
baseline = issuer_matrix @ portfolio.weights
print(f"Issuer A: {baseline['Issuer A']:.2%}")
print(f"Issuer B: {baseline['Issuer B']:.2%}")
print(f"Total weight of issuers above 5%: {baseline[baseline > 0.05].sum():.2%}")

# %%
# We use `plot_composition_treemap` to group the stocks by issuer.
groups = issuer_by_asset.to_dict()
fig = portfolio.plot_composition_treemap(groups=groups)
show(fig)


# %%
# The two stocks assigned to Issuer A have a combined weight of 10.67%,
# exceeding the 10% limit per issuer. Both stocks assigned to Issuer B have
# individual weights below 5%, but their combined weight of 5.20% counts
# towards the 40% limit.
#
# UCITS Concentration Constraint
# ==============================
# We are now going to apply the UCITS 5/10/40 rule to our Maximum Sharpe Ratio
# portfolio. We first define the custom constraint function that we will pass
# to the `add_constraints` parameter of :class:`~skfolio.optimization.MeanRisk`.
def ucits_constraints(w):
    margin = 0.0001
    threshold = 0.05 - margin
    issuer_limit = 0.10 - margin
    aggregate_limit = 0.40 - margin

    issuer_weights = cp.matmul(issuer_matrix, w)
    is_counted = cp.Variable(issuer_weights.shape, boolean=True)

    constraint_1 = issuer_weights <= threshold + (issuer_limit - threshold) * is_counted

    counted_weights = cp.pos(issuer_weights - threshold * (1 - is_counted))
    constraint_2 = cp.sum(counted_weights) <= aggregate_limit

    return [constraint_1, constraint_2]


# %%
# The function takes the CVXPY variable `w` representing the asset weights
# and returns two CVXPY constraints. We first aggregate the asset weights
# by issuer and define a Boolean variable `is_counted[i]` for each issuer `i`.
#
# `constraint_1` sets the maximum weight per issuer and `constraint_2` limits
# the sum of `counted_weights` to 40%.
#
# * If `is_counted[i] = 0`, the issuer's weight cannot exceed 5% and its
#   contribution to the sum is zero.
# * If `is_counted[i] = 1`, the issuer's weight can reach 10% and its full
#   weight counts towards the 40% limit.
#
# We use the positive part (`cp.pos`) to compute `counted_weights` without
# multiplying the issuer weights by the Boolean variables.
#
# A small numerical error around the 5% threshold can change the sum by the
# full weight of an issuer. We apply a margin of one basis point to each
# limit to account for solver tolerances.
#
# We now fit the same model with the custom constraint. The Boolean variables
# require a mixed-integer solver. In this example, we use SCIP, which can be
# installed with `pip install cvxpy[SCIP]`.
model.set_params(add_constraints=ucits_constraints, solver="SCIP")
ucits_portfolio = model.fit_predict(X)

ucits_portfolio.name = "UCITS 5/10/40"
constrained = issuer_matrix @ ucits_portfolio.weights

# %%
# Analysis
# ========
# We verify the 10% and 40% limits using the unrounded issuer weights and
# the original 5% threshold.
largest_weight = constrained.max()
total_above_threshold = constrained[constrained > 0.05].sum()

print(f"Largest issuer weight: {largest_weight:.2%}")
print(f"Total weight of issuers above 5%: {total_above_threshold:.2%}")

# %%
# Both constraints are satisfied. The largest issuer weight is 9.99%, and
# the total weight of issuers above 5% has decreased from 94.83% to 39.96%.
#
# We now plot the composition of the UCITS portfolio by issuer.
fig = ucits_portfolio.plot_composition_treemap(groups=groups)
show(fig)


# %%
# Issuer Volatility Constraint
# ============================
# The `add_constraints` API also gives us access to the estimator's attributes.
# For example, we can retrieve the covariance matrix from the fitted prior.
#
# To illustrate this, we are going to extend our UCITS example by limiting
# the annualized volatility of each issuer's weighted returns to 3%.
def ucits_risk_constraints(w, model):
    constraints = ucits_constraints(w)

    distribution = model.prior_estimator_.return_distribution_
    annualized_cholesky = distribution.covariance_sqrt.components[0] * np.sqrt(252)

    weights_by_issuer = cp.multiply(issuer_matrix, w[None, :])
    issuer_volatility = cp.norm(weights_by_issuer @ annualized_cholesky, axis=1)
    constraints.append(issuer_volatility <= 0.03)
    return constraints


# %%
# By including `model` as a second argument, we can access the fitted prior
# through `model.prior_estimator_`. With the default
# :class:`~skfolio.prior.EmpiricalPrior`, `covariance_sqrt` stores the Cholesky
# factor of the daily covariance matrix. We multiply this factor by
# :math:`\sqrt{252}` to annualize volatility.
#
# We use `w[None, :]` to multiply each row of the issuer matrix by the asset
# weights. Each row of `weights_by_issuer` then contains only the weights of
# the corresponding issuer's securities.
#
# Multiplying each row by the annualized Cholesky factor and taking its
# Euclidean norm gives the annualized volatility of the issuer's weighted returns.
model.set_params(add_constraints=ucits_risk_constraints)
risk_constrained_portfolio = model.fit_predict(X)
risk_constrained_portfolio.name = "UCITS 5/10/40 + Volatility Constraint"

# %%
# We compare the annualized volatilities of the five issuers that exceeded
# the 3% limit in the original UCITS portfolio.
volatilities = pd.DataFrame()
for ptf in [ucits_portfolio, risk_constrained_portfolio]:
    issuer_returns = (X * ptf.weights) @ issuer_matrix.T
    volatilities[ptf.name] = issuer_returns.std() * np.sqrt(252)

volatilities.loc[volatilities[ucits_portfolio.name] > 0.03].map("{:.2%}".format)

# %%
# The highest annualized volatility per issuer has decreased from 5.04% to
# 3.00%. Both UCITS concentration limits remain satisfied.
