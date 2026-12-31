.. _optimization:

.. currentmodule:: skfolio.optimization

============
Optimization
============

The optimization module implements a set of methods intended for portfolio optimization.
They follow the same API as scikit-learn's `estimator`: the `fit` method takes `X` as
the assets returns and stores the portfolio weights in its `weights_` attribute.

`X` can be any array-like structure (numpy array, pandas DataFrame, etc.)

All optimization inputs (expected returns, covariance, return scenarios) are expressed
in the periodicity of `X`: with daily returns, the optimizer works with daily moments
and scenarios rather than annualized ones. Parameters that share the unit of expected
returns, such as `transaction_costs` and `management_fees`, must be expressed in the
same periodicity. See :ref:`Periodicity Convention <periodicity_convention>` for the
rationale and the cost conversion rules.

Naive Allocation
****************

The naive module implements a set of naive allocations commonly used as benchmarks for
comparing different models:

    * :class:`EqualWeighted`
    * :class:`InverseVolatility`
    * :class:`Random`

**Example:**

Naive inverse-volatility allocation:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import InverseVolatility
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = InverseVolatility()
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)


Mean-Risk Optimization
**********************

The :class:`MeanRisk` estimator can solve the below 4 objective functions:

    * Minimize Risk:

    .. math::   \begin{cases}
                \begin{aligned}
                &\min_{w} & & risk_{i}(w) \\
                &\text{s.t.} & & w^T\mu \ge min\_return \\
                & & & A w \ge b \\
                & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                \end{aligned}
                \end{cases}

    * Maximize Expected Return:

    .. math::   \begin{cases}
                \begin{aligned}
                &\max_{w} & & w^T\mu \\
                &\text{s.t.} & & risk_{i}(w) \le max\_risk_{i} \\
                & & & A w \ge b \\
                & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                \end{aligned}
                \end{cases}

    * Maximize Utility:

    .. math::   \begin{cases}
                \begin{aligned}
                &\max_{w} & & w^T\mu - \lambda \times risk_{i}(w)\\
                &\text{s.t.} & & risk_{i}(w) \le max\_risk_{i} \\
                & & & w^T\mu \ge min\_return \\
                & & & A w \ge b \\
                & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                \end{aligned}
                \end{cases}

    * Maximize Ratio:

    .. math::   \begin{cases}
                \begin{aligned}
                &\max_{w} & & \frac{w^T\mu - r_{f}}{risk_{i}(w)}\\
                &\text{s.t.} & & risk_{i}(w) \le max\_risk_{i} \\
                & & & w^T\mu \ge min\_return \\
                & & & A w \ge b \\
                & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                \end{aligned}
                \end{cases}

With :math:`risk_{i}` a risk measure among:

    * Variance
    * Semi-Variance
    * Standard-Deviation
    * Semi-Deviation
    * Mean Absolute Deviation
    * First Lower Partial Moment
    * CVaR (Conditional Value at Risk)
    * EVaR (Entropic Value at Risk)
    * Worst Realization (worst return)
    * CDaR (Conditional Drawdown at Risk)
    * Maximum Drawdown
    * Average Drawdown
    * EDaR (Entropic Drawdown at Risk)
    * Ulcer Index
    * Gini Mean Difference

When `target_weights` is set, risk measures apply to active returns, while
`transaction_costs` and `management_fees` apply to the asset weights. Tail and
drawdown measures (CVaR, EVaR, worst realization, and drawdowns) include
transaction costs and management fees.

It supports the following parameters:

    * Weight Constraints
    * Budget Constraints
    * Group Constraints
    * Transaction Costs
    * Management Fees
    * L1 and L2 Regularization
    * Turnover Constraint
    * Tracking Error Constraint
    * Uncertainty Set on Expected Returns
    * Uncertainty Set on Covariance
    * Expected Return Constraints
    * Risk Measure Constraints
    * Custom Objective
    * Custom Constraints
    * Prior Estimator

**Example:**

Maximum Sharpe Ratio portfolio:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.VARIANCE,
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.sharpe_ratio)

Prior Estimator
===============

Every portfolio optimization has a parameter named `prior_estimator`.
The :ref:`prior estimator <prior>` fits a :class:`~skfolio.prior.ReturnDistribution` containing
estimates of expected asset returns, covariance matrix, returns and Cholesky
decomposition of the covariance. It represents the investor’s prior beliefs about the
model used to estimate such distribution.

When the prior follows the native NaN-aware convention, compatible optimizers solve the
optimization problem on the investable subset and expand `weights_` back to the full
input universe. See :ref:`Missing Data and Changing Universes <missing_data>` for
details.

The available prior estimators are:

    * :class:`~skfolio.prior.EmpiricalPrior`
    * :class:`~skfolio.prior.BlackLitterman`
    * :class:`~skfolio.prior.TimeSeriesFactorModel`

**Example:**

Minimum Variance portfolio using a Factor Model:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio.datasets import load_factors_dataset, load_sp500_dataset
    from skfolio.optimization import MeanRisk
    from skfolio.preprocessing import prices_to_returns
    from skfolio.prior import TimeSeriesFactorModel

    prices = load_sp500_dataset()
    factor_prices = load_factors_dataset()

    X, factors = prices_to_returns(prices, factor_prices)
    X_train, X_test, factors_train, factors_test = train_test_split(X, factors, test_size=0.33, shuffle=False)

    model = MeanRisk(prior_estimator=TimeSeriesFactorModel())
    model.fit(X_train, factors=factors_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)



Combining Prior Estimators
==========================

Prior estimators can be combined together, making it possible to design complex models:

**Example:**

This example is **purposely complex** to demonstrate how multiple estimators can be
combined.

The model below is a Maximum Sharpe Ratio optimization using a Factor Model for the
estimation of the **assets** expected returns and covariance matrix. A Black & Litterman
model is used for the estimation of the **factors** expected returns and covariance matrix,
incorporating the analysts' views on the factors. Finally, the Black & Litterman prior
expected returns are estimated using an equal-weighted market equilibrium with a risk
aversion of 2 and a denoised prior covariance matrix:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio.datasets import load_factors_dataset, load_sp500_dataset
    from skfolio.moments import DenoiseCovariance, EquilibriumMu
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.preprocessing import prices_to_returns
    from skfolio.prior import BlackLitterman, EmpiricalPrior, TimeSeriesFactorModel

    prices = load_sp500_dataset()
    factor_prices = load_factors_dataset()

    X, factors = prices_to_returns(prices, factor_prices)
    X_train, X_test, factors_train, factors_test = train_test_split(X, factors, test_size=0.33, shuffle=False)

    factor_views = ["MTUM - QUAL == 0.0003 ",
                    "SIZE - USMV == 0.0004",
                    "VLUE == 0.0006"]

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        prior_estimator=TimeSeriesFactorModel(
            factor_prior_estimator=BlackLitterman(
                prior_estimator=EmpiricalPrior(
                    mu_estimator=EquilibriumMu(risk_aversion=2),
                    covariance_estimator=DenoiseCovariance()
                ),
                views=factor_views)
        )
    )

    model.fit(X_train, factors=factors_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)



Custom Estimator
================
It is very common to use a custom implementation for the moments estimators. For
example, you may want to use an in-house estimation for the covariance or a predictive
model for the expected returns.

Below is a simple example of how you would implement a custom covariance estimator.
For more complex cases and estimators, check the :ref:`API Reference <api>`.

.. code-block:: python

    import numpy as np
    from sklearn.utils.validation import validate_data

    from skfolio.datasets import load_sp500_dataset
    from skfolio.moments import BaseCovariance
    from skfolio.optimization import MeanRisk
    from skfolio.preprocessing import prices_to_returns
    from skfolio.prior import EmpiricalPrior

    prices = load_sp500_dataset()
    X = prices_to_returns(prices)


    class MyCustomCovariance(BaseCovariance):
        def __init__(self, my_param=0):
            super().__init__()
            self.my_param = my_param

        def fit(self, X, y=None):
            X = validate_data(self, X)
            # Your custom implementation goes here
            covariance = np.cov(X.T, ddof=self.my_param)
            self._set_covariance(covariance)
            return self


    model = MeanRisk(
        prior_estimator=EmpiricalPrior(covariance_estimator=MyCustomCovariance(my_param=1)),
    )
    model.fit(X)



Worst-Case Optimization
=======================
With the `mu_uncertainty_set_estimator` parameter, the expected returns of the assets
are modeled with a :ref:`norm-ball uncertainty set <uncertainty_set_estimator>`. This
approach is known as worst-case optimization and falls under the class of robust
optimization. It mitigates the instability that arises from estimation errors of the
expected returns.

**Example:**

Worst-case maximum Mean/CDaR ratio (Conditional Drawdown at Risk) with an ellipsoidal
uncertainty set for the expected returns of the assets:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.preprocessing import prices_to_returns
    from skfolio.uncertainty_set import BootstrapMuUncertaintySet

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.CDAR,
        mu_uncertainty_set_estimator=BootstrapMuUncertaintySet(confidence_level=0.9),
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)
    print(portfolio.cdar_ratio)

Covariance uncertainty is configured with `covariance_uncertainty_set_estimator`.
It is applied to the variance risk measure or a `max_variance` constraint. Generic
estimators use a lifted semidefinite formulation, while
:class:`~skfolio.uncertainty_set.OrthogonalCovarianceUncertaintySet` uses a compact
representation in the factor model's orthogonal space.

.. _custom_portfolio_constraints:

Custom Constraints
==================

With `add_constraints`, you can define custom constraints on the asset weights.
The function takes the weights `w` and returns a CVXPY constraint or a list of
constraints. It can also take the estimator as a second argument to access
fitted attributes.

In this example, we limit the combined weight of the three largest positions
in a minimum variance portfolio to 30%.

.. code-block:: python

    import cvxpy as cp

    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import MeanRisk
    from skfolio.preprocessing import prices_to_returns

    X = prices_to_returns(load_sp500_dataset())
    model = MeanRisk(add_constraints=lambda w: cp.sum_largest(w, 3) <= 0.30)
    model.fit(X)
    print(sum(sorted(model.weights_)[-3:]))

The :ref:`Custom Constraint <sphx_glr_auto_examples_mean_risk_plot_custom_constraint.py>`
tutorial shows how to apply the UCITS 5/10/40 rule.


Going Further
=============
You can explore the remaining parameters (constraints, L1 and L2 regularization, costs,
turnover, tracking error, etc.) with the
:ref:`Mean-Risk examples <mean_risk_examples>` and the :class:`MeanRisk` API.

Risk Budgeting
**************

The :class:`RiskBudgeting` solves the below convex problem:

    .. math::   \begin{cases}
                \begin{aligned}
                &\min_{w} & & risk_{i}(w) \\
                &\text{s.t.} & & b^T log(w) \ge c \\
                & & & w^T\mu \ge min\_return \\
                & & & A w \ge b \\
                & & & w \ge0
                \end{aligned}
                \end{cases}

with :math:`b` the risk budget vector and :math:`c` an auxiliary variable of the log
barrier.

And :math:`risk_{i}` a risk measure among:

    * Variance
    * Semi-Variance
    * Standard-Deviation
    * Semi-Deviation
    * Mean Absolute Deviation
    * First Lower Partial Moment
    * CVaR (Conditional Value at Risk)
    * EVaR (Entropic Value at Risk)
    * Worst Realization (worst return)
    * CDaR (Conditional Drawdown at Risk)
    * Maximum Drawdown
    * Average Drawdown
    * EDaR (Entropic Drawdown at Risk)
    * Ulcer Index
    * Gini Mean Difference
    * First Lower Partial Moment

It supports the following parameters:

    * Weight Constraints
    * Budget Constraints
    * Group Constrains
    * Transaction Costs
    * Management Fees
    * Expected Return Constraints
    * Custom Objective
    * Custom constraints
    * Prior Estimator

Limitations are imposed on certain constraints, such as long-only weights, to ensure the
problem remains convex.

**Example:**

CVaR (Conditional Value at Risk) Risk Parity portfolio:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import RiskBudgeting
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = RiskBudgeting(risk_measure=RiskMeasure.CVAR)
    model.fit(X_train)
    print(model.weights_)

    portfolio_train = model.predict(X_train)
    print(portfolio_train.annualized_sharpe_ratio)
    print(portfolio_train.contribution(measure=RiskMeasure.CVAR))

    portfolio_test = model.predict(X_test)
    print(portfolio_test.annualized_sharpe_ratio)
    print(portfolio_test.contribution(measure=RiskMeasure.CVAR))


Maximum Diversification
***********************

The :class:`MaximumDiversification` maximizes the diversification ratio, which is the
ratio of the weighted volatilities over the total volatility.

**Example:**

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import MaximumDiversification
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = MaximumDiversification()
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.diversification)



Distributionally Robust CVaR
****************************

:class:`DistributionallyRobustCVaR` maximizes the worst-case value of expected return
minus `risk_aversion` times CVaR. Both quantities are evaluated under the same
distribution.

The model considers a Wasserstein ball centered on the joint distribution of asset
returns from the fitted prior. Each scenario has the same probability unless the prior
provides `sample_weight`. The worst-case distribution can include returns that were
never observed in the sample.

The radius of the Wasserstein ball is controlled by `wasserstein_ball_radius`. A radius
of zero means that only the fitted distribution is considered. Increasing the radius
allows for more uncertainty about the distribution of returns. In the
:ref:`S&P 500 example <distributionally_robust_examples>`, this brings the weights
closer to those of the equally weighted portfolio.

Mohajerin Esfahani and Kuhn (2018) showed how to reformulate this optimization over
distributions as a finite convex program. With the piecewise linear representation of
CVaR by Rockafellar and Uryasev (2000), the problem is a linear program.

As in :class:`MeanRisk`, transaction costs and management fees reduce expected return
and increase CVaR by the same amount. The L1 and L2 penalties apply only to the
optimization objective. Adding L2 regularization makes the objective quadratic.

**Example:**

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import DistributionallyRobustCVaR
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X = X["2020":]
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = DistributionallyRobustCVaR(wasserstein_ball_radius=0.01)
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.cvar)


Hierarchical Risk Parity
************************

The :class:`HierarchicalRiskParity` (HRP) is a portfolio optimization method developed
by Marcos Lopez de Prado.

By default, this algorithm uses a distance matrix to compute hierarchical clusters
using the Hierarchical Tree Clustering algorithm. It then employs seriation to
rearrange the assets in the dendrogram, minimizing the distance between adjacent
leaves. It also supports :class:`~skfolio.seriation.SpectralSeriation`, which orders
assets directly from the distance matrix without building a clustering tree.

The final step is the recursive bisection of the ordered asset list, where each
cluster is split into two sub-clusters in a top-down manner. For each sub-cluster,
we compute the total cluster risk of an inverse-risk allocation. A weighting factor
is then computed from these two sub-cluster risks, which is used to update the
cluster weight.

.. note ::

    The original paper uses the variance as the risk measure and the single-linkage
    method for the Hierarchical Tree Clustering algorithm. Here we generalize it to
    multiple risk measures, linkage methods and seriation methods.
    The default linkage method is set to the Ward
    variance minimization algorithm, which is more stable and has better properties
    than the single-linkage method.


It supports all :ref:`prior estimators <prior>` and :ref:`risk measures <measures_ref>`
as well as weight constraints.

It also supports all :ref:`distance estimators <distance>` through the
`distance_estimator` parameter. It fits a distance model for the
estimation of the codependence and the distance matrix used by the seriation
estimator:

    * :class:`~skfolio.distance.PearsonDistance`
    * :class:`~skfolio.distance.KendallDistance`
    * :class:`~skfolio.distance.SpearmanDistance`
    * :class:`~skfolio.distance.CovarianceDistance`
    * :class:`~skfolio.distance.DistanceCorrelation`
    * :class:`~skfolio.distance.MutualInformation`
    * :class:`~skfolio.distance.GraphDistance`

**Example:**

Hierarchical Risk Parity with semi (downside) standard-deviation as the risk measure and
mutual information as the distance estimator:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.distance import MutualInformation
    from skfolio.optimization import HierarchicalRiskParity
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = HierarchicalRiskParity(
        risk_measure=RiskMeasure.SEMI_DEVIATION, distance_estimator=MutualInformation()
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)
    print(portfolio.contribution(measure=RiskMeasure.SEMI_DEVIATION))


.. _asset_seriation:

Seriation for HRP and Schur
***************************

:class:`~skfolio.optimization.HierarchicalRiskParity` and
:class:`~skfolio.optimization.SchurComplementary` accept a `seriation_estimator`
to choose the asset order used by recursive allocation. The default,
:class:`~skfolio.seriation.HierarchicalSeriation`, preserves Ward linkage and
optimal leaf ordering. :class:`~skfolio.seriation.SpectralSeriation` orders a
distance matrix using a spectral coordinate and aligns its orientation across
`partial_fit` calls.

The distance estimator can use three different inputs:

* **Prior return scenarios (default).** With `distance_from_prior=True`, the
  distance estimator is fitted on the return scenarios produced by the prior.
  This accepts any distance estimator fitted from returns, such as `PearsonDistance`,
  `SpearmanDistance` or `CovarianceDistance` configured with a covariance estimator.

* **Prior covariance.** Set
  `distance_estimator=CovarianceDistance(covariance_estimator="precomputed")`
  to convert the prior's covariance into distances without estimating another
  covariance. This configuration requires `distance_from_prior=True` for both
  `fit` and `partial_fit`.

* **Input returns.** Set `distance_from_prior=False` to fit the distance estimator
  on the original `X` supplied to the optimization estimator's `fit(X)` or
  `partial_fit(X)`. In a pipeline, `X` is the output of the earlier steps.
  For `fit`, the same distance estimators as in the prior return scenarios option
  are supported. For `partial_fit`, the distance must support incremental learning,
  as described below.

In all three cases, portfolio allocation uses the prior's moments and return
scenarios. Distances fitted from the prior use only investable assets. Excluded
assets receive zero weight.

For example, a factor-model prior can supply the allocation covariance while a
separate covariance estimator measures dependence from input returns:

.. code-block:: python

    from skfolio.datasets import load_factors_dataset
    from skfolio.distance import CovarianceDistance
    from skfolio.moments import EWCovariance
    from skfolio.optimization import SchurComplementary
    from skfolio.prior import TimeSeriesFactorModel
    from skfolio.seriation import SpectralSeriation

    X, factors = prices_to_returns(load_sp500_dataset(), load_factors_dataset())

    factor_prior = TimeSeriesFactorModel()

    model = SchurComplementary(
        prior_estimator=factor_prior,
        distance_estimator=CovarianceDistance(EWCovariance()),
        distance_from_prior=False,
        seriation_estimator=SpectralSeriation(),
    )
    model.fit(X, factors=factors)

Custom distances inherit from :class:`~skfolio.distance.BaseDistance`. Override
its read-only `requires_covariance_input` property to return `True` when `X` must
contain covariance. The property must reflect the current parameters before
fitting. The base class derives the scikit-learn `pairwise` input tag from it.
HRP and Schur supply the prior covariance to these distances, which require
`distance_from_prior=True`.

See :ref:`seriation` for the available algorithms, input requirements and online
updates, and :ref:`seriation_turnover` for their potential effect on turnover.

HERC and NCO use clustering estimators because their allocations require clusters.

Online Learning
===============

HRP and Schur support `partial_fit` when their prior and its components support
incremental learning. Each call updates the prior once from new observations, then
computes distances, seriation and portfolio weights. Distance updates depend on the
chosen input:

* With `distance_from_prior=True`, a distance estimated from prior return scenarios
  is fitted afresh on the current scenarios. This supports batch-only distances,
  such as `PearsonDistance`, and priors that truncate or regenerate scenarios.
* With `CovarianceDistance("precomputed")`, the optimizer calls the distance's `fit`
  on the current prior covariance. No additional covariance is estimated, and the
  distance itself does not need to support `partial_fit`.
* With `distance_from_prior=False`, the distance must support `partial_fit`, for
  example `CovarianceDistance(EWCovariance())`. It consumes each new batch once,
  including observations for assets that are not yet investable. Batch-only
  configurations, such as `PearsonDistance` and `CovarianceDistance()` with its
  default `GerberCovariance`, require `distance_from_prior=True` during online
  learning.

The optimizer updates `SpectralSeriation` through `partial_fit` and refits
`HierarchicalSeriation` through `fit`. Refitting the distance does not reset the
spectral estimator's history. See :ref:`seriation` for their respective behavior.

The prior needs enough warm-up observations to produce valid moments. A separate
distance estimator must also provide the required distances for every investable
asset. With `distance_from_prior=True` and `CovarianceDistance("precomputed")`,
distances use the prior's covariance and share its warm-up period.

Weight bounds apply to investable assets.

With the default `PearsonDistance`, update cost grows with the prior's stored history.
For long runs, `CovarianceDistance("precomputed")` avoids repeated estimation, or the
prior's `max_history` can limit the number of scenarios.

For a worked example with late listings, delistings, holidays and asset warm-up,
see :ref:`sphx_glr_auto_examples_online_learning_plot_online_schur_changing_universe.py`.

Hierarchical Equal Risk Contribution
************************************

The :class:`HierarchicalEqualRiskContribution` (HERC) is a portfolio optimization method
developed by Thomas Raffinot.

This algorithm uses a distance matrix to compute hierarchical clusters using the
Hierarchical Tree Clustering algorithm. It then computes, for each cluster, the total
cluster risk of an inverse-risk allocation.

The final step is the top-down recursive division of the dendrogram, where the assets
weights are updated using a naive risk parity within clusters.

It differs from the Hierarchical Risk Parity by exploiting the dendrogram shape
during the top-down recursive division instead of bisecting the ordered asset list.

.. note ::

    The default linkage method is set to the Ward
    variance minimization algorithm, which is more stable and has better properties
    than the single-linkage method.


It supports all :ref:`prior estimators <prior>` and :ref:`risk measures <measures_ref>`
as well as weight constraints.

It also supports all :ref:`distance estimators <distance>` through the
`distance_estimator` parameter. It fits a distance model for the
estimation of the codependence and the distance matrix used to compute the linkage
matrix:

    * :class:`~skfolio.distance.PearsonDistance`
    * :class:`~skfolio.distance.KendallDistance`
    * :class:`~skfolio.distance.SpearmanDistance`
    * :class:`~skfolio.distance.CovarianceDistance`
    * :class:`~skfolio.distance.DistanceCorrelation`
    * :class:`~skfolio.distance.MutualInformation`
    * :class:`~skfolio.distance.GraphDistance`

**Example:**

Hierarchical Equal Risk Contribution with CVaR (Conditional Value at Risk) as the risk
measure and mutual information as the distance estimator:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.distance import MutualInformation
    from skfolio.optimization import HierarchicalEqualRiskContribution
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = HierarchicalEqualRiskContribution(
        risk_measure=RiskMeasure.CVAR,
        distance_estimator = MutualInformation()
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)
    print(portfolio.contribution(measure=RiskMeasure.CVAR))


Nested Clusters Optimization
****************************

The :class:`NestedClustersOptimization` (NCO) is a portfolio optimization method
developed by Marcos Lopez de Prado.

It uses a distance matrix to compute clusters using a clustering algorithm (
Hierarchical Tree Clustering, KMeans, etc.). For each cluster, the inner-cluster
weights are computed by fitting the inner-estimator on each cluster using the whole
training data. Then the outer-cluster weights are computed by training the
outer-estimator using out-of-sample estimates of the inner-estimators with
cross-validation. Finally, the final assets weights are the dot-product of the
inner-weights and outer-weights.

.. note ::

    The original paper uses KMeans as the clustering algorithm, minimum Variance for
    the inner-estimator and equal-weighted for the outer-estimator. Here we generalize
    it to all `sklearn` and `skfolio` clustering algorithms (Hierarchical Tree
    Clustering, KMeans, etc.), all portfolio optimizations (Mean-Variance, HRP, etc.)
    and risk measures (variance, CVaR, etc.).
    To avoid data leakage at the outer-estimator, we use out-of-sample estimates to
    fit the outer estimator.

It supports all :ref:`distance estimators <distance>`
and :ref:`clustering estimator <cluster>` (both `skfolio` and `sklearn`)

**Example:**

Nested Clusters Optimization with KMeans as the clustering algorithm, Kendall Distance
as the distance estimator, Minimum Semi-Variance as the inner estimator, and CVaR Risk
Parity as the outer (meta) estimator trained on the out-of-sample estimates from the
KFold cross-validation and run with parallelization:

.. code-block:: python

    from sklearn.cluster import KMeans
    from sklearn.model_selection import KFold, train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.distance import KendallDistance
    from skfolio.optimization import MeanRisk, NestedClustersOptimization, RiskBudgeting
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    model = NestedClustersOptimization(
        inner_estimator=MeanRisk(risk_measure=RiskMeasure.SEMI_VARIANCE),
        outer_estimator=RiskBudgeting(risk_measure=RiskMeasure.CVAR),
        distance_estimator=KendallDistance(),
        clustering_estimator=KMeans(n_init="auto"),
        cv=KFold(),
        n_jobs=-1,
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)
    print(portfolio.contribution(measure=RiskMeasure.CVAR))


The `cv` parameter can also be a combinatorial cross-validation, such as
:class:`CombinatorialPurgedCV`, in which case each cluster's
out-of-sample outputs are a collection of multiple paths instead of one single path.
The selected out-of-sample path among this collection of paths is chosen according to
the `quantile` and `quantile_measure` parameters.

.. _graph_based_allocation:

Allocation with Graph Distances
*******************************

:class:`~skfolio.distance.GraphDistance` measures similarity between assets'
dependencies. This supports diversification across underlying vulnerabilities,
including risks that have not materialized historically and are not captured by
return correlations.

Return-based distances reflect the dependence observed over the estimation period.
A graph also describes exposures to events that may be rare or absent in that
history, such as a prolonged supplier outage.

For example, suppose three car manufacturers source batteries from Supplier A and two
from Supplier B. Their returns may be correlated because they respond to the same
automotive demand. A production outage at Supplier A disrupts the first three
manufacturers. Graph-based clustering groups the manufacturers by supplier, allowing
allocation across groups to diversify exposure to supply disruptions.

**HRP** uses graph distance to order the manufacturers by dependency similarity. It
then splits that order into halves and allocates between the resulting groups
according to risks estimated from their returns. With Supplier A's customers first,
the initial split places two of them in one group and the remaining three
manufacturers in the other. **HERC** preserves the selected supplier-based groups and
allocates between them according to their risks. **NCO** builds a portfolio for each
group, then allocates between those portfolios. Equal allocation at this stage gives
each group 50%, regardless of its number of manufacturers. **Schur** uses HRP's
grouping approach and also accounts for covariance between groups.

See :ref:`graph_distances` for graph construction and an HRP example.


Stacking Optimization
*********************

:class:`StackingOptimization` is an ensemble method that consists of stacking the outputs
of individual portfolio optimizations with a final portfolio optimization.

The final weights are the dot product of the individual optimizations' weights and the final
optimization's weights.

Stacking leverages the strengths of each individual portfolio optimization by
using their outputs as inputs to a final portfolio optimization.

To avoid data leakage, out-of-sample estimates are used to fit the outer
optimization.

**Example:**

Stacking Optimization with Minimum Semi-Variance and CVaR Risk Parity
stacked together using Minimum Variance as the final (meta) estimator.

.. code-block:: python

    from sklearn.model_selection import KFold, train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import MeanRisk, RiskBudgeting, StackingOptimization
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    estimators = [
        ('model1', MeanRisk(risk_measure=RiskMeasure.SEMI_VARIANCE)),
        ('model2', RiskBudgeting(risk_measure=RiskMeasure.CVAR))
    ]

    model = StackingOptimization(
        estimators=estimators,
        final_estimator=MeanRisk(),
        cv=KFold(),
        n_jobs=-1
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)


The `cv` parameter can also be a combinatorial cross-validation, such as
:class:`CombinatorialPurgedCV`, in which case each out-of-sample outputs are a
collection of multiple paths instead of one single path. The selected out-of-sample path
among this collection of paths is chosen according to the `quantile` and
`quantile_measure` parameters.

.. _tracking_error_optimization:

Tracking Error Optimization
****************************

Tracking error measures the deviation between a portfolio's performance and a benchmark.
`skfolio` provides three approaches for tracking error optimization:

1. **Return-based tracking error constraint** (via `max_tracking_error`):
   Constrains the tracking error while optimizing another objective (e.g., minimize CVaR).

2. **Weight-based target** (via `target_weights`):
   Minimizes tracking error by finding weights that minimize deviation from a target
   portfolio allocation.

3. **Return-based target** (via :class:`BenchmarkTracker`):
   Minimizes tracking error by optimizing on excess returns (portfolio returns
   minus benchmark returns).

**Example 1: Return-based tracking error constraint**

Minimize CVaR while constraining the tracking error to 0.50% vs a benchmark:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset, load_sp500_index
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()
    spx_prices = load_sp500_index()

    X, y = prices_to_returns(prices, spx_prices)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, shuffle=False
    )

    model = MeanRisk(
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        risk_measure=RiskMeasure.CVAR,
        max_tracking_error=0.005,  # 0.50% tracking error constraint
    )
    model.fit(X_train, y_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.cvar)

**Example 2: Weight-based target**

Minimize tracking error vs an equal-weighted target portfolio:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    import numpy as np
    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()

    X = prices_to_returns(prices)
    X_train, X_test = train_test_split(X, test_size=0.33, shuffle=False)

    # Define target portfolio (e.g., equal-weighted)
    n_assets = X.shape[1]
    target_weights = np.ones(n_assets) / n_assets

    model = MeanRisk(
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        target_weights=target_weights,
    )
    model.fit(X_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    print(portfolio.annualized_sharpe_ratio)

**Example 3: Return-based target**

Minimize tracking error vs a benchmark's returns:

.. code-block:: python

    from sklearn.model_selection import train_test_split

    from skfolio import RiskMeasure
    from skfolio.datasets import load_sp500_dataset, load_sp500_index
    from skfolio.optimization import BenchmarkTracker
    from skfolio.preprocessing import prices_to_returns

    prices = load_sp500_dataset()
    benchmark_prices = load_sp500_index()

    X, y = prices_to_returns(prices, benchmark_prices)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y["SP500"], test_size=0.33, shuffle=False
    )

    model = BenchmarkTracker(
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
    )
    model.fit(X_train, y_train)
    print(model.weights_)

    portfolio = model.predict(X_test)
    # Compare portfolio returns to benchmark
    excess_returns = portfolio.returns - y_test.values
    tracking_error = np.std(excess_returns, ddof=1)
    print(f"Tracking Error: {tracking_error:0.2%}")

.. _optimization_fallbacks:

Fallbacks
*********

Optimization can sometimes fail during a given rebalancing. For example, a convex
mean-variance problem with strict risk or sector constraints may become infeasible on
specific dates.

All optimization estimators accept a `fallback` parameter. It can be None, a fallback
estimator, `"previous_weights"`, or a list combining estimators and
`"previous_weights"`. If the primary estimator raises an error during `fit`, the
configured fallbacks are tried in order until one succeeds. This includes errors from
input validation or from fitting the prior.

Each fallback estimator is cloned and fitted independently on the original inputs. Its
weights, asset names and asset count are copied to the primary estimator, so `fit` still
returns the original estimator instance. The fitted fallback is available through
`fallback_`. Its estimates remain separate from those of the primary estimator.

The `"previous_weights"` fallback reuses the allocation supplied through
`previous_weights`. If the current investable universe is known, assets outside it
receive zero weight. The remaining weights stay unchanged, without rescaling or checking
them against the primary optimizer's constraints, so part of the portfolio may remain in
cash. In a manual fitting loop, the caller supplies the holdings to retain through
`previous_weights` before each call.

Each attempt is recorded in `fallback_chain_`. After a successful fallback,
`fallback_` contains the fitted estimator or the string `"previous_weights"`.

This mechanism allows automated production pipelines to continue when the primary
optimization fails and a fallback succeeds. The configured fallback sequence supports
reproducibility, while the recorded attempts provide traceability and auditability.
Fallbacks can also switch allocation methods or deliberately relax constraints in a
controlled sequence when the original problem is infeasible or a solver cannot converge.

If every fallback fails, `raise_on_failure=True` raises the final error. With
`raise_on_failure=False`, the estimator emits a warning and sets `weights_` to None,
so subsequent calls to `predict` return a :class:`~skfolio.portfolio.FailedPortfolio`.
See :ref:`optimization_failure_handling`.

Example: The primary model is a minimum-variance optimization made intentionally
infeasible (the assets' minimum weights are set to 10%, which exceeds the feasible
upper bound of 1/n_assets = 5%). As a fallback, we provide a feasible minimum-variance
model with a 2% minimum weight constraint:

.. code-block:: python

    model = MeanRisk(
        min_weights=0.1,  # intentionally infeasible
        fallback=MeanRisk(min_weights=0.02),  # feasible fallback
    )
    model.fit(X_train)
    print(model.weights_)

    # Let's retrieve the fitted fallback that produced the final result:
    print(model.fallback_)
    # Let's display the sequence of attempts and their outcomes:
    print(model.fallback_chain_)
    # The fallback audit trail is also propagated to the predicted portfolio:
    portfolio = model.predict(X_test)
    assert portfolio.fallback_chain == model.fallback_chain_

When calling `predict`, the selected fallback and the full attempt log are propagated
to the resulting portfolio via `fallback_chain`.


For a step-by-step tutorial and more details, see
:ref:`sphx_glr_auto_examples_mean_risk_plot_17_failure_and_fallbacks.py`.


.. _optimization_failure_handling:

Failure Handling
****************
In research, cross-validation and hyperparameter tuning (e.g., walk-forward, multiple
randomized cross-validation), it's often useful to let all runs complete while keeping
a full record of failures instead of stopping on the first failed rebalancing.

During `fit`, the configured fallbacks can handle input validation errors, failures
while fitting the prior or other estimators, and optimization failures. If a fallback
succeeds, `fit` returns normally with its allocation for either value of
`raise_on_failure`. When no fallback succeeds:

- If `raise_on_failure=True` (default), the final error is raised after all
  configured fallbacks have failed. Without a fallback, this is the primary error.
  This setting is useful in production when the primary optimization or a fallback
  is expected to succeed. After a raised error, further predictions or updates
  require a fresh estimator or a new successful `fit`.
- If `raise_on_failure=False`, the estimator emits a warning and sets `weights_` to
  None. Subsequent calls to `predict` return a
  :class:`~skfolio.portfolio.FailedPortfolio` containing the failure diagnostics.

`FailedPortfolio` behaves like an augmented NaN: it marks a failed period while
retaining diagnostics and compatibility with downstream portfolio analytics.
Research evaluations can finish while preserving the full timeline of successful
and failed rebalances.

The estimator records the outcome in the following attributes:

- `error_` contains the final error message, or None after a successful allocation
  or fallback. For multiple portfolios, it is a list as described below.
- `fallback_` contains the successful fallback estimator or `"previous_weights"`.
  It is None when no fallback succeeds.
- `fallback_chain_` contains the sequence of attempts, starting with the primary
  estimator. Each entry records `"success"` or an error message. This attribute is
  None when no fallback chain was attempted.

During `partial_fit`, the estimator first updates the prior and other estimators, then
computes portfolio weights. The `fallback` and `raise_on_failure` settings apply only to
optimization failures after those updates have completed. Errors from input validation
or from updating the prior and other estimators are always raised. Online fitting
supports only `fallback=None` or `fallback="previous_weights"`, because fallback
estimators have not accumulated the primary model's online history. Estimator fallbacks
are available during batch `fit`, where each one is fitted independently on the supplied
history.

See :ref:`Updates and Failure Handling <online_failure_handling>` for the online
continuation and restart rules.

Expected failures while computing portfolio weights raise
:class:`~skfolio.exceptions.OptimizationError`. Convex optimization steps, including
HERC's constraint adjustment, raise its subtype
:class:`~skfolio.exceptions.ConvexOptimizationError`. Catching `OptimizationError`
allows the same error handler to cover portfolio optimization failures across
estimators. Catching `ConvexOptimizationError` limits it to failures of convex
optimization steps.

A successful batch fallback can provide weights even if the primary model did not finish
fitting. A batch error suppressed with `raise_on_failure=False` can also leave the
primary model incompletely fitted. In both cases, online learning requires a fresh
estimator or a successful `fit` of the primary model before the next `partial_fit`.

Example: proceed without raising and retrieve failure diagnostics

.. code-block:: python

    from skfolio.optimization import MeanRisk

    # Configure an intentionally infeasible problem
    model = MeanRisk(
        min_weights=1.0,
        raise_on_failure=False,  # do not raise; collect diagnostics instead
    )

    model.fit(X_train)  # does not raise; weights_ is None on failure
    print(model.error_)          # stringified error message
    print(model.fallback_chain_) # None because no fallback was configured

    ptf = model.predict(X_test)  # returns a FailedPortfolio sentinel
    print(type(ptf).__name__)    # "FailedPortfolio"
    print(ptf.optimization_error)
    print(ptf.fallback_chain)


.. _optimization_multiple_results:

Multiple Portfolios
===================

Convex optimizers can compute several portfolios in one call, for example along
an efficient frontier or with array-valued constraints. With
`raise_on_failure=False`, successful portfolios are retained and each failed
portfolio is recorded as an all-NaN row in `weights_`. The corresponding `error_`
entry contains its error message, or None for a successful portfolio. `predict`
returns a :class:`~skfolio.population.Population` containing a
:class:`~skfolio.portfolio.FailedPortfolio` for each failed row.

With `raise_on_failure=False`, fallback is attempted only when every requested portfolio
fails. If some portfolios succeed, individual failures remain recorded in the result
without separate fallback attempts. With `raise_on_failure=True`, the first optimization
failure stops the calculation, and the configured fallbacks are tried for the fitting
call as a whole.


For a complete tutorial illustrating failure handling and fallbacks, see
:ref:`sphx_glr_auto_examples_mean_risk_plot_17_failure_and_fallbacks.py`.


.. _online_portfolio_selection:

Online Portfolio Selection
==========================

:class:`~skfolio.optimization.online.ExponentiatedGradient`
and :class:`~skfolio.optimization.online.AdaGrad` use the same OCO engine with entropy
and adaptive diagonal geometry respectively.
:class:`~skfolio.optimization.online.OnlineMovingAverageReversion` uses the shared
mean-reversion predictor and passive-aggressive strategy.

:class:`~skfolio.optimization.online.PassiveAggressiveMeanReversion`
exposes the PAMR kernel. PAMR uses the latest price relatives directly. Its ``variant`` selects the
original update or linear/quadratic slack, controlled by ``aggressiveness``.
Both mean-reversion margins include residual cash or borrowing at zero return.
For example, with 25% in each of two assets returning 20% and -10%, the
portfolio price relative is 1.025, including 50% in cash.

``fit(X)`` resets all learned state. ``partial_fit(X)`` continues, processing one
row or a block sequentially. After observing row t, ``weights_`` is the target for
t+1. ``initial_weights`` specifies the learning reference before the first row;
constraints may project this reference. EG defaults to follow-the-regularized-leader (FTRL);
``update_mode="omd"`` selects local mirror descent. FTRL uses accumulated gradients
and its regularizer, so a nonuniform initial reference is not a persistent center.
AdaGrad defaults to OMD. OLMAR's window includes the current price and window-1
past prices; its predictor is neutral until that history is available.

Algorithm state, statistical estimates and account holdings have separate owners.
An optional ``prior_estimator`` must implement ``partial_fit``. It is cloned and
updated once per observed row, with metadata sliced to that row. No prior is
created by default. A fixed ``covariance`` can enforce ``max_variance`` from the
first trade. A prior-based variance limit requires historical warmup before
execution. Each prior update constrains the next target and leaves the
allocation used for the observed return unchanged.

**Minimum return and distribution risk limits**

``min_return`` constrains expected return after transaction costs and management
fees, including costs of liquidating named entry positions outside the current
universe. Rates must be finite and nonnegative. Per-period management fees must
be below one. Execution requires strictly positive wealth after costs.
In addition to ``max_variance``, online estimators support
``max_standard_deviation``, ``max_semi_variance``, ``max_semi_deviation``,
``max_mean_absolute_deviation``, ``max_first_lower_partial_moment``,
``max_worst_realization``, ``max_cvar``, ``max_evar``, ``max_max_drawdown``,
``max_average_drawdown``, ``max_cdar``, ``max_edar``, ``max_ulcer_index`` and
``max_gini_mean_difference``. These scalar limits reuse the convex expressions
from :class:`~skfolio.optimization.MeanRisk`, including scenario probabilities
and its additive drawdown convention. They constrain the next target; they do
not change the algorithm's learning objective or guarantee future realized risk.

These additional limits require an incremental ``prior_estimator``. Its return
distribution contains only observations available at the decision time.
Historical warmup can defer constraints until statistics become finite, but the
final warmup target and every subsequent decision require usable statistics.
Scenario-based limits require at least two observations in the prior's history.
Use :func:`~skfolio.model_selection.online_predict` with ``warmup_size`` for
out-of-sample evaluation; ``fit_predict`` cannot execute an initial allocation
before the required prior is ready. Cost-aware constraints also require explicit
previous holdings at each decision; historical warmup does not incur trades.

The ``*_beta`` parameters set tail confidence levels; ``min_acceptable_return``
and ``risk_free_rate`` retain their MeanRisk meanings. The same MeanRisk
limitations apply, including its transaction-cost relaxation for EVaR and EDaR.
These constraints invoke a convex solver at each update and can materially
increase runtime, particularly for scenario-heavy risk measures.

Online estimators accept ``max_tracking_error`` and benchmark returns through
``fit(X, y)`` or ``partial_fit(X, y)`` (also forwarded by ``online_predict``).
The tracking-error projector uses the same uncentred active-return
norm as ``MeanRisk``: ``norm(X @ weights - benchmark) / sqrt(n_observations - 1)``.
A constant nonzero active return therefore consumes the tracking-error limit.
Benchmark returns must be finite and row-aligned on every update. The cap uses
all observations seen since ``fit`` reset, including the current row, and starts
at the second observation. Before then only the other configured constraints
apply. Use at least two warmup observations before evaluating constrained targets.
Block updates consume one row at a time, so future benchmark values cannot affect
earlier targets. Tracking history is retained even with ``store_weights=False``
or a temporarily disabled entry limit, and grows with the stream.
Pass the same benchmark as ``y`` to ``regret`` for a tracked online strategy.
The benchmark affects only the strategy. A static hindsight comparator must
return a single vector of portfolio weights.

Continuous projections use the selected ``solver`` and ``solver_params`` without
retrying with another solver or dropping options. Solver errors retain their
original cause; invalid options and modeling errors propagate directly.
Continuous solutions require an optimal or optimal-inaccurate status and finite
weights. Online projections and dynamic regret also check the returned primal
values against the constraints with an absolute tolerance of 1e-6. Variance
limits and their covariance matrices are scaled together before solving.
CVXPY may warn for inaccurate solutions. Infeasible, unbounded and interrupted
results are rejected even if the solver returns candidate weights.

**Cardinality constraints**

``cardinality`` limits the number of nonzero positions. ``group_cardinalities``
limits the number within each named group and requires ``groups``; unknown group
names raise. Both reuse the batch mixed-integer constraint formulation and require
finite weight bounds. They can be combined with the other projection constraints.

Select a mixed-integer solver explicitly, for example ``solver="SCIP"`` (install
with ``pip install cvxpy[SCIP]``). ``solver_params`` supplies additional solver
options. The solver must support every cone in the complete problem: being a
mixed-integer solver alone is insufficient. Unsupported solvers and cones raise;
there is no fallback to a continuous relaxation. A discrete update requires an
optimal solver status, so an interrupted or time-limited solve is not accepted.

Discrete updates are supported for AdaGrad, OnlineMovingAverageReversion and
PassiveAggressiveMeanReversion through their quadratic geometries. Entropy and
other nonquadratic mirror updates are explicitly rejected, including active
cardinality constraints on ExponentiatedGradient. These non-convex feasible sets
remove the usual convex-domain online-update guarantees. Solves may also be much
slower and tied optima can select different supports. These are opt-in constraints,
not a change to the default algorithms.

**Minimum position thresholds**

``threshold_long`` requires every nonzero position to reach a minimum weight;
it does not require every asset to be held. It accepts a scalar, an aligned array
or a dictionary keyed by asset name. Unspecified dictionary entries default to
zero. Thresholds must be finite and nonnegative; all-zero thresholds need no
mixed-integer solver. Unlike ``min_weights``, positive thresholds permit an
asset's weight to be exactly zero.

For example, limit a portfolio to five positions, each at least 10%::

    from skfolio.optimization.online import PassiveAggressiveMeanReversion

    estimator = PassiveAggressiveMeanReversion(
        cardinality=5,
        threshold_long=0.10,
        solver="SCIP",
    )

Thresholds share the cardinality solver and geometry requirements above. They
are enforced jointly with bounds, groups, risk limits, custom constraints and
turnover. A threshold exceeding an asset's upper bound forces that asset to zero;
if the remaining assets cannot meet the budget, the update fails. Zero-turnover
holdings below an active threshold are likewise infeasible. Public online
estimators remain long-only; short-position thresholds are not exposed.

**Custom constraints**

The four online estimators accept ``add_constraints``, using the same callback
interface as convex estimators. The function receives the CVXPY weight variable
and optionally the online estimator, and returns a constraint or a list::

    import cvxpy as cp
    from skfolio.optimization.online import ExponentiatedGradient

    estimator = ExponentiatedGradient(
        add_constraints=lambda w: cp.sum_squares(w) <= 0.2,
    )

Constraints are rebuilt for each projection, including native mirror updates.
A two-argument callback can read ``model.prior_estimator_.return_distribution_``
after the current observation has updated the prior. It must use only information
available at that decision and should not mutate the estimator or retain CVXPY
variables between calls. It can run more than once per observation.

When a prior is configured, callbacks are deferred for the initial learning
reference before the first prior update. They run during subsequent warmup
updates as well as execution decisions, so the callback must handle incomplete
warmup statistics explicitly. Prior-dependent callbacks should be evaluated with
``online_predict`` and a suitable ``warmup_size``. Without warmup, callbacks are
still enforced on the first executed allocation; unavailable inputs raise rather
than silently dropping constraints.

Only continuous convex (DCP) constraints are supported. Invalid callback results,
non-convex constraints and integer variables raise explicit errors. Infeasible
constraints fail the update and require a fresh ``fit``, as with other numerical
failures. Custom constraints invoke the convex solver rather than the fast
simplex projection.

Warmup may have incomplete statistics, but entry decisions require finite estimates.

Use the existing evaluation interface::

    from skfolio.model_selection import online_predict
    from skfolio.optimization.online import ExponentiatedGradient

    estimator = ExponentiatedGradient(
        update_mode="omd",
        portfolio_params={"weight_drift": True},
    )
    portfolio = online_predict(estimator, X, warmup_size=20, test_size=1)

Portfolio handles drift, trading costs, management fees and wealth. ``previous_weights``
means actual holdings at rebalance time. A turnover limit requires explicit entry
holdings; evaluation then supplies each period's ending holdings. Historical warmup
is learning-only, and turnover applies to the final entry target. Outside warmup,
execution-constrained calls must contain one row. Diagnostic ``all_weights_`` is
available with ``store_weights=True`` and is not a record of executed trades.
The default is False to avoid accumulating unbounded target history.

After ``fit_predict``, ``predict_online`` evaluates a copy from the last executed
holdings. Assigning ``previous_weights`` explicitly or learning more observations
outside evaluation clears this snapshot. Entry overrides can change the learning
rate temporarily. Set the algorithm variant, its initialization parameters and
the prior on the estimator itself before warmup.

Current scope is a fixed asset universe, finite returns strictly greater than -1,
and contiguous one-period evaluation. Larger windows and purged gaps raise.
A numerical or prior failure can leave partially advanced state and requires a
fresh ``fit``; automatic rollback and recovery are not implemented. Shared box,
budget and named group/asset/factor constraints use the same expressions as batch convex
optimization, while the update objective retains the algorithm's own geometry.
Broader family factories remain private pending API and algorithm review.

Online factor constraints use the prior updated through the current observation.
Unknown names raise at decision time instead of dropping the constraint. The
initial learning reference precedes the first prior update and cannot yet apply
factor constraints; it is not an executed allocation.

Online weight bounds are finite and nonnegative, whether supplied as scalars,
arrays or dictionaries. Short positions are not supported by this API. Bounds
above one are allowed, as are finite nonnegative equality budgets and budget
limits. A zero equality budget leaves no risky-asset allocation; a budget above
one permits leveraged long exposure. These settings extend the textbook simplex
constraint and do not add borrowing fees or margin accounting. ``budget=None``
removes the equality constraint; use it when specifying budget limits.

Both ``left_inequality`` and ``right_inequality`` must be supplied for matrix
constraints. Missing sides raise before the online state advances.
