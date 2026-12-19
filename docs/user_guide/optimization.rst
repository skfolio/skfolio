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

Parametric Portfolio Policy
***************************

The :class:`ParametricPortfolioPolicy` estimator maps asset characteristics directly
to portfolio weights in one step, following Brandt, Santa-Clara and Valkanov (2009).
Instead of estimating expected returns and a covariance matrix and then optimizing,
the weight of each asset is its benchmark weight plus a linear tilt in its
(cross-sectionally demeaned) characteristics:

.. math::

    w_{t,i} = b_{t,i} + \frac{1}{N_t} \theta^\top \tilde{z}_{t,i}

The coefficients :math:`\theta` are chosen to maximize the average CRRA utility of
the realized portfolio return path, using the characteristics known at :math:`t` and
the returns of :math:`t + 1`. The policy can be constrained to be long-only
(`long_only=True`) and penalized for turnover (`transaction_costs`), and the fitted
coefficients can be applied to new characteristics without refitting through
`predict_weights`. The characteristics are built with the same factor
exposure estimators as the :class:`~skfolio.prior.CharacteristicsFactorModel` (see
:ref:`Factor Exposures <factor_model_factor_exposures>`) from an
:class:`~skfolio.containers.AssetPanel` passed to `fit` as `characteristics`.

**Example:**

.. code-block:: python

    from skfolio.datasets import make_synthetic_characteristics
    from skfolio.descriptor import BookToPrice, EWMomentum, LogMarketCap
    from skfolio.factor_exposure import FixedWeightedFactor
    from skfolio.model_selection import WalkForward, cross_val_predict
    from skfolio.optimization import ParametricPortfolioPolicy

    panel = make_synthetic_characteristics(n_assets=100, n_observations=1000)
    X = panel.to_dataframe(fields="returns")

    model = ParametricPortfolioPolicy(
        characteristics_exposures=[
            ("size", FixedWeightedFactor(descriptors=[("mcap", LogMarketCap())])),
            ("value", FixedWeightedFactor(descriptors=[("btp", BookToPrice())])),
            ("momentum", FixedWeightedFactor(descriptors=[("mom", EWMomentum())])),
        ],
        risk_aversion=5.0,
    )
    model.fit(X, characteristics=panel)
    print(model.coef_)

    # Walk-forward out-of-sample evaluation
    pred = cross_val_predict(
        model,
        X,
        cv=WalkForward(train_size=252, test_size=21),
        params={"characteristics": panel},
    )
    print(pred.annualized_sharpe_ratio)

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

Supervised characteristic policies (experimental)
-------------------------------------------------

:class:`SupervisedPortfolioPolicy` clones an optimizer over
non-overlapping training subperiods, then uses a configurable regressor to learn the
relationship between characteristics and those target allocations.

For a decision at observation ``t`` and ``window_size=20``, the input is the
characteristics available at ``t`` and the label is the portfolio fitted on
returns ``t+1`` through ``t+20``. Incomplete trailing windows are discarded.
``training_windows_`` and ``target_weights_`` make this timing inspectable.
Only training returns may be passed to ``fit``. The fitted
``weights_history_`` uses coefficients learned over the entire training sample
and must not be interpreted as an out-of-sample backtest.

The following example uses bundled stock prices and a trailing momentum
characteristic. It uses an equal-weight benchmark and reserves later observations
for prediction and the two evaluation examples below.

.. code-block:: python

    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from skfolio.containers import AssetPanel
    from skfolio.datasets import load_sp500_dataset
    from skfolio.descriptor import Passthrough
    from skfolio.factor_exposure import FixedWeightedFactor
    from skfolio.optimization import InverseVolatility, SupervisedPortfolioPolicy

    prices = load_sp500_dataset().loc["2019":"2020"].iloc[:240, :5]
    returns = prices.pct_change(fill_method=None).dropna().iloc[20:]
    momentum = prices.pct_change(20, fill_method=None).loc[returns.index]

    def characteristic_panel(index):
        return AssetPanel(
            fields={"momentum": momentum.loc[index].to_numpy()},
            asset_names=returns.columns.to_numpy(),
            observations=index,
        )

    X_train = returns.iloc[:160]
    characteristics_train = characteristic_panel(X_train.index)
    # Characteristics at t are used to trade before observing the return at t+1.
    decision_dates = returns.index[160:-1]
    characteristics_test = characteristic_panel(decision_dates)
    characteristics_at_decisions = characteristics_test
    X_forward_returns = returns.iloc[161:]
    exposures = [
        ("momentum", FixedWeightedFactor(
            descriptors=[("momentum", Passthrough(field="momentum"))],
            outlier_transformer="passthrough",
            scoring_transformer="passthrough",
        )),
    ]

    model = SupervisedPortfolioPolicy(
        characteristics_exposures=exposures,
        optimizer=InverseVolatility(),
        window_size=20,
        regressor=RandomForestRegressor(n_estimators=100, random_state=0),
        benchmark_mcap_power=0,  # equal-weight benchmark; no market caps required
        long_only=True,
        max_weights=0.4,
    )
    model.fit(X_train, characteristics=characteristics_train)
    targets = model.predict_weights(characteristics_test)

Here ``exposures`` is a list of named causal factor-exposure estimators, as for
``ParametricPortfolioPolicy``. The test panel must follow the training panel.
Prediction is repeatable by default. Use ``update_state=True`` to commit
exposure state after successful streaming predictions, then pass strictly later
non-overlapping panels with the same coverage asset names and ordering.
``predict(X_test)`` instead evaluates the last allocation
using the standard optimizer interface; it does not rebalance from ``targets``.

By default the estimator uses a fixed active universe. Opt-in eligibility changes
are supported within the registered columns. Label windows require complete
returns for decision-eligible assets. The model skips
training decisions with unavailable characteristics and requires all final
characteristics to be available. Constraints on the label optimizer are not
inherited by the regression policy. A separate Euclidean projection enforces
full investment, ``long_only``, ``min_weights``, ``max_weights`` and static
``linear_constraints`` on every predicted allocation. Group equations use the
existing skfolio syntax and a ``groups`` array in investment asset order.
Infeasible constraints raise an error before any label optimizers are fitted.

Regressors (including pipelines) must support cloning, fitting on a 2D matrix
and predicting a single finite value for each asset/date. The shared model fits
benchmark-relative deviations from demeaned characteristics divided by asset
count. Predictions are centered across assets before projection. Model-specific
constraints, such as positive regression coefficients, are configured on the
regressor and do not replace portfolio constraints. If no regressor is supplied,
Ridge without an intercept is used and ``alpha`` sets its penalty.

Joint whole-portfolio regression and a full reproduction of Interpretable
Supervised Portfolios remain future work.

Choosing a prediction or evaluation method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All four methods below use an already fitted regressor. None retrains it on the
future evaluation returns.

.. list-table:: Supervised policy prediction and evaluation
   :header-rows: 1
   :widths: 18 28 24 30

   * - Method
     - Inputs and purpose
     - Result
     - Accounting and constraints
   * - ``predict(X)``
     - Evaluate the last fitted allocation on a return sample. Does not use new
       characteristics or schedule policy rebalancing.
     - ``Portfolio`` using ``weights_`` and ``portfolio_params``.
     - Standard Portfolio accounting. Disabled when ``max_variance`` or
       ``max_turnover`` is enabled; use a sequential evaluator instead.
   * - ``predict_weights(characteristics)``
     - Generate targets from later characteristics, without simulating trades.
     - DataFrame of target weights, one row per decision date.
     - Projects onto policy constraints. Supply causal covariance and actual
       pre-trade holdings explicitly when their respective limits are enabled.
       No realized returns, cash ledger or transaction-cost accounting.
   * - ``evaluate_sequential(X, characteristics, ...)``
     - Evaluate scheduled rebalancing on forward returns, starting from explicit
       fully invested holdings.
     - ``MultiPeriodPortfolio`` with targets, drifted holdings and turnover.
     - Uses Portfolio's additive transaction-cost convention, without an explicit
       cash ledger. Risk estimates can be supplied or estimated causally.
   * - ``evaluate_execution(X, characteristics, ...)``
     - Evaluate funded trades, cash and eligibility changes, starting from
       explicit risky holdings and cash.
     - ``PortfolioExecution`` with targets, trades and a cash/wealth/cost ledger.
     - Deducts fees from available funds and reconciles post-fee positions.
       Risk estimates can be supplied or estimated causally. Margin, borrowing
       fees and trade execution realism are outside scope.

Choose ``predict_weights`` to inspect targets or supply them to your own execution
system. Use an evaluation method to measure the returns of the changing policy;
passing those returns to ``predict`` would evaluate only the last fitted allocation.
The two evaluators use different cost-accounting conventions, so their net returns
need not agree when fees are nonzero.

Prediction leaves fitted exposure state unchanged unless
``predict_weights(..., update_state=True)`` is requested. Both evaluation helpers
use a copy of fitted state. Decision characteristics must precede their associated
forward returns; see the timing and initial-holdings requirements below.

Risk, turnover and sequential evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``max_variance`` and ``max_turnover`` add dynamic projection constraints.
Pass ``covariance`` and ``holdings`` to ``predict_weights`` explicitly. Covariance
may be a single matrix shared across decisions, or one matrix per decision.
Named matrices are aligned to fitted assets. Holdings must contain one fully
invested pre-trade vector per decision; they are not broadcast across dates.
Turnover means ``sum(abs(target - holdings))``, without a one-half factor.
Variance units follow the supplied covariance horizon; there is no implicit
annualization. Estimates must use only information available at the decision.

Training ``weights_`` and ``weights_history_`` remain static diagnostics. Standard
``predict`` is disabled when a dynamic limit is enabled, so those allocations
cannot silently bypass risk or turnover constraints during evaluation.

``evaluate_sequential`` evaluates scheduled rebalances using the
existing ``Portfolio(weight_drift=True)`` infrastructure. Supply initial holdings
and characteristic decision dates strictly preceding their corresponding return
end dates. Each subsequent decision date must equal the preceding return end
date. Every decision must follow the training sample. ``rebalance_every=21``
trades on the first observation and every 21 observations thereafter; this is a
trading-month approximation, not a calendar-month schedule. Daily characteristic
updates and asset drift continue between trades, with zero transaction costs on
non-trading dates. Risk, weight bounds and turnover limits apply at rebalance
time; drift may move holdings outside them between rebalances. The first trade counts
against the supplied initial holdings; subsequent trades use actual drifted
ending holdings. The result is a ``MultiPeriodPortfolio`` whose constituent
portfolios expose targets, previous holdings, ending holdings and turnover.

.. code-block:: python

    model.set_params(max_variance=0.001, max_turnover=0.1)
    model.fit(X_train, characteristics=characteristics_train)
    initial_weights = model.weights_.copy()
    evaluation = model.evaluate_sequential(
        X_forward_returns,
        characteristics_at_decisions,
        initial_holdings=initial_weights,
        covariance_window=60,  # rolling past-return covariance estimation
        rebalance_every=21,
        transaction_costs=0.001,  # 10 basis points per unit of absolute traded weight
    )

Evaluation uses a separate copy of fitted model state and fresh solver objects.
It leaves the estimator unchanged on success or failure. Infeasible combinations
raise rather than relaxing a limit. The helper supports fully invested portfolios
and finite asset returns strictly above -100 percent. Cash, management fees,
unpriced exits and cash borrowing remain unsupported. Use evaluate_execution
for a funded cash ledger and changing eligibility.

Transaction costs can be a scalar, an asset-aligned vector or a dictionary keyed
by fitted asset names (omitted names default to zero). An explicit argument
overrides ``portfolio_params["transaction_costs"]``; otherwise that setting is
used. Rates must be finite and nonnegative. Costs use exactly the same pre-trade
holdings as the turnover constraint, including the initial trade. Each period
charges ``sum(cost_rate * abs(target - drifted_holdings))`` once.

This reuses Portfolio accounting: costs reduce period returns, while ending
weights follow asset-return drift. It does not introduce a cash ledger or solve
for exact self-financing trades after fees. Costs affect evaluation only; they
are not a penalty in supervised regressor fitting. Net returns are compounded
by the resulting MultiPeriodPortfolio. Nonpositive net wealth raises an error.


Automatic risk estimation uses a fresh clone of ``prior_estimator`` on trailing
observed returns at each rebalance, with ``covariance_window`` limiting history.
The default is ``EmpiricalPrior(covariance_estimator=LedoitWolf())``. The history
contains training returns and already-realized evaluation returns, never the
next holding-period return. Only the supplied return history is used; omitted
observations are not inferred from characteristic fields. Explicit covariance
and a custom prior cannot both be supplied. Direct ``predict_weights`` still
requires covariance when risk-constrained because it receives no return stream.

The :ref:`historical walk-forward tutorial
<sphx_glr_auto_examples_parametric_portfolio_policy_plot_historical_walk_forward.py>`
uses bundled equity prices, three yearly model refits, a constrained equal-weight
baseline and an execution CSV. Its fixed historical universe is not a
point-in-time constituent universe, and the example is not evidence of investment
performance. Run its ``historical_walk_forward.py`` command-line wrapper with
``--output-dir`` to save the summary and execution reports; see the parametric
portfolio policy examples for commands.
The :ref:`cash-funded execution tutorial
<sphx_glr_auto_examples_parametric_portfolio_policy_plot_cash_execution.py>`
shows rendered wealth, cash and trading-cost diagnostics, including a synthetic
all-cash interval.

Cash-funded execution and eligibility changes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``evaluate_execution`` is the explicit cash-ledger alternative to
``evaluate_sequential``. It returns ``PortfolioExecution`` rather than a
``MultiPeriodPortfolio``. It supports long/short positions and reconciles actual
trades, cash, costs and ending wealth. Initial risky holdings plus initial cash
must sum to one; all-cash initial conditions are supported.

.. code-block:: python

    # Allow the initial purchase from cash and the later full exit/reentry.
    model.set_params(long_only=True, allow_universe_changes=True, max_turnover=1.2)
    eligible_at_decisions = pd.DataFrame(
        True, index=decision_dates, columns=X_train.columns
    )
    eligible_at_decisions.iloc[20:25] = False  # synthetic all-cash interval
    model.fit(X_train, characteristics=characteristics_train)
    execution = model.evaluate_execution(
        X_forward_returns,
        characteristics_at_decisions,
        initial_holdings={asset: 0.0 for asset in X_train.columns},
        initial_cash=1.0,
        cash_weight=0.05,
        cash_returns=0.00005,  # per observation, not annualized
        transaction_costs=0.001,
        rebalance_every=21,
        eligibility=eligible_at_decisions,
    )
    print(execution.ledger)

Target risky weights sum to one minus ``cash_weight`` after fees. Fees are funded
from actual signed trades, including purchases from initial cash and forced exit
sales. Risk/weight constraints refer to post-fee portfolio weights; turnover is
the sum of absolute risky trades divided by pre-trade wealth. Cash transfers are
not counted a second time. Funding iterates to reconciliation and raises if it
cannot converge; it never silently borrows cash or relaxes a constraint.

With ``allow_universe_changes=True``, ``active_mask`` controls investability within
the registered columns. The optional boolean ``eligibility`` DataFrame applies
additional exclusions and can exclude all assets, unlike AssetPanel's market
coverage mask. Membership changes force a rebalance even between scheduled dates.
Costs and turnover limits still apply. When all assets are excluded, the portfolio
holds cash. Registered assets may leave and re-enter. Admit new names explicitly using
``expanded = fitted.expand_universe(history, characteristics_history)``.
The returned model preserves the fitted regressor and rebuilds exposure state by
replaying expanded history through the current prediction date. Supply unchanged
past returns for existing assets, enough descriptor warmup for new ones, and
expanded positional bounds or groups where applicable. Missing pre-entry returns
remain missing. Use stable feature definitions: replaying arbitrary learned
transformations is not guaranteed to preserve their meaning.

With ``long_only=False``, the ledger accepts signed holdings and preserves short
positions. There are no borrowing fees. Existing transaction costs are optional;
negative cash, collateral, margin and trading availability are outside scope.

An eligibility exit assumes an executable sale at the known decision valuation.
It is not a substitute for modeling trading halts or unpriced delistings. Missing
returns are permitted only for assets with no position. Active assets need known
characteristics; a held asset with an unknown return raises. Risk priors use only
eligible assets and require at least two complete past observations; assets with
insufficient history need explicit covariance or a later eligibility date.

Metadata-dependent priors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both evaluation methods accept ``prior_fit_params`` containing dated Series,
DataFrames or AssetPanels. Values are sliced to precisely the historical return
rows supplied to each prior fit. Missing or duplicate dates raise; undated arrays
are rejected. Configure nested sklearn metadata requests on the prior as usual.
For example, a time-series factor prior receives
``prior_fit_params={"factors": factor_returns}``. Future factor rows may exist in
the supplied table but are never passed to an earlier fit.

``examples/parametric_portfolio_policy/cash_execution_example.py`` combines historical prices,
factor metadata, transaction costs, exits, re-entry and five all-cash periods.
Its eligibility exclusions are synthetic validation scenarios, not claims about
actual historical tradability.


Label-generating optimizers can receive their own dated inputs through
``fit(..., optimizer_fit_params={"factors": factor_returns})``. These are sliced
to each forward label window, entirely inside the supplied training sample.
Configure requests on nested estimators with sklearn metadata routing enabled;
for example ``TimeSeriesFactorModel().set_fit_request(factors=True)`` inside
``InverseVolatility``. Label metadata use the label window; evaluation prior
metadata use only past observations. These two timings intentionally differ.
