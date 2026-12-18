"""Mean Risk Optimization estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# The optimization features are derived
# from Riskfolio-Lib, Copyright (c) 2020-2023, Dany Cajas, Licensed under BSD 3 clause.

from __future__ import annotations

import warnings
from fractions import Fraction
from functools import partial
from typing import Any

import cvxpy as cp
import cvxpy.constraints.constraint as cpc
import numpy as np
import pandas as pd
import sklearn as sk
import sklearn.utils as sku
import sklearn.utils.metadata_routing as skm
import sklearn.utils.validation as skv
from sklearn.frozen import FrozenEstimator

import skfolio.typing as skt
from skfolio.measures import RiskMeasure
from skfolio.optimization.convex._base import (
    ConvexOptimization,
    ObjectiveFunction,
    _get_n_optimizations,
    _scaled,
)
from skfolio.optimization.convex._utils import (
    _DEFAULT_HOMOGENIZATION_FACTOR_BOUND,
    _EXTREME_HOMOGENIZATION_FACTOR_BOUND,
    _RatioBounds,
    _asset_volatility_floors,
    _excess_return_floor,
    _greedy_weights,
    _homogenization_factor_bound_from_volatility,
    _ratio_normalization_target,
    _round_up_to_float,
    _volatility_floor_from_exposures,
)
from skfolio.prior import BasePrior, EmpiricalPrior, ReturnDistribution
from skfolio.typing import ArrayLike, FloatArray
from skfolio.uncertainty_set import (
    BaseCovarianceUncertaintySet,
    BaseMuUncertaintySet,
    CompactCovarianceUncertaintySet,
)
from skfolio.utils.tools import (
    _call_estimator,
    _filter_supported_params,
    _validate_non_negative_real,
    check_estimator,
)

_NON_ANNUALIZED_RISK_MEASURES = [rm for rm in RiskMeasure if not rm.is_annualized]
_SQUARED_RISK_MEASURES = (RiskMeasure.VARIANCE, RiskMeasure.SEMI_VARIANCE)
_POTENTIALLY_NEGATIVE_RISK_MEASURES = (
    RiskMeasure.CVAR,
    RiskMeasure.EVAR,
    RiskMeasure.WORST_REALIZATION,
)
_FITTED_ATTR = "weights_"


class MeanRisk(ConvexOptimization):
    r"""Mean-Risk Optimization estimator.

    The below 4 objective functions can be optimized:

        * Minimize Risk:

        .. math::   \begin{cases}
                    \begin{aligned}
                    &\min_{w} & & risk_{i}(w) \\
                    &\text{s.t.} & & w^T \cdot \mu \ge min\_return \\
                    & & & A \cdot w \ge b \\
                    & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                    \end{aligned}
                    \end{cases}

        * Maximize Expected Return:

        .. math::   \begin{cases}
                    \begin{aligned}
                    &\max_{w} & & w^T \cdot \mu \\
                    &\text{s.t.} & & risk_{i}(w) \le max\_risk_{i} \\
                    & & & A \cdot w \ge b \\
                    & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                    \end{aligned}
                    \end{cases}

        * Maximize Utility:

        .. math::   \begin{cases}
                    \begin{aligned}
                    &\max_{w} & & w^T \cdot \mu - \lambda \times risk_{i}(w)\\
                    &\text{s.t.} & & risk_{i}(w) \le max\_risk_{i} \\
                    & & & w^T \cdot \mu \ge min\_return \\
                    & & & A \cdot w \ge b \\
                    & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                    \end{aligned}
                    \end{cases}

        * Maximize Ratio:

        .. math::   \begin{cases}
                    \begin{aligned}
                    &\max_{w} & & \frac{w^T \cdot \mu - r_{f}}{risk_{i}(w)}\\
                    &\text{s.t.} & & risk_{i}(w) \le max\_risk_{i} \\
                    & & & w^T \cdot \mu \ge min\_return \\
                    & & & A \cdot w \ge b \\
                    & & & risk_{j}(w) \le max\_risk_{j} \quad \forall \; j \ne i
                    \end{aligned}
                    \end{cases}

    With :math:`risk_{i}` a risk measure among:

        * Mean Absolute Deviation
        * First Lower Partial Moment
        * Variance
        * Semi-Variance
        * CVaR (Conditional Value at Risk)
        * EVaR (Entropic Value at Risk)
        * Worst Realization (worst return)
        * CDaR (Conditional Drawdown at Risk)
        * Maximum Drawdown
        * Average Drawdown
        * EDaR (Entropic Drawdown at Risk)
        * Ulcer Index
        * Gini Mean Difference

    Cost, regularization, uncertainty set, and additional constraints can also be added
    to the optimization problem (see the parameters description).

    Risk limits must be finite, non-negative real numbers. A scalar applies to every
    optimization. Arrays of risk limits and minimum returns must have one value per
    optimization.

    The expected asset returns, covariance matrix and returns are estimated from the
    :ref:`prior estimator <prior>`.

    Parameters
    ----------
    objective_function : ObjectiveFunction, default=ObjectiveFunction.MINIMIZE_RISK
        :class:`~skfolio.optimization.ObjectiveFunction` of the optimization.
        Can be any of:

            * MINIMIZE_RISK
            * MAXIMIZE_RETURN
            * MAXIMIZE_UTILITY
            * MAXIMIZE_RATIO

        The default is `ObjectiveFunction.MINIMIZE_RISK`.

    risk_measure : RiskMeasure, default=RiskMeasure.VARIANCE
        :class:`~skfolio.meta.RiskMeasure` of the optimization.
        Can be any of:

            * VARIANCE
            * SEMI_VARIANCE
            * STANDARD_DEVIATION
            * SEMI_DEVIATION
            * MEAN_ABSOLUTE_DEVIATION
            * FIRST_LOWER_PARTIAL_MOMENT
            * CVAR
            * EVAR
            * WORST_REALIZATION
            * CDAR
            * MAX_DRAWDOWN
            * AVERAGE_DRAWDOWN
            * EDAR
            * ULCER_INDEX
            * GINI_MEAN_DIFFERENCE_RATIO

        The default is `RiskMeasure.VARIANCE`.

    risk_aversion : float, default=1.0
        Non-negative risk aversion factor :math:`\lambda` of the utility function.
        Only used for `objective_function=ObjectiveFunction.MAXIMIZE_UTILITY`.

    prior_estimator : BasePrior, optional
        :ref:`Prior estimator <prior>`.
        The prior estimator is used to estimate the :class:`~skfolio.prior.ReturnDistribution`
        containing estimates of expected asset returns, covariance matrix,
        returns and Cholesky decomposition of the covariance.
        The default (`None`) is to use :class:`~skfolio.prior.EmpiricalPrior`.

    efficient_frontier_size : int, optional
        If provided, it represents the number of Pareto-optimal portfolios along the
        efficient frontier to be computed. This parameter can only be used with
        `objective_function = ObjectiveFunction.MINIMIZE_RISK` and scalar values
        for `min_return` and the risk limits.

    min_weights : float | dict[str, float] | array-like of shape (n_assets, ) | None, default=0.0
        Minimum assets weights (weights lower bounds).
        If a float is provided, it is applied to each asset.
        `None` is equivalent to `-np.Inf` (no lower bound).
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset minimum weight) and the input `X` of the `fit` method must
        be a DataFrame with the assets names in columns.
        When using a dictionary, assets values that are not provided are assigned
        a minimum weight of `0.0`.
        The default value is `0.0` (no short selling).

        Example:

           * `min_weights = 0` --> long only portfolio (no short selling).
           * `min_weights = None` --> no lower bound (same as `-np.Inf`).
           * `min_weights = -2` --> each weight must be above -200%.
           * `min_weights = {"SX5E": 0, "SPX": -2}`
           * `min_weights = [0, -2]`

    max_weights : float | dict[str, float] | array-like of shape (n_assets, ) | None, default=1.0
        Maximum assets weights (weights upper bounds).
        If a float is provided, it is applied to each asset.
        `None` is equivalent to `+np.Inf` (no upper bound).
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset maximum weight) and the input `X` of the `fit` method must
        be a DataFrame with the assets names in columns.
        When using a dictionary, assets values that are not provided are assigned
        a minimum weight of `1.0`.
        The default value is `1.0` (each asset is below 100%).

        Example:

           * `max_weights = 0` --> no long position (short only portfolio).
           * `max_weights = None` --> no upper bound.
           * `max_weights = 2` --> each weight must be below 200%.
           * `max_weights = {"SX5E": 1, "SPX": 2}`
           * `max_weights = [1, 2]`

    budget : float | None, default=1.0
        Investment budget. It is the sum of long positions and short positions (sum of
        all weights). `None` means no budget constraints.
        The default value is `1.0` (fully invested portfolio).

        For example:

             * `budget = 1` --> fully invested portfolio.
             * `budget = 0` --> market neutral portfolio.
             * `budget = None` --> no constraints on the sum of weights.

    min_budget : float, optional
        Minimum budget. It is the lower bound of the sum of long and short positions
        (sum of all weights). If provided, you must set `budget=None`.
        The default (`None`) means no minimum budget constraint.

    max_budget :  float, optional
        Maximum budget. It is the upper bound of the sum of long and short positions
        (sum of all weights). If provided, you must set `budget=None`.
        The default (`None`) means no maximum budget constraint.

    max_short : float, optional
        Maximum short position. The short position is defined as the sum of negative
        weights (in absolute term).
        The default (`None`) means no maximum short position.

    max_long : float, optional
        Maximum long position. The long position is defined as the sum of positive
        weights.
        The default (`None`) means no maximum long position.

    cardinality : int, optional
        Specifies the cardinality constraint to limit the number of invested assets
        (non-zero weights). This feature requires a mixed-integer solver. For an
        open-source option, we recommend using SCIP by setting `solver="SCIP"`.
        To install it, use: `pip install cvxpy[SCIP]`. For commercial solvers,
        supported options include MOSEK, GUROBI, or CPLEX.

    group_cardinalities : dict[str, int], optional
        A dictionary specifying cardinality constraints for specific groups of assets.
        The keys represent group names (strings), and the values specify the maximum
        number of assets allowed in each group. You must provide the groups using the
        `groups` parameter. This requires a mixed-integer solver (see `cardinality`
        for more details).

    threshold_long : float | dict[str, float] | array-like of shape (n_assets, ), optional
        Specifies the minimum weight threshold for assets in the portfolio to be
        considered as a long position. Assets with weights below this threshold
        will not be included as part of the portfolio's long positions. This
        constraint can help eliminate insignificant allocations.
        This requires a mixed-integer solver (see `cardinality` for more details).
        It follows the same format as `min_weights` and `max_weights`.

    threshold_short : float | dict[str, float] | array-like of shape (n_assets, ), optional
        Specifies the maximum weight threshold for assets in the portfolio to be
        considered as a short position. Assets with weights above this threshold
        will not be included as part of the portfolio's short positions. This
        constraint can help control the magnitude of short positions.
        This requires a mixed-integer solver (see `cardinality` for more details).
        It follows the same format as `min_weights` and `max_weights`.

    transaction_costs : float | dict[str, float] | array-like of shape (n_assets, ), default=0.0
        Transaction costs of the assets. It is used to add linear transaction costs to
        the optimization problem:

        .. math:: total\_cost = \sum_{i=1}^{N} c_{i} \times |w_{i} - w\_prev_{i}|

        with :math:`c_{i}` the transaction cost of asset i, :math:`w_{i}` its weight
        and :math:`w\_prev_{i}` its previous weight (defined in `previous_weights`).
        The float :math:`total\_cost` is impacting the portfolio expected return in the optimization:

        .. math:: expected\_return = \mu^{T} \cdot w - total\_cost

        with :math:`\mu` the vector of assets' expected returns and :math:`w` the
        vector of assets weights.

        For positions in `previous_weights` whose assets are no longer in the
        investment universe, transaction costs are calculated assuming full
        liquidation. These costs are included in both the optimization and
        `Portfolio.total_cost`. For assets absent from `X`, `transaction_costs`
        must be a single rate applied to all assets or a dictionary keyed by asset name.

        If a float is provided, it is applied to each asset.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset cost) and the input `X` of the `fit` method must be a
        DataFrame with the assets names in columns.
        The default value is `0.0`.

        .. warning::

            Based on the above formula, the periodicity of the transaction costs
            must match the periodicity of :math:`\mu`. For example, if the input
            `X` is composed of **daily** returns, the `transaction_costs` need to be
            expressed as **daily** costs. A transaction cost is paid once per
            rebalancing while a position earns its expected return on every period it
            is held, so the one-off cost is converted by dividing it by the expected
            investment duration (e.g. `0.001 / 21` for a 10 bps cost with daily
            returns and a one-month expected holding period).
            (See :ref:`Periodicity Convention <periodicity_convention>`)

    management_fees : float | dict[str, float] | array-like of shape (n_assets, ), default=0.0
        Management fees of the assets. It is used to add linear management fees to the
        optimization problem:

        .. math:: total\_fee = \sum_{i=1}^{N} f_{i} \times w_{i}

        with :math:`f_{i}` the management fee of asset i and :math:`w_{i}` its weight.
        The float :math:`total\_fee` is impacting the portfolio expected return in the optimization:

        .. math:: expected\_return = \mu^{T} \cdot w - total\_fee

        with :math:`\mu` the vector of assets' expected returns and :math:`w` the vector
        of assets weights.

        If a float is provided, it is applied to each asset.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset fee) and the input `X` of the `fit` method must be a
        DataFrame with the assets names in columns.
        The default value is `0.0`.

        .. warning::

            Based on the above formula, the periodicity of the management fees
            must match the periodicity of :math:`\mu`. For example, if the input
            `X` is composed of **daily** returns, the `management_fees` need to be
            expressed in **daily** fees. Unlike transaction costs, management fees
            accrue with holding time, so a stated annual fee converts directly to the
            return periodicity (e.g. `0.02 / 252` for a 2% annual fee on daily
            returns).

        .. note::

            Another approach is to directly impact the management fees to the input `X`
            in order to express the returns net of fees. However, when estimating the
            :math:`\mu` parameter using for example Shrinkage estimators, this approach
            would mix a deterministic value with an uncertain one leading to unwanted
            bias in the management fees.

    previous_weights : float | dict[str, float] | array-like of shape (n_assets, ), optional
        Previous weights of the assets. Previous weights are used to compute the
        portfolio cost and the portfolio turnover.
        For named positions in assets absent from `X`, these calculations assume
        full liquidation.
        If a float is provided, it is applied to each asset.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset previous weight) and the input `X` of the `fit` method must
        be a DataFrame with the assets names in columns.
        The default (`None`) means no previous weights.
        Additionally, when `fallback="previous_weights"`, failures will fall back to
        these weights if provided.

    target_weights : float | dict[str, float] | array-like of shape (n_assets, ), optional
        Target weights of the assets. When provided, risk measures are computed on the
        deviation from these target weights (w - target_weights) instead of the
        absolute weights. This is useful for tracking error minimization or when
        optimizing around a specific allocation.
        If a float is provided, it is applied to each asset.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset target weight) and the input `X` of the `fit` method must
        be a DataFrame with the assets names in columns.
        When using a dictionary, assets values that are not provided are assigned
        a target weight of `0.0`.
        The default (`None`) means no target weights.

        .. seealso::

            :ref:`Tracking Error Optimization <tracking_error_optimization>`

    l1_coef : float, default=0.0
        L1 regularization coefficient.
        It is used to penalize the objective function by the L1 norm:

        .. math:: l1\_coef \times \Vert w \Vert_{1} = l1\_coef \times \sum_{i=1}^{N} |w_{i}|

        Increasing this coefficient will reduce the number of non-zero weights
        (cardinality). It tends to increase robustness (out-of-sample stability) but
        reduces diversification.
        The default value is `0.0`.

    l2_coef : float, default=0.0
        L2 regularization coefficient.
        It is used to penalize the objective function by the L2 norm:

        .. math:: l2\_coef \times \Vert w \Vert_{2}^{2} = l2\_coef \times \sum_{i=1}^{N} w_{i}^2

        It tends to increase robustness (out-of-sample stability).
        The default value is `0.0`.

    mu_uncertainty_set_estimator : BaseMuUncertaintySet, optional
        :ref:`Mu Uncertainty set estimator <uncertainty_set_estimator>`.
        If provided, the expected asset returns are modelled with a norm-ball
        uncertainty set. It is called worst-case optimization and is a class of robust
        optimization. It reduces the instability that arises from the estimation errors
        of the expected returns.
        The worst-case portfolio expected return is:

        .. math:: w^T \cdot \hat{\mu} - \kappa_{\mu} \lVert L_{\mu}^T \cdot w \rVert_{q}

        with :math:`\kappa` the radius of the uncertainty set (confidence region),
        :math:`L` its linear geometry map and :math:`q` the dual norm. For an
        ellipsoidal set with shape matrix :math:`S`, :math:`L` is a square-root factor
        satisfying :math:`S = L L^T` and :math:`q` is :math:`2`.
        The default (`None`) means that no uncertainty set is used.

    covariance_uncertainty_set_estimator : BaseCovarianceUncertaintySet, optional
        :ref:`Covariance Uncertainty set estimator <uncertainty_set_estimator>`.
        If provided, covariance estimation uncertainty is included in the optimized
        variance. This approach is known as worst-case optimization, a form of robust
        optimization. It reduces sensitivity to covariance estimation errors.
        Covariance uncertainty is applied when `risk_measure=RiskMeasure.VARIANCE` or
        when `max_variance` is set.
        The default (`None`) means that no uncertainty set is used.

    linear_constraints : array-like of shape (n_constraints,), optional
        Linear constraints on portfolio weights or factor exposures.

        Constraint names can reference:

            * Asset names: individual asset weights (e.g. `"SPX"`, `"AAPL"`)
            * Group names: sums of weights in groups defined by `groups`
            * Factor names: portfolio factor exposure (requires factor model prior)
            * Factor families: sum of portfolio exposures to all factors in one family

        Supported equation patterns include:

            * `"name <= value"` or `"name >= value"`
            * `"name == value"`
            * `"a * name1 + b * name2 <= c * name3 + d"`

        For example:

            * `"SPX >= 0.10"` --> SPX weight >= 10%
            * `"SX5E + SPX >= 0.2"` --> sum of SX5E and SPX weights >= 20%
            * `"US == 0.7"` --> sum of weights in US group == 70%
            * `"Equity == 3 * Bond"` --> sum of weights in Equity group == 3x sum of weights in Bond group
            * `"Momentum <= 0.30"` --> portfolio Momentum exposure <= 30%
            * `"style <= 0.50"` --> sum of all style factor exposures (Momentum, Value, Size, etc.) <= 50%

        Factor constraints require a prior estimator (e.g.
        :class:`~skfolio.prior.TimeSeriesFactorModel`,
        :class:`~skfolio.prior.CharacteristicsFactorModel`)
        that provides `loading_matrix`, `factor_names` and optionally `factor_families`
        in its :class:`~skfolio.prior.FactorModel`.

        Asset, group, factor, and factor family names must be unique.

    groups : dict[str, list[str]] or array-like of shape (n_groups, n_assets), optional
        The assets groups referenced in `linear_constraints`.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset groups) and the input `X` of the `fit` method must be a
        DataFrame with the assets names in columns.

        For example:

            * `groups = {"SX5E": ["Equity", "Europe"], "SPX": ["Equity", "US"], "TLT": ["Bond", "US"]}`
            * `groups = [["Equity", "Equity", "Bond"], ["Europe", "US", "US"]]`

    left_inequality : array-like of shape (n_constraints, n_assets), optional
        Left inequality matrix :math:`A` of the linear
        constraint :math:`A \cdot w \leq b`.

    right_inequality : array-like of shape (n_constraints, ), optional
        Right inequality vector :math:`b` of the linear
        constraint :math:`A \cdot w \leq b`.

    risk_free_rate : float, default=0.0
        Risk-free rate, expressed in the same frequency as the returns `X` (for
        example, :math:`0.04 / 252` for a 4% annual rate with daily returns).
        The default value is `0.0`.

    max_tracking_error : float, optional
        Upper bound constraint on the tracking error.
        The tracking error is defined as the RMSE (root-mean-square error) of the
        portfolio returns compared to target returns. If `max_tracking_error` is
        provided, the target returns `y` must be provided in the `fit` method.

        .. seealso::

            :ref:`Tracking Error Optimization <tracking_error_optimization>`

    max_turnover : float, optional
        Upper bound on each investable asset's absolute weight change from
        `previous_weights`. For positions outside the investment universe,
        transaction costs and the predicted portfolio's `turnover` are calculated
        assuming full liquidation, without applying this limit. Transaction costs
        can also be used to control turnover.

    max_mean_absolute_deviation : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Mean Absolute Deviation.

    max_first_lower_partial_moment : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the First Lower Partial Moment.

    max_variance : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Variance. With covariance uncertainty, the limit
        applies to worst-case variance.

    max_standard_deviation : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Standard deviation. This limit uses the fitted
        covariance even when a covariance uncertainty set is configured.

    max_semi_variance : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Semi-Variance (Second Lower Partial Moment or
        Downside Variance).

    max_semi_deviation : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Semi-Standard deviation.

    max_worst_realization : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Worst Realization (Worst Return).

    max_cvar : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the CVaR (Conditional Value-at-Risk or Expected
        Shortfall).

    max_evar : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the EVaR (Entropic Value at Risk).

    max_max_drawdown : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Maximum Drawdown.

    max_average_drawdown : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Average Drawdown.

    max_cdar : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the CDaR (Conditional Drawdown at Risk).

    max_edar : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the EDaR (Entropic Drawdown at Risk).

    max_ulcer_index : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Ulcer Index.

    max_gini_mean_difference : float | array-like of shape (n_optimization), optional
        Upper bound constraint on the Gini Mean Difference.

    min_return : float | array-like of shape (n_optimization), optional
        Lower bound constraint on the expected return.

    min_acceptable_return : float, optional
        The minimum acceptable return used to distinguish "downside" and "upside"
        returns for the computation of lower partial moments:

            * First Lower Partial Moment
            * Semi-Variance
            * Semi-Deviation

        It is also used as the target return for Mean Absolute Deviation.
        The default (`None`) is to use the mean.

    cvar_beta : float, default=0.95
        CVaR (Conditional Value at Risk) confidence level in [0, 1].
        At 1, CVaR equals the largest loss with positive sample weight.

    evar_beta : float, default=0.95
        EVaR (Entropic Value at Risk) confidence level in [0, 1].
        At 1, EVaR equals the largest loss with positive sample weight.

    cdar_beta : float, default=0.95
        CDaR (Conditional Drawdown at Risk) confidence level in [0, 1].
        At 1, CDaR equals the largest drawdown magnitude with positive sample weight.

    edar_beta : float, default=0.95
        EDaR (Entropic Drawdown at Risk) confidence level in [0, 1].
        At 1, EDaR equals the largest drawdown magnitude with positive sample weight.

    add_objective : Callable[[cp.Variable], cp.Expression], optional
        Add a custom objective to the existing objective expression.
        It is a function that must take as argument the weights `w` and returns a
        CVXPY expression.

    add_constraints : Callable[[cp.Variable], cp.Constraint | list[cp.Constraint]], optional
        Add custom constraints on the asset weights. During `fit`, the function takes
        the CVXPY weight variable `w` as its first positional argument and, optionally,
        the estimator instance as its second. It must return a CVXPY constraint or
        a list of constraints.
        See :ref:`Custom Constraints <custom_portfolio_constraints>`.

        For example, to require an effective number of assets of at least 20:

        >>> import cvxpy as cp
        >>> from skfolio.optimization import MeanRisk
        >>> model = MeanRisk(add_constraints=lambda w: cp.sum_squares(w) <= 1 / 20)

        The optional second argument gives access to the estimator's attributes,
        including quantities estimated during `fit`. For example, to cap each
        position size in risk units at 20 bps, using the volatilities estimated
        by the prior:

        >>> import numpy as np
        >>> def position_risk_cap(w, model):
        ...     covariance = model.prior_estimator_.return_distribution_.covariance
        ...     vols = np.sqrt(np.diag(covariance))
        ...     return cp.multiply(vols, w) <= 0.002
        >>> model = MeanRisk(add_constraints=position_risk_cap)

    overwrite_expected_return : Callable[[cp.Variable], cp.Expression], optional
        Overwrite the expected return :math:`\mu \cdot w` with a custom CVXPY
        expression. It must be a function taking the CVXPY weight variable `w` as
        its first positional argument and, optionally, the estimator instance as
        its second. It must return a concave CVXPY expression, evaluated when
        `fit` is called. The custom expression replaces the expected return in the
        objective function and in the constraints where the expected return is
        used.

        For example, to adjust the expected return for volatility drag,
        approximating the portfolio geometric mean return:

        >>> import cvxpy as cp
        >>> from skfolio.optimization import MeanRisk
        >>> def geometric_expected_return(w, model):
        ...     dist = model.prior_estimator_.return_distribution_
        ...     return dist.mu @ w - 0.5 * cp.quad_form(w, dist.covariance)
        >>> model = MeanRisk(overwrite_expected_return=geometric_expected_return)

    solver : str, default="CLARABEL"
        The solver to use. The default is "CLARABEL" which is written in Rust and has
        better numerical stability and performance than ECOS and SCS. Cvxpy will replace
        its default solver "ECOS" by "CLARABEL" in future releases.
        For more details about available solvers, check the CVXPY documentation:
        https://www.cvxpy.org/tutorial/advanced/index.html#choosing-a-solver

    solver_params : dict, optional
        Solver parameters. For example, `solver_params=dict(verbose=True)`.
        The default (`None`) is use `{"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9}`
        for "CLARABEL", `{"numerics/feastol": 1e-8, "limits/gap": 1e-8}` for SCIP
        and the solver default otherwise.
        For more details about solver arguments, check the CVXPY documentation:
        https://www.cvxpy.org/tutorial/solvers

    scale_objective : float, optional
        Positive scaling factor for the objective.
        It can be used to improve optimization accuracy in specific cases.
        The default (`None`) is set depending on the problem.

    scale_constraints : float, optional
        Positive scaling factor for the built-in constraints.
        It can be used to improve optimization accuracy in specific cases.
        The default (`None`) is set depending on the problem.

    save_problem : bool, default=False
        If this is set to True, the CVXPY Problem is saved in `problem_`.
        The default is `False`.

    portfolio_params : dict, optional
        Portfolio parameters forwarded to the resulting `Portfolio` in `predict`.
        If not provided and if available on the estimator, the following
        attributes are propagated to the portfolio by default: `name`,
        `transaction_costs`, `management_fees`, `previous_weights` and `risk_free_rate`.

    fallback : BaseOptimization | "previous_weights" | list[BaseOptimization | "previous_weights"], optional
        Fallback estimator or a list of estimators to try, in order, when the primary
        optimization raises during `fit`. Alternatively, use `"previous_weights"` (alone
        or in a list) to fall back to the estimator's `previous_weights`. When a
        fallback succeeds, its fitted `weights_` are copied back to the primary
        estimator so that `fit` still returns the original instance. For traceability,
        `fallback_` stores the successful estimator (or the string `"previous_weights"`)
        and `fallback_chain_` stores each attempt with the associated outcome. With
        `partial_fit`, only None or `"previous_weights"` is supported because fallback
        estimators have not accumulated the primary model's online history. See
        :ref:`optimization_fallbacks`.

    raise_on_failure : bool, default=True
        Controls error handling when fitting fails and no fallback succeeds. If True,
        the estimator raises the final error. If False, the estimator emits a warning
        and sets `weights_` to None, so subsequent calls to `predict` return a
        :class:`~skfolio.portfolio.FailedPortfolio`. During `fit`, `raise_on_failure`
        applies to any fitting error, including errors raised by the prior estimator.
        During `partial_fit`, `raise_on_failure` applies only to optimization failures
        after learning completes. Input validation failures and errors from the prior or
        other learning estimators are always raised. See
        :ref:`optimization_failure_handling` for batch recovery and
        :ref:`online_failure_handling` for online continuation and restart rules. When
        computing multiple portfolios, setting `raise_on_failure=False` preserves
        successful allocations and records each failure separately. See
        :ref:`optimization_multiple_results`.

    Attributes
    ----------
    weights_ : ndarray of shape (n_assets,) or (n_optimizations, n_assets)
        Weights of the assets.

    problem_values_ : dict[str, float] | list[dict[str, float]] of size n_optimizations
        Expression values reported after solving the CVXPY problem, including
        `"expected_return"`, `"risk"` and `"objective"`. `"risk"` is computed from the
        fitted model and the final weights. For worst-case variance modeled as a
        semidefinite program, `"risk"` is the solver's upper bound.

    prior_estimator_ : BasePrior
        Fitted `prior_estimator`.

    mu_uncertainty_set_estimator_ : BaseMuUncertaintySet
        Fitted `mu_uncertainty_set_estimator` if provided.

    covariance_uncertainty_set_estimator_ : BaseCovarianceUncertaintySet
        Fitted `covariance_uncertainty_set_estimator` if provided.

    problem_: cvxpy.Problem
        CVXPY problem used for the optimization. Only when `save_problem` is set to
        `True`.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of assets seen during `fit`. Defined only when `X`
        has assets names that are all strings.

    fallback_ : BaseOptimization | "previous_weights" | None
        The fallback estimator instance, or the string `"previous_weights"`, that
        produced the final result. `None` if no fallback was used.

    fallback_chain_ : list[tuple[str, str]] | None
        Sequence describing the optimization fallback attempts. Each element is a
        pair `(estimator_repr, outcome)` where `estimator_repr` is the string
        representation of the primary estimator or a fallback (e.g. `"EqualWeighted()"`,
        `"previous_weights"`), and `outcome` is `"success"` if that step produced
        a valid solution, otherwise the stringified error message. For successful
        fits without any fallback, this is `None`.

    error_ : str | list[str | None] | None
        For a single portfolio, this is the recorded error message, or None after a
        successful allocation or fallback. For multiple portfolios, it is a list with
        one entry per row of `weights_`, containing an error message for each failed
        portfolio and None for each successful portfolio.

    Notes
    -----
    All estimators should specify all parameters as explicit keyword arguments in
    `__init__` (no `*args` or `**kwargs`), following scikit-learn conventions.

    Examples
    --------
    For complete tutorials on mean-risk optimization, see the
    :ref:`mean_risk_examples` gallery.

    >>> from skfolio import RiskMeasure
    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.optimization import MeanRisk, ObjectiveFunction
    >>> from skfolio.preprocessing import prices_to_returns
    >>>
    >>> # Load historical prices and convert them to returns
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices)
    >>>
    >>> # Minimum variance optimization
    >>> model = MeanRisk(risk_measure=RiskMeasure.VARIANCE)
    >>> model.fit(X)
    MeanRisk()
    >>> print(model.weights_)
    [0.026  0.     0.     ... 0.0097 0.1157 0.0892]
    >>>
    >>> # Maximum Sharpe Ratio optimization
    >>> model = MeanRisk(
    ...     objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
    ...     risk_measure=RiskMeasure.STANDARD_DEVIATION,
    ... )
    >>> model.fit(X)
    MeanRisk(objective_function=MAXIMIZE_RATIO, risk_measure=Standard Deviation)
    >>> print(model.weights_)
    [0.1014 0.0009 0.     ... 0.2149 0.0006 0.    ]
    >>>
    >>> # Minimum CVaR optimization with weight and linear constraints
    >>> model = MeanRisk(
    ...     risk_measure=RiskMeasure.CVAR,
    ...     max_weights=0.20,
    ...     linear_constraints=["AMD <= 0.10", "BAC + JPM >= 0.15"],
    ... )
    >>> model.fit(X)
    MeanRisk(linear_constraints=['AMD <= 0.10', 'BAC + JPM >= 0.15'],
             max_weights=0.2, risk_measure=CVaR)
    >>> print(model.weights_)
    [0.0112 0.     0.0147 ... 0.     0.1103 0.0834]
    >>>
    >>> # Compute portfolios along the mean-variance efficient frontier
    >>> model = MeanRisk(
    ...     risk_measure=RiskMeasure.VARIANCE,
    ...     efficient_frontier_size=10,
    ... )
    >>> model.fit(X)
    MeanRisk(efficient_frontier_size=10)
    >>> print(model.weights_.shape)
    (10, 20)
    >>> population = model.predict(X)

    References
    ----------
    .. [1] "Portfolio Optimization: Theory and Application", Chapter 7, 10, 13 and 14,
        Daniel P. Palomar (2025)
    """

    def __init__(
        self,
        objective_function: ObjectiveFunction = ObjectiveFunction.MINIMIZE_RISK,
        risk_measure: RiskMeasure = RiskMeasure.VARIANCE,
        risk_aversion: float = 1.0,
        efficient_frontier_size: int | None = None,
        prior_estimator: skt.Estimator[BasePrior] | None = None,
        min_weights: skt.MultiInput | None = 0.0,
        max_weights: skt.MultiInput | None = 1.0,
        budget: float | None = 1.0,
        min_budget: float | None = None,
        max_budget: float | None = None,
        max_short: float | None = None,
        max_long: float | None = None,
        cardinality: int | None = None,
        group_cardinalities: dict[str, int] | None = None,
        threshold_long: skt.MultiInput | None = None,
        threshold_short: skt.MultiInput | None = None,
        transaction_costs: skt.MultiInput = 0.0,
        management_fees: skt.MultiInput = 0.0,
        previous_weights: skt.MultiInput | None = None,
        target_weights: skt.MultiInput | None = None,
        groups: skt.Groups | None = None,
        linear_constraints: skt.LinearConstraints | None = None,
        left_inequality: skt.Inequality | None = None,
        right_inequality: skt.Inequality | None = None,
        l1_coef: float = 0.0,
        l2_coef: float = 0.0,
        mu_uncertainty_set_estimator: skt.Estimator[BaseMuUncertaintySet] | None = None,
        covariance_uncertainty_set_estimator: (
            skt.Estimator[BaseCovarianceUncertaintySet] | None
        ) = None,
        risk_free_rate: float = 0.0,
        min_return: skt.Target | None = None,
        max_tracking_error: skt.Target | None = None,
        max_turnover: skt.Target | None = None,
        max_mean_absolute_deviation: skt.Target | None = None,
        max_first_lower_partial_moment: skt.Target | None = None,
        max_variance: skt.Target | None = None,
        max_standard_deviation: skt.Target | None = None,
        max_semi_variance: skt.Target | None = None,
        max_semi_deviation: skt.Target | None = None,
        max_worst_realization: skt.Target | None = None,
        max_cvar: skt.Target | None = None,
        max_evar: skt.Target | None = None,
        max_max_drawdown: skt.Target | None = None,
        max_average_drawdown: skt.Target | None = None,
        max_cdar: skt.Target | None = None,
        max_edar: skt.Target | None = None,
        max_ulcer_index: skt.Target | None = None,
        max_gini_mean_difference: skt.Target | None = None,
        min_acceptable_return: float | None = None,
        cvar_beta: float = 0.95,
        evar_beta: float = 0.95,
        cdar_beta: float = 0.95,
        edar_beta: float = 0.95,
        solver: str = "CLARABEL",
        solver_params: dict | None = None,
        scale_objective: float | None = None,
        scale_constraints: float | None = None,
        save_problem: bool = False,
        add_objective: skt.ExpressionFunction | None = None,
        add_constraints: skt.ConstraintFunction | None = None,
        overwrite_expected_return: skt.ExpressionFunction | None = None,
        portfolio_params: dict | None = None,
        fallback: skt.Fallback = None,
        raise_on_failure: bool = True,
    ) -> None:
        super().__init__(
            risk_measure=risk_measure,
            prior_estimator=prior_estimator,
            mu_uncertainty_set_estimator=mu_uncertainty_set_estimator,
            covariance_uncertainty_set_estimator=covariance_uncertainty_set_estimator,
            min_weights=min_weights,
            max_weights=max_weights,
            budget=budget,
            min_budget=min_budget,
            max_budget=max_budget,
            max_short=max_short,
            max_long=max_long,
            cardinality=cardinality,
            group_cardinalities=group_cardinalities,
            threshold_long=threshold_long,
            threshold_short=threshold_short,
            transaction_costs=transaction_costs,
            management_fees=management_fees,
            previous_weights=previous_weights,
            target_weights=target_weights,
            groups=groups,
            linear_constraints=linear_constraints,
            left_inequality=left_inequality,
            right_inequality=right_inequality,
            l1_coef=l1_coef,
            l2_coef=l2_coef,
            risk_free_rate=risk_free_rate,
            min_acceptable_return=min_acceptable_return,
            cvar_beta=cvar_beta,
            evar_beta=evar_beta,
            cdar_beta=cdar_beta,
            edar_beta=edar_beta,
            solver=solver,
            solver_params=solver_params,
            scale_objective=scale_objective,
            scale_constraints=scale_constraints,
            save_problem=save_problem,
            add_objective=add_objective,
            add_constraints=add_constraints,
            overwrite_expected_return=overwrite_expected_return,
            portfolio_params=portfolio_params,
            fallback=fallback,
            raise_on_failure=raise_on_failure,
        )
        self.objective_function = objective_function
        self.risk_aversion = risk_aversion
        self.efficient_frontier_size = efficient_frontier_size
        self.min_return = min_return
        self.max_tracking_error = max_tracking_error
        self.max_turnover = max_turnover
        self.max_mean_absolute_deviation = max_mean_absolute_deviation
        self.max_first_lower_partial_moment = max_first_lower_partial_moment
        self.max_variance = max_variance
        self.max_standard_deviation = max_standard_deviation
        self.max_semi_variance = max_semi_variance
        self.max_semi_deviation = max_semi_deviation
        self.max_worst_realization = max_worst_realization
        self.max_cvar = max_cvar
        self.max_evar = max_evar
        self.max_max_drawdown = max_max_drawdown
        self.max_average_drawdown = max_average_drawdown
        self.max_cdar = max_cdar
        self.max_edar = max_edar
        self.max_ulcer_index = max_ulcer_index
        self.max_gini_mean_difference = max_gini_mean_difference

    def fit(
        self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
    ) -> MeanRisk:
        """Fit the Mean-Risk Optimization estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
           Price returns of the assets.

        y : array-like of shape (n_observations, n_targets), optional
            Price returns of factors or a target benchmark.
            The default is `None`.

        **fit_params : dict
            Parameters to pass to the underlying estimators.
            Only available if `enable_metadata_routing=True`, which can be
            set by using `sklearn.set_config(enable_metadata_routing=True)`.
            See :ref:`Metadata Routing User Guide <metadata_routing>` for
            more details.

        Returns
        -------
        self : MeanRisk
           Fitted estimator.
        """
        self._reset()
        return self._fit(X, y, method="fit", **fit_params)

    def partial_fit(
        self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
    ) -> MeanRisk:
        """Incrementally fit the Mean-Risk Optimization estimator.

        This method allows for streaming/online updates. The prior estimator and any
        configured uncertainty set estimators must implement `partial_fit` (e.g.,
        priors using exponentially weighted moments or online factor models).

        The optimization problem is solved fresh on each call using the updated
        moments from the prior estimator.

        Each call receives only new observations. See :ref:`Updates and Failure
        Handling <online_failure_handling>` for continuation and restart rules.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
           Price returns of the assets.

        y : array-like of shape (n_observations, n_targets), optional
            Price returns of factors or a target benchmark.
            The default is `None`.

        **fit_params : dict
            Parameters to pass to the underlying estimators.
            Only available if `enable_metadata_routing=True`, which can be
            set by using `sklearn.set_config(enable_metadata_routing=True)`.
            See :ref:`Metadata Routing User Guide <metadata_routing>` for
            more details.

        Returns
        -------
        self : MeanRisk
           Fitted estimator.
        """
        return self._fit(X, y, method="partial_fit", **fit_params)

    def get_metadata_routing(self) -> skm.MetadataRouter:
        """Get metadata routing for this estimator.

        Extends the parent routing: metadata passed to `fit` and `partial_fit` is also
        routed to the matching method of `mu_uncertainty_set_estimator` and
        `covariance_uncertainty_set_estimator`.

        Returns
        -------
        routing : MetadataRouter
            Metadata routing configuration.
        """
        router = (
            super()
            .get_metadata_routing()
            .add(
                mu_uncertainty_set_estimator=self.mu_uncertainty_set_estimator,
                method_mapping=skm.MethodMapping()
                .add(caller="fit", callee="fit")
                .add(caller="partial_fit", callee="partial_fit"),
            )
            .add(
                covariance_uncertainty_set_estimator=self.covariance_uncertainty_set_estimator,
                method_mapping=skm.MethodMapping()
                .add(caller="fit", callee="fit")
                .add(caller="partial_fit", callee="partial_fit"),
            )
        )
        return router

    def _fit(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        method: str = "fit",
        **fit_params: Any,
    ) -> MeanRisk:
        """Core fitting logic shared by fit and partial_fit.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
           Price returns of the assets.

        y : array-like of shape (n_observations, n_targets), optional
            Price returns of factors or a target benchmark.
            The default is `None`.

        method : str, default="fit"
            Either "fit" or "partial_fit".

        **fit_params : dict
            Parameters to pass to the underlying estimators.

        Returns
        -------
        self : MeanRisk
           Fitted estimator.
        """
        routed_params = skm.process_routing(self, method, **fit_params)

        first_call = not hasattr(self, _FITTED_ATTR)
        # We validate risk limits and array lengths before updating the prior.
        risk_limits = self._get_risk_limits()

        # `X` is unchanged and only `feature_names_in_` is performed
        _ = skv.validate_data(
            self,
            X,
            skip_check_array=True,
            reset=first_call,
            ensure_all_finite="allow-nan",
        )

        if first_call:
            self._validate_params(method=method)
            self._initialize()

        if method == "partial_fit":
            self._validate_partial_fit_fallback()

        # Fit or partial_fit the prior estimator
        _call_estimator(
            self.prior_estimator_,
            method,
            X,
            y,
            routed_params=routed_params.prior_estimator,
        )
        return_distribution = self._prepare_investable_distribution(
            self.prior_estimator_.return_distribution_, slim=True
        )

        _, n_assets = return_distribution.returns.shape

        # set solvers params
        match self.solver:
            case "CLARABEL":
                self._set_solver_params(
                    default={"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9}
                )
            case "SCIP":
                self._set_solver_params(
                    default={"numerics/feastol": 1e-8, "limits/gap": 1e-8}
                )
            case _:
                self._set_solver_params(default=None)

        # set scales and check measure
        self._set_scales()
        scale = self._scale_constraints

        # Init weight variable and constraints
        w = cp.Variable(n_assets)
        constraints = []

        if self.objective_function == ObjectiveFunction.MAXIMIZE_RATIO:
            factor = cp.Variable()
        else:
            factor = cp.Constant(1)

        # Mu uncertainty set
        if self.mu_uncertainty_set_estimator_ is None:
            mu_uncertainty_set = cp.Constant(0)
        else:
            _call_estimator(
                self.mu_uncertainty_set_estimator_,
                method,
                X,
                y,
                routed_params=routed_params.mu_uncertainty_set_estimator,
                extra_params=_filter_supported_params(
                    self.mu_uncertainty_set_estimator_,
                    method,
                    return_distribution=return_distribution,
                ),
            )
            mu_uncertainty_set = self._cvx_mu_uncertainty_set(
                mu_uncertainty_set=self.mu_uncertainty_set_estimator_.uncertainty_set_,
                w=w,
            )

        # Expected returns
        gross_return, return_coefficients = self._cvx_expected_return(
            return_distribution, w
        )
        costs_and_fees, management_fees, liquidation_cost = self._cvx_costs_and_fees(
            w, factor
        )
        expected_return = gross_return - costs_and_fees - mu_uncertainty_set

        # With long-only weights, the weighted sum cannot exceed the budget times the
        # largest asset coefficient after fees.
        if (
            self.objective_function == ObjectiveFunction.MAXIMIZE_RATIO
            and return_coefficients is not None
            and self.budget is not None
            and self.budget >= 0
            and np.isscalar(self.min_weights)
            and self.min_weights >= 0  # ty: ignore[unsupported-operator]
            and (
                self.budget * np.max(return_coefficients - management_fees)
                - liquidation_cost
            )
            <= self.risk_free_rate
        ):
            raise ValueError(
                "MAXIMIZE_RATIO requires positive excess return. "
                f"With budget={self.budget:g}, no long-only portfolio can exceed "
                f"risk_free_rate={self.risk_free_rate:.4%}. "
                "Use the same frequency for 'risk_free_rate' and the input returns."
            )

        # Regularization
        regularization = self._cvx_regularization(w=w)

        # Tracking error
        if self.max_tracking_error is not None:
            if y is None:
                raise ValueError(
                    "If `max_tracking_error` is provided, `y` must also be provided"
                )
            if isinstance(y, pd.DataFrame):
                if y.shape[1] > 1:
                    raise ValueError(
                        "If `max_tracking_error` is provided, `y` must be a"
                        " 1d-array, a single-column DataFrame or a Series"
                    )
                y = y[y.columns[0]]
            _, y = skv.validate_data(self, X, y)
            tracking_error = self._tracking_error(
                return_distribution=return_distribution, w=w, y=y, factor=factor
            )
            constraints += [
                _scaled(tracking_error, scale)
                <= _scaled(self.max_tracking_error * factor, scale)
            ]

        # Turnover
        if self.max_turnover is not None:
            turnover = self._turnover(w, factor)
            constraints += [
                _scaled(turnover, scale) <= _scaled(self.max_turnover * factor, scale)
            ]

        # risk and risk constraints
        risk, risk_constraints, risk_parameters_values, reported_risk = (
            self._build_risk(
                risk_limits=risk_limits,
                X=X,
                y=y,
                method=method,
                routed_params=routed_params,
                return_distribution=return_distribution,
                w=w,
                factor=factor,
            )
        )
        frontier_returns = None
        if self.efficient_frontier_size is not None:
            frontier_returns = self._efficient_frontier_returns(X, y)

        # Custom Boolean variables may require a bound even without cardinality or
        # threshold constraints.
        custom_objective = self._get_custom_objective(w=w)
        custom_constraints, boolean_products = self._get_custom_constraints(
            w=w, factor=factor, other_expressions=(custom_objective, gross_return)
        )

        # weight constraints
        weight_constraints, ratio_bounds = self._get_weight_constraints(
            n_assets=n_assets,
            w=w,
            factor=factor,
            return_distribution=return_distribution,
            boolean_products=boolean_products,
        )

        constraints += weight_constraints
        parameters_values = []
        if ratio_bounds is not None:
            ratio_bounds.factor_bound_values = self._homogenization_factor_bounds(
                ratio_bounds=ratio_bounds,
                expected_return=expected_return,
                return_coefficients=return_coefficients,
                management_fees=management_fees,
                liquidation_cost=liquidation_cost,
                return_distribution=return_distribution,
                risk_limits=risk_limits,
            )

        # min_return constraint
        bounded_return = self._cvx_bounded_return(
            return_distribution=return_distribution,
            w=w,
            expected_return=expected_return,
            costs_and_fees=costs_and_fees,
        )
        for min_return in (frontier_returns, self.min_return):
            if min_return is not None:
                parameter = cp.Parameter()
                constraints += [
                    _scaled(bounded_return, scale) >= _scaled(parameter * factor, scale)
                ]
                parameters_values.append((parameter, min_return))

        constraints += risk_constraints
        constraints += custom_constraints
        parameters_values += risk_parameters_values

        objective, objective_constraints = self._build_objective(
            return_distribution=return_distribution,
            expected_return=expected_return,
            risk=risk,  # ty: ignore[invalid-argument-type]
            regularization=regularization,
            custom_objective=custom_objective,
            factor=factor,
        )
        constraints += objective_constraints

        # problem
        problem = cp.Problem(objective, constraints)

        # results
        reporting_expressions = {
            "expected_return": expected_return / factor,
            "risk": reported_risk,
            "mu_uncertainty_set": mu_uncertainty_set / factor,
            "regularization": regularization / factor,
            "factor": factor,
        }
        # Online recovery starts after learning. Batch errors reach the outer
        # fit wrapper, which runs fallback once with the original inputs.
        with self._handle_optimization_errors(
            X, y, method=method, enabled=method == "partial_fit"
        ):
            self._solve_problem(
                problem=problem,
                w=w,
                factor=factor,
                parameters_values=parameters_values,
                reporting_expressions=reporting_expressions,  # ty: ignore[invalid-argument-type]
                ratio_bounds=ratio_bounds,
            )

        return self

    def _cvx_bounded_return(
        self,
        return_distribution: ReturnDistribution,
        w: cp.Variable,
        expected_return: cp.Expression,
        costs_and_fees: cp.Expression,
    ) -> cp.Expression:
        """Return the expression bounded below by `min_return`.

        Parameters
        ----------
        return_distribution : ReturnDistribution
            Asset return distribution.

        w : cvxpy Variable of shape (n_assets,)
            Scaled asset weights.

        expected_return : cvxpy Expression
            Expected return used in the objective, net of costs, fees and the mu
            uncertainty set.

        costs_and_fees : cvxpy Expression
            Transaction costs and management fees.

        Returns
        -------
        expression : cvxpy Expression
            Expected return expression in optimization units.
        """
        return expected_return

    def _set_scales(self) -> None:
        """Set numerical scales for the objective and constraints."""
        if self.objective_function == ObjectiveFunction.MAXIMIZE_RATIO:
            if self.overwrite_expected_return is not None:
                if self.risk_measure == RiskMeasure.VARIANCE:
                    warnings.warn(
                        "When selecting 'MAXIMIZE_RATIO' with 'VARIANCE', the "
                        "optimization will return the maximum Sharpe Ratio portfolio. "
                        "This is because the mean/variance ratio is not a "
                        "1-homogeneous function, unlike the mean/std. To suppress this"
                        "warning, replace 'VARIANCE' by 'STANDARD_DEVIATION'",
                        stacklevel=3,
                    )

                elif self.risk_measure == RiskMeasure.SEMI_VARIANCE:
                    warnings.warn(
                        "When selecting 'MAXIMIZE_RATIO' with 'SEMI_VARIANCE', the "
                        "optimization will return the maximum Sortino Ratio portfolio. "
                        "This is because the mean/semi-variance ratio is not a "
                        "1-homogeneous function, unlike the mean/semi-std ratio. To "
                        "suppress this warning, replace 'SEMI_VARIANCE' by "
                        "'SEMI_DEVIATION'",
                        stacklevel=3,
                    )

            self._set_scale_objective(default=1)
            self._set_scale_constraints(default=1)
        else:
            match self.risk_measure:
                case (
                    RiskMeasure.MEAN_ABSOLUTE_DEVIATION
                    | RiskMeasure.FIRST_LOWER_PARTIAL_MOMENT
                    | RiskMeasure.CVAR
                    | RiskMeasure.WORST_REALIZATION
                    | RiskMeasure.AVERAGE_DRAWDOWN
                    | RiskMeasure.MAX_DRAWDOWN
                    | RiskMeasure.CDAR
                    | RiskMeasure.ULCER_INDEX
                ):
                    self._set_scale_objective(default=1e-1)
                    self._set_scale_constraints(default=1e2)

                case RiskMeasure.EVAR:
                    self._set_scale_objective(default=1)
                    self._set_scale_constraints(default=1e-2)

                case RiskMeasure.EDAR:
                    self._set_scale_objective(default=1)
                    self._set_scale_constraints(default=1e2)

                case _:
                    self._set_scale_objective(default=1)
                    self._set_scale_constraints(default=1)

    def _efficient_frontier_returns(
        self, X: ArrayLike, y: ArrayLike | None
    ) -> FloatArray:
        """Compute target returns from the minimum-risk and maximum-return portfolios."""
        model: MeanRisk = sk.clone(self)
        model.set_params(
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=None,
            # The outer fit handles endpoint failures with the original metadata.
            fallback=None,
            raise_on_failure=True,
        )
        for name in (
            "prior_estimator",
            "mu_uncertainty_set_estimator",
            "covariance_uncertainty_set_estimator",
        ):
            estimator = getattr(self, f"{name}_")
            if estimator is not None and not isinstance(estimator, FrozenEstimator):
                model.set_params(**{name: FrozenEstimator(estimator)})

        model.fit(X, y)
        min_return = model.problem_values_["expected_return"]  # ty: ignore[invalid-argument-type, not-subscriptable]
        model.set_params(objective_function=ObjectiveFunction.MAXIMIZE_RETURN)
        model.fit(X, y)
        max_return = model.problem_values_["expected_return"]  # ty: ignore[invalid-argument-type, not-subscriptable]
        if max_return <= 0:
            raise ValueError(
                "Unable to compute the Efficient Frontier with only negative"
                " expected returns"
            )
        lower_return = np.clip(min_return, 0.0, max_return)
        # Some solvers can fail when the first target equals the minimum-risk
        # portfolio's return. We start 1% into the range to avoid that endpoint.
        return np.linspace(  # ty: ignore[no-matching-overload]
            lower_return + 0.01 * (max_return - lower_return),
            max_return,
            num=self.efficient_frontier_size,
        )

    def _get_risk_limits(self) -> dict[RiskMeasure, FloatArray]:
        """Return the risk limits set by the user.

        Returns
        -------
        limits : dict[RiskMeasure, ndarray]
            A scalar limit or an array of limits for each requested measure.

        Raises
        ------
        ValueError
            If a risk limit is not a finite, non-negative real number or a nonempty
            one-dimensional array of such numbers, or if arrays of risk limits and
            minimum returns have different lengths.
        """
        limits = {}
        for measure in _NON_ANNUALIZED_RISK_MEASURES:
            name = f"max_{measure.value}"
            limit = getattr(self, name)
            if limit is None:
                continue

            message = f"`{name}` must contain finite, non-negative real values."

            try:
                values = skv.check_array(
                    limit,
                    dtype=float,
                    ensure_2d=False,
                    ensure_min_samples=0,
                    ensure_all_finite=False,
                )
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(message) from error

            if values.size == 0:
                raise ValueError(
                    "Parameter arrays must be nonempty and have the same length. "
                    f"`{name}` is empty."
                )

            if values.ndim > 1:
                raise ValueError(f"`{name}` must be a scalar or a 1D array.")

            # Solver limits must be finite even when sklearn is configured
            # to assume that input data are finite.
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(message)

            limits[measure] = values

        parameter_values = list(limits.values())

        if self.min_return is not None:
            parameter_values.append(np.asarray(self.min_return))

        if self.efficient_frontier_size is not None and any(
            values.ndim > 0 for values in parameter_values
        ):
            raise ValueError(
                "`efficient_frontier_size` requires scalar values for `min_return` "
                "and all risk limits."
            )
        _get_n_optimizations(parameter_values)

        return limits

    def _build_risk(
        self,
        risk_limits: dict[RiskMeasure, FloatArray],
        X: ArrayLike,
        y: ArrayLike | None,
        method: str,
        routed_params: sku.Bunch,
        return_distribution: ReturnDistribution,
        w: cp.Variable,
        factor: skt.Factor,
    ) -> tuple[
        cp.Expression | None,
        list[cpc.Constraint],
        skt.ParametersValues,
        cp.Expression | None,
    ]:
        """Build the selected risk expression and configured risk limits.

        Fit or update the covariance uncertainty estimator using `method`
        (`fit` or `partial_fit`) when required.

        Parameters
        ----------
        risk_limits : dict[RiskMeasure, ndarray]
            Limits on the final portfolio. An array gives one limit per optimization.

        X : array-like of shape (n_observations, n_features)
            Asset returns passed to the covariance uncertainty estimator.

        y : array-like or None
            Auxiliary data passed to the covariance uncertainty estimator.

        method : {"fit", "partial_fit"}
            Method used to update the covariance uncertainty estimator.

        routed_params : sklearn.utils.Bunch
            Routed metadata for the covariance uncertainty estimator.

        return_distribution : ReturnDistribution
            Fitted return distribution for the investable assets.

        w : cvxpy Variable of shape (n_assets,)
            Portfolio weights in optimization units, before division by `factor`.

        factor : cvxpy Variable | cvxpy Constant
            Scalar homogenization factor used to normalize weights and reported risk.
            Equal to one for objectives other than ratio maximization.

        Returns
        -------
        risk : cvxpy Expression or None
            Selected risk expression in optimization units. None if no supported
            risk measure is selected.
        constraints : list[cvxpy Constraint]
            Constraints for the selected risk and all requested risk limits.
        parameters_values : list[tuple[cvxpy Parameter, float | ndarray]]
            Each solver parameter and its scalar or array of values.
        reported_risk : cvxpy Expression or None
            Selected risk in reporting units, normalized by `factor` and adjusted
            for target weights when configured. None if `risk` is None.
        """
        risk = None
        reported_risk = None
        constraints = []
        parameters_values = []

        scale = self._scale_constraints
        is_ratio = self.objective_function == ObjectiveFunction.MAXIMIZE_RATIO

        for measure in _NON_ANNUALIZED_RISK_MEASURES:
            risk_limit = risk_limits.get(measure)

            if self.risk_measure != measure and risk_limit is None:
                continue

            uncertainty_set = None
            if (
                measure == RiskMeasure.VARIANCE
                and self.covariance_uncertainty_set_estimator_ is not None
            ):
                _call_estimator(
                    self.covariance_uncertainty_set_estimator_,
                    method,
                    X,
                    y,
                    routed_params=routed_params.covariance_uncertainty_set_estimator,
                    extra_params=_filter_supported_params(
                        self.covariance_uncertainty_set_estimator_,
                        method,
                        return_distribution=return_distribution,
                    ),
                )
                uncertainty_set = (
                    self.covariance_uncertainty_set_estimator_.uncertainty_set_
                )

            if uncertainty_set is None:
                risk_func = getattr(self, f"_{measure.value}_risk")
            else:
                risk_func = partial(
                    self._worst_case_variance_risk,
                    covariance_uncertainty_set=uncertainty_set,
                )
            is_squared_risk = measure in _SQUARED_RISK_MEASURES
            compact_uncertainty_set = (
                uncertainty_set
                if isinstance(uncertainty_set, CompactCovarianceUncertaintySet)
                else None
            )
            is_lifted_ratio = (
                is_ratio
                and uncertainty_set is not None
                and compact_uncertainty_set is None
            )
            objective_risk = None
            if risk_limit is not None:
                if is_ratio and is_squared_risk and not is_lifted_ratio:
                    # In ratio optimization, variance and semi-variance scale
                    # quadratically with the weights. Expressing their limits through
                    # standard deviation and semi-deviation makes both sides scale
                    # linearly.
                    risk_limit = np.sqrt(risk_limit)
                    if measure == RiskMeasure.VARIANCE:
                        limit_risk, risk_constraints = self._standard_deviation_risk(
                            return_distribution,
                            w,
                            factor,
                            covariance_uncertainty_set=compact_uncertainty_set,
                        )
                        if self.risk_measure == measure:
                            # The cap and objective share the same standard deviation.
                            objective_risk = cp.square(limit_risk)
                    else:
                        limit_risk, risk_constraints = self._semi_deviation_risk(
                            return_distribution, w, factor
                        )
                else:
                    limit_risk, risk_constraints = risk_func(
                        return_distribution, w, factor
                    )
                    # Lifted worst-case variance is 1-homogeneous in (w, factor),
                    # matching risk <= limit * factor, so it cannot be reused as
                    # the 2-homogeneous ratio objective.
                    if not is_lifted_ratio:
                        objective_risk = limit_risk

                constraints += risk_constraints
                parameter = cp.Parameter(nonneg=True)
                constraints += [
                    _scaled(limit_risk, scale) <= _scaled(parameter * factor, scale)
                ]
                parameters_values.append((parameter, risk_limit))

            if self.risk_measure == measure:
                if objective_risk is None:
                    if is_lifted_ratio:
                        # The ratio objective needs 2-homogeneity in w, so we use
                        # lifted_factor=1 while keeping factor for active weights.
                        objective_risk, risk_constraints = risk_func(
                            return_distribution,
                            w,
                            factor,
                            lifted_factor=cp.Constant(1),
                        )
                    else:
                        objective_risk, risk_constraints = risk_func(
                            return_distribution, w, factor
                        )
                    constraints += risk_constraints
                risk = objective_risk
                reported_risk = self._cvx_reported_risk(
                    risk,
                    return_distribution,
                    w,
                    factor,
                    covariance_uncertainty_set=uncertainty_set,
                )

        # We add each constraint only once, even when several risk measures share it.
        constraints = list(dict.fromkeys(constraints))
        return risk, constraints, parameters_values, reported_risk

    def _build_objective(
        self,
        return_distribution: ReturnDistribution,
        expected_return: cp.Expression,
        risk: cp.Expression,
        regularization: cp.Expression,
        custom_objective: cp.Expression,
        factor: skt.Factor,
    ) -> tuple[cp.Minimize | cp.Maximize, list[cpc.Constraint]]:
        """Return the configured CVXPY objective and its supporting constraints.

        The constraint list is empty unless maximizing a ratio.
        """
        scale = self._scale_objective
        regularization = _scaled(regularization, scale)
        custom_objective = _scaled(custom_objective, scale)
        constraints = []
        match self.objective_function:
            case ObjectiveFunction.MAXIMIZE_RETURN:
                objective = cp.Maximize(
                    _scaled(expected_return, scale) - regularization + custom_objective
                )
            case ObjectiveFunction.MINIMIZE_RISK:
                objective = cp.Minimize(
                    _scaled(risk, scale) + regularization + custom_objective
                )
            case ObjectiveFunction.MAXIMIZE_UTILITY:
                objective = cp.Maximize(
                    _scaled(expected_return, scale)
                    - _scaled(self.risk_aversion * risk, scale)
                    - regularization
                    + custom_objective
                )
            case ObjectiveFunction.MAXIMIZE_RATIO:
                constraint_scale = self._scale_constraints
                excess_return = _scaled(expected_return, constraint_scale) - _scaled(
                    cp.Constant(self.risk_free_rate) * factor, constraint_scale
                )
                normalization_target = _scaled(
                    cp.Constant(_ratio_normalization_target(return_distribution.mu)),
                    constraint_scale,
                )

                if expected_return.is_affine():
                    # Charnes-Cooper's variable transformation for Fractional
                    # Programming problem Max(f1/f2) with f1 affine and f2
                    # 1-homogeneous (homogeneous technique)
                    constraints.append(excess_return == normalization_target)
                else:
                    # Schaible's generalization of Charnes-Cooper's variable
                    # transformation for Fractional Programming problem Max(f1/f2)
                    # with f1 concave instead of affine and f2 1-homogeneous.
                    # (homogeneous technique)
                    # Schaible, "Parameter-free Convex Equivalent and Dual Programs of
                    # Fractional Programming Problems".
                    # The normalization requires a feasible portfolio with f1 > 0.
                    # In _fit, we raise a ValueError when the long-only return bound
                    # rules out positive excess return.
                    constraints.append(excess_return >= normalization_target)
                objective = cp.Minimize(
                    _scaled(risk, scale) + regularization + custom_objective
                )
            case _:
                raise ValueError(
                    f"objective_function {self.objective_function} is not valid"
                )

        return objective, constraints

    def _homogenization_factor_bounds(
        self,
        ratio_bounds: _RatioBounds,
        expected_return: cp.Expression,
        return_coefficients: FloatArray | None,
        management_fees: float | FloatArray,
        liquidation_cost: float,
        return_distribution: ReturnDistribution,
        risk_limits: dict[RiskMeasure, FloatArray],
    ) -> FloatArray:
        """Return the upper bound on the homogenization factor for each optimization.

        The minimum return constraint or the weight limits and budget can give a
        lower bound on excess return after costs and fees. If this bound is positive,
        dividing the normalization target by it bounds the homogenization factor needed
        to meet that target.

        For variance and standard deviation, the minimum objective value cannot
        exceed that of any portfolio satisfying all constraints. A lower bound
        on portfolio volatility then limits how large the homogenization factor
        needs to be at the optimum.

        For custom Boolean constraints, the default bound can be checked after
        solving by comparing the objective with a lower bound for larger factors.
        An infinite value means no factor bound could be derived before solving.
        """
        transaction_costs = None
        previous_weights = 0.0
        if not expected_return.is_affine():
            # With transaction costs or mean uncertainty, scaled excess return
            # can exceed the target.
            # Reducing the factor and the scaled weights proportionally preserves
            # the portfolio, but can increase the objective when risk is negative.
            if self.add_objective is not None or return_coefficients is None:
                return np.asarray(np.inf)
            if self.risk_measure in _POTENTIALLY_NEGATIVE_RISK_MEASURES:
                if not ratio_bounds.boolean_products:
                    return np.asarray(np.inf)
                # If the bounded optimum is non-negative, any better solution above the
                # bound would still improve it after rescaling.
                ratio_bounds.requires_non_negative_objective = True
            if self.mu_uncertainty_set_estimator is not None:
                # The asset means alone cannot bound the worst-case expected
                # return, but the minimum return constraint still applies.
                return_coefficients = None
            else:
                transaction_costs = np.broadcast_to(
                    self._clean_transaction_costs(len(return_coefficients)),
                    return_coefficients.shape,
                )

        risk_free_rate = Fraction(float(self.risk_free_rate))
        normalization_target = Fraction(
            float(_ratio_normalization_target(return_distribution.mu))
        )
        volatility_limits = np.minimum(
            risk_limits.get(RiskMeasure.STANDARD_DEVIATION, np.inf),
            np.sqrt(risk_limits.get(RiskMeasure.VARIANCE, np.inf)),
        )
        min_return = self.risk_free_rate if self.min_return is None else self.min_return
        min_returns, volatility_limits = np.broadcast_arrays(
            np.asarray(min_return, dtype=float), volatility_limits
        )
        needs_previous_weights = (
            self.max_turnover is not None or transaction_costs is not None
        )
        min_weights = ratio_bounds.min_weights
        max_weights = ratio_bounds.max_weights
        if needs_previous_weights:
            previous_weights = self._clean_previous_weights(
                n_assets=len(return_distribution.mu)
            )
        if self.max_turnover is not None:
            # Turnover limits each weight individually. We round outwards so
            # both bounds include every weight allowed by the solver.
            min_weights = np.maximum(
                min_weights,
                np.nextafter(previous_weights - self.max_turnover, -np.inf),
            )
            max_weights = np.minimum(
                max_weights,
                np.nextafter(previous_weights + self.max_turnover, np.inf),
            )

        asset_volatility_floors = None
        excess_return_floor = Fraction()
        floors_by_limit = {}
        if return_coefficients is not None:
            compute_floor = partial(
                _excess_return_floor,
                return_coefficients=return_coefficients,
                management_fees=management_fees,
                risk_free_rate=risk_free_rate,
                liquidation_cost=Fraction(float(liquidation_cost)),
                min_weights=min_weights,
                budget=self.budget,
                min_budget=self.min_budget,
                max_budget=self.max_budget,
                cardinality=ratio_bounds.cardinality,
                threshold_long=ratio_bounds.threshold_long,
                transaction_costs=transaction_costs,
                previous_weights=previous_weights,
            )
            excess_return_floor = compute_floor(max_weights=max_weights)
            # The smallest return target applies to every optimization in the sweep.
            if self.min_return is not None:
                lowest_target = min_returns.min()
                if np.isfinite(lowest_target):
                    excess_return_floor = max(
                        excess_return_floor,
                        Fraction(float(lowest_target)) - risk_free_rate,
                    )

            if (
                excess_return_floor * _DEFAULT_HOMOGENIZATION_FACTOR_BOUND
                < normalization_target
                and np.any(np.isfinite(volatility_limits))
                and self.target_weights is None
                and self.covariance_uncertainty_set_estimator is None
                and np.all(min_weights >= 0)
            ):
                asset_volatility_floors = _asset_volatility_floors(return_distribution)
                # Each weight times its volatility floor must be within the
                # portfolio volatility limit. A zero floor leaves the weight free.
                for limit in np.unique(volatility_limits):
                    weight_limits = np.divide(
                        limit,
                        asset_volatility_floors,
                        out=np.full(asset_volatility_floors.shape, np.inf),
                        where=asset_volatility_floors > 0,
                    )
                    adjusted_max_weights = np.minimum(
                        max_weights, np.nextafter(weight_limits, np.inf)
                    )
                    if np.any(adjusted_max_weights < max_weights):
                        floors_by_limit[limit] = max(
                            excess_return_floor,
                            compute_floor(max_weights=adjusted_max_weights),
                        )

        # A minimum return above the risk-free rate bounds the factor even for a
        # custom affine return, since the ratio normalization uses the same expression.
        bounds = np.full(min_returns.shape, np.inf)
        for index, value in np.ndenumerate(min_returns):
            if not np.isfinite(value):
                continue

            floor = floors_by_limit.get(volatility_limits[index], excess_return_floor)
            excess_return = max(floor, Fraction(float(value)) - risk_free_rate)
            if excess_return > 0:
                bounds[index] = _round_up_to_float(normalization_target / excess_return)

        # We try to tighten the bound using volatility when the bound from
        # excess return is missing or exceeds the default.
        needs_comparison = np.isfinite(min_returns) & (
            bounds > _DEFAULT_HOMOGENIZATION_FACTOR_BOUND
        )
        # The volatility bound only applies to nominal portfolio risk.
        covariance_risks = {RiskMeasure.STANDARD_DEVIATION, RiskMeasure.VARIANCE}
        if (
            not np.any(needs_comparison)
            or self.risk_measure not in covariance_risks
            or self.covariance_uncertainty_set_estimator is not None
            or self.target_weights is not None
            or self.add_objective is not None
        ):
            return bounds

        if ratio_bounds.boolean_products:
            if not np.any(bounds >= _EXTREME_HOMOGENIZATION_FACTOR_BOUND):
                return bounds

            # Positive excess return requires the portfolio to cover the risk-free
            # rate and costs. The tangent to trading costs at zero weights gives a
            # linear lower bound, even when the previous portfolio has short positions.
            if return_coefficients is not None:
                coefficients = return_coefficients - management_fees
                offset = self.risk_free_rate + liquidation_cost
                if transaction_costs is not None:
                    offset += float(transaction_costs @ np.abs(previous_weights))
                    coefficients += transaction_costs * np.sign(previous_weights)
                ratio_bounds.required_exposures.append((coefficients, offset))

            ratio_bounds.risk_degree = (
                2 if self.risk_measure == RiskMeasure.VARIANCE else 1
            )
            ratio_bounds.objective_lower_bound = self._ratio_objective_lower_bound(
                ratio_bounds, return_distribution, min_weights, max_weights
            )
            return bounds

        # We can only tighten the bound if we can verify all portfolio constraints.
        if (
            return_coefficients is None
            or any(measure not in covariance_risks for measure in risk_limits)
            or self.budget is None
            or self.budget <= 0
            or np.any(ratio_bounds.min_weights < 0)
            or (self.max_long is not None and self.budget > self.max_long)
            or self.max_tracking_error is not None
            or self.linear_constraints is not None
            or self.left_inequality is not None
            or self.add_constraints is not None
        ):
            return bounds

        budget = Fraction(float(self.budget))
        weights = _greedy_weights(
            ratio_bounds=ratio_bounds,
            budget=budget,
            returns_after_fees=return_coefficients - management_fees,
            transaction_costs=transaction_costs,
            previous_weights=previous_weights,
            max_turnover=self.max_turnover,
        )
        if weights is None:
            return bounds

        management_fees = np.broadcast_to(management_fees, weights.shape)
        net_return = -Fraction(float(liquidation_cost))
        for i in np.flatnonzero(weights):
            asset_return = Fraction(float(return_coefficients[i]))
            management_fee = Fraction(float(management_fees[i]))
            net_return += Fraction(weights[i]) * (asset_return - management_fee)

        if needs_previous_weights:
            previous_weights, max_turnover = np.broadcast_arrays(
                previous_weights,
                np.inf if self.max_turnover is None else self.max_turnover,
            )
            # We also pay for selling assets whose new weight is zero.
            for i in np.flatnonzero(weights != previous_weights):
                trade = abs(Fraction(weights[i]) - Fraction(float(previous_weights[i])))
                if trade > float(max_turnover[i]):
                    return bounds
                if transaction_costs is not None:
                    net_return -= Fraction(float(transaction_costs[i])) * trade

        if net_return <= risk_free_rate:
            return bounds

        eligible_indices = [
            index
            for index, value in np.ndenumerate(min_returns)
            if needs_comparison[index] and net_return >= float(value)
        ]
        if not eligible_indices:
            return bounds

        homogenization_factor = normalization_target / (net_return - risk_free_rate)
        result = _homogenization_factor_bound_from_volatility(
            return_distribution=return_distribution,
            weights=weights,
            homogenization_factor=homogenization_factor,
            budget=budget,
            l2_coef=self.l2_coef,
            asset_volatility_floors=asset_volatility_floors,
        )

        if result is None:
            return bounds

        objective_bound, volatility_upper = result
        for index in eligible_indices:
            # A tighter risk limit can rule out these weights for part of a sweep.
            if volatility_upper > float(volatility_limits[index]):
                continue
            if np.isinf(bounds[index]):
                # When the default bound already covers the optimum, we keep it
                # to avoid rescaling the position constraints.
                bounds[index] = max(
                    _DEFAULT_HOMOGENIZATION_FACTOR_BOUND, objective_bound
                )
            else:
                bounds[index] = min(bounds[index], objective_bound)

        return bounds

    def _ratio_objective_lower_bound(
        self,
        ratio_bounds: _RatioBounds,
        return_distribution: ReturnDistribution,
        min_weights: float | FloatArray,
        max_weights: float | FloatArray,
    ) -> float:
        """Bound the ratio objective for factors above the default upper bound.

        If the solver finds a smaller objective value, no portfolio requiring
        a larger homogenization factor can improve on the solution.

        Parameters
        ----------
        ratio_bounds : _RatioBounds
            Asset weight bounds and required exposures.

        return_distribution : ReturnDistribution
            Asset return distribution.

        min_weights : float | ndarray of shape (n_assets,)
            Minimum asset weights after applying the turnover constraint.

        max_weights : float | ndarray of shape (n_assets,)
            Maximum asset weights after applying the turnover constraint.

        Returns
        -------
        lower_bound : float
            Lower bound on the objective, or zero if inconclusive.
        """
        n_assets = len(return_distribution.mu)
        min_budget = self.min_budget if self.budget is None else self.budget
        max_budget = self.max_budget if self.budget is None else self.budget
        min_net_exposure = max(0.0, min_budget or 0.0, -(max_budget or 0.0))
        exposures = ratio_bounds.required_exposures.copy()
        if min_net_exposure:
            exposures.append((np.ones(n_assets), min_net_exposure))

        # Even with a zero budget, weight or turnover constraints can require long or
        # short positions. For the weights v closest to zero, every feasible portfolio w
        # satisfies v @ w >= v @ v.
        min_weights = np.broadcast_to(min_weights, n_assets)
        max_weights = np.broadcast_to(max_weights, n_assets)
        required_weights = np.clip(np.zeros(n_assets), min_weights, max_weights)
        min_exposure = float(required_weights @ required_weights)
        exposures.append((required_weights, min_exposure))

        # Gross exposure is the sum of long and short exposure, while the budget is
        # their difference.
        max_long = min(self.max_long or np.inf, np.maximum(max_weights, 0).sum())
        max_short = min(self.max_short or np.inf, np.maximum(-min_weights, 0).sum())
        max_gross = max_long + max_short
        if min_budget is not None:
            max_gross = min(max_gross, 2 * max_long - min_budget)
        if max_budget is not None:
            max_gross = min(max_gross, 2 * max_short + max_budget)
        root = return_distribution.covariance_sqrt
        floor = _volatility_floor_from_exposures(root, exposures, max_gross)

        if (
            ratio_bounds.threshold_short is not None
            and ratio_bounds.threshold_long is not None
            and self.overwrite_expected_return is None
            and self.risk_free_rate >= 0
        ):
            # Positive excess return requires at least one position. For a lower
            # triangular L, the last nonzero weight w[i] contributes L[i, i] * w[i]
            # to L.T @ w without any offset from other positions.
            diagonal = root.diagonal
            if (
                diagonal is None
                and root.components[-1].shape == (n_assets, n_assets)
                and not np.any(np.triu(root.components[-1], k=1))
            ):
                diagonal = np.diag(root.components[-1])
            if diagonal is not None:
                threshold = np.minimum(
                    ratio_bounds.threshold_long, -ratio_bounds.threshold_short
                )
                floor = max(floor, float(np.min(threshold * np.abs(diagonal))))

        # The transformed objective minimizes t * volatility or its square.
        # Non-negative regularization can only increase the objective.
        scaled_floor = _DEFAULT_HOMOGENIZATION_FACTOR_BOUND * floor
        return scaled_floor**ratio_bounds.risk_degree

    def _validate_params(self, method: str = "fit") -> None:
        """Validate the input parameters."""
        super()._validate_params()
        if not isinstance(self.objective_function, ObjectiveFunction):
            raise TypeError("objective_function must be of type `ObjectiveFunction`")

        if self.objective_function == ObjectiveFunction.MAXIMIZE_UTILITY:
            _validate_non_negative_real(self.risk_aversion, "risk_aversion")

        if self.covariance_uncertainty_set_estimator is not None:
            covariance_risk_requested = (
                self.risk_measure == RiskMeasure.VARIANCE
                or self.max_variance is not None
            )
            if not covariance_risk_requested:
                raise ValueError(
                    "`covariance_uncertainty_set_estimator` requires "
                    "`risk_measure=RiskMeasure.VARIANCE` or a `max_variance` "
                    "constraint."
                )

        if self.efficient_frontier_size is not None:
            if self.efficient_frontier_size <= 1:
                raise ValueError(
                    "`efficient_frontier_size` must be strictly greater than one"
                )
            if self.objective_function != ObjectiveFunction.MINIMIZE_RISK:
                raise ValueError(
                    "`efficient_frontier_size` must be used only with "
                    "`objective_function = ObjectiveFunction.MINIMIZE_RISK`"
                )

        if method == "partial_fit":
            if self.efficient_frontier_size is not None:
                raise ValueError(
                    "`efficient_frontier_size` is not supported with `partial_fit`."
                )

    def _initialize(self) -> None:
        """Validate and clone the prior and uncertainty set sub-estimators."""
        self.prior_estimator_ = check_estimator(
            self.prior_estimator,
            default=EmpiricalPrior(),
            check_type=BasePrior,
        )

        self.mu_uncertainty_set_estimator_ = check_estimator(
            self.mu_uncertainty_set_estimator,
            default=None,
            check_type=BaseMuUncertaintySet,
        )

        self.covariance_uncertainty_set_estimator_ = check_estimator(
            self.covariance_uncertainty_set_estimator,
            default=None,
            check_type=BaseCovarianceUncertaintySet,
        )

    def _reset(self) -> None:
        """Reset fitted state."""
        if hasattr(self, _FITTED_ATTR):
            delattr(self, _FITTED_ATTR)
