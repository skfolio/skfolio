"""Distributionally Robust CVaR Optimization estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np
import sklearn.utils.metadata_routing as skm
import sklearn.utils.validation as skv

import skfolio.typing as skt
from skfolio.measures import RiskMeasure
from skfolio.optimization.convex._base import ConvexOptimization, _scaled
from skfolio.prior import BasePrior, EmpiricalPrior
from skfolio.typing import ArrayLike
from skfolio.utils.tools import _validate_non_negative_real, check_estimator


class DistributionallyRobustCVaR(ConvexOptimization):
    r"""Distributionally Robust CVaR.

    The model maximizes the worst-case value of expected return minus `risk_aversion`
    times CVaR over all distributions in a Wasserstein ball. The ball is centered on the
    joint distribution of asset returns from the fitted prior. Observations have equal
    probability unless the prior provides `sample_weight`.

    Mohajerin Esfahani and Kuhn [1]_ showed how to reformulate the worst-case
    optimization over a Wasserstein ball as a finite convex program. With the piecewise
    linear representation of CVaR by Rockafellar and Uryasev [2]_, the problem is a
    linear program. Adding L2 regularization makes the objective quadratic.

    Parameters
    ----------
    cvar_beta : float, default=0.95
        CVaR (Conditional Value at Risk) confidence level in `[0, 1)`.

    risk_aversion : float, default=1.0
        Non-negative coefficient of CVaR in the utility function. A value of zero
        maximizes the worst-case expected return.

    wasserstein_ball_radius : float, default=0.02
        Maximum Wasserstein distance from the fitted distribution of asset returns.
        A larger radius allows for more uncertainty about this distribution.

    prior_estimator : BasePrior, optional
        :ref:`Prior estimator <prior>`.
        The prior estimator is used to estimate the :class:`~skfolio.prior.ReturnDistribution`
        containing estimates of expected asset returns, covariance matrix,
        returns and Cholesky decomposition of the covariance.
        The default (`None`) is to use :class:`~skfolio.prior.EmpiricalPrior`.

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

    max_short : float, optional
        Maximum short position. The short position is defined as the sum of negative
        weights (in absolute term).
        The default (`None`) means no maximum short position.

    max_long : float, optional
        Maximum long position. The long position is defined as the sum of positive
        weights.
        The default (`None`) means no maximum long position.

    max_budget :  float, optional
        Maximum budget. It is the upper bound of the sum of long and short positions
        (sum of all weights). If provided, you must set `budget=None`.
        The default (`None`) means no maximum budget constraint.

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

    add_objective : Callable[[cp.Variable], cp.Expression], optional
        Add a custom objective to the existing objective expression.
        It must be a function taking the CVXPY weight variable `w` as its first
        positional argument and, optionally, the estimator instance as its second.
        It must return a convex CVXPY expression, evaluated when `fit` is called
        and added to the loss being minimized.

    add_constraints : Callable[[cp.Variable], cp.Expression | list[cp.Expression]], optional
        Add a custom constraint or a list of constraints to the existing constraints.
        It must be a function taking the CVXPY weight variable `w` as its first
        positional argument and, optionally, the estimator instance as its second.
        It must return a CVXPY expression or a list of CVXPY expressions, evaluated
        when `fit` is called.

        For example, to require an effective number of assets of at least 20:

        >>> import cvxpy as cp
        >>> from skfolio.optimization import DistributionallyRobustCVaR
        >>> model = DistributionallyRobustCVaR(
        ...     add_constraints=lambda w: cp.sum_squares(w) <= 1 / 20
        ... )

        The optional second argument gives access to the estimator's attributes,
        including quantities estimated during `fit`. For example, to cap each
        position size in risk units at 20 bps, using the volatilities estimated
        by the prior:

        >>> import numpy as np
        >>> def position_risk_cap(w, model):
        ...     covariance = model.prior_estimator_.return_distribution_.covariance
        ...     vols = np.sqrt(np.diag(covariance))
        ...     return cp.multiply(vols, w) <= 0.002
        >>> model = DistributionallyRobustCVaR(add_constraints=position_risk_cap)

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
        >>> from skfolio.optimization import DistributionallyRobustCVaR
        >>> def geometric_expected_return(w, model):
        ...     dist = model.prior_estimator_.return_distribution_
        ...     return dist.mu @ w - 0.5 * cp.quad_form(w, dist.covariance)
        >>> model = DistributionallyRobustCVaR(
        ...     overwrite_expected_return=geometric_expected_return
        ... )

    solver : str, default="CLARABEL"
        The solver to use. The default is "CLARABEL" which is written in Rust and has
        better numerical stability and performance than ECOS and SCS. Cvxpy will replace
        its default solver "ECOS" by "CLARABEL" in future releases.
        For more details about available solvers, check the CVXPY documentation:
        https://www.cvxpy.org/tutorial/advanced/index.html#choosing-a-solver

    solver_params : dict, optional
        Solver parameters. For example, `solver_params=dict(verbose=True)`.
        The default (`None`) is to use `{"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9}`
        for the solver "CLARABEL" and the CVXPY default otherwise.
        For more details about solver arguments, check the CVXPY documentation:
        https://www.cvxpy.org/tutorial/advanced/index.html#setting-solver-options

    scale_objective : float, optional
        Positive scaling factor for the objective.
        It can be used to improve optimization accuracy in specific cases.
        The default (`None`) is set depending on the problem.

    scale_constraints : float, optional
        Positive scaling factor for the constraints.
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
        and `fallback_chain_` stores each attempt with the associated outcome. See
        :ref:`optimization_fallbacks`.

    previous_weights : float | dict[str, float] | array-like of shape (n_assets, ), optional
        Previous weights of the assets. Previous weights are used to compute the
        portfolio cost and the portfolio turnover.
        For named positions in assets absent from `X`, these calculations assume
        full liquidation.
        If a float is provided, it is applied to each asset.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset previous weight) and the input `X` of the `fit` method must
        be a DataFrame with the assets names in columns.
        The default (`None`) means that the previous weights are zero when computing
        transaction costs.
        Additionally, when `fallback="previous_weights"`, failures will fall back to
        these weights if provided.

    raise_on_failure : bool, default=True
        Controls error handling when fitting fails and no fallback succeeds. If True,
        the estimator raises the final error. If False, the estimator emits a warning
        and sets `weights_` to None, so subsequent calls to `predict` return a
        :class:`~skfolio.portfolio.FailedPortfolio`. During `fit`, `raise_on_failure`
        applies to any fitting error, including errors raised by the prior estimator.
        See :ref:`optimization_failure_handling`.

    transaction_costs : float | dict[str, float] | array-like of shape (n_assets, ), default=0.0
        Transaction costs of the assets. The cost for each asset is proportional to
        the absolute change in its weight.

        .. math:: total\_cost = \sum_{i=1}^{N} c_{i} \times |w_{i} - w\_prev_{i}|

        Here, :math:`c_{i}` is the non-negative transaction cost rate of asset i,
        :math:`w_{i}` its weight and :math:`w\_prev_{i}` its previous weight (defined
        in `previous_weights`). Transaction costs reduce the portfolio's expected
        return and increase CVaR by the same amount.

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

            The periodicity of the transaction costs must match the periodicity of
            the returns `X`. A transaction cost is paid once per rebalancing while a
            position earns its expected return on every period it is held, so the
            one-off cost is converted by dividing it by the expected investment
            duration (e.g. `0.001 / 21` for a 10 bps cost with daily returns and a
            one-month expected holding period).
            See :ref:`Periodicity Convention <periodicity_convention>`.

    management_fees : float | dict[str, float] | array-like of shape (n_assets, ), default=0.0
        Management fees of the assets. The total management fee is the weighted sum
        of the individual fees.

        .. math:: total\_fee = \sum_{i=1}^{N} f_{i} \times w_{i}

        Here, :math:`f_{i}` is the management fee of asset i and :math:`w_{i}` its
        weight. Management fees reduce the portfolio's expected return and increase
        CVaR by the same amount.

        If a float is provided, it is applied to each asset.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset fee) and the input `X` of the `fit` method must be a
        DataFrame with the assets names in columns.
        The default value is `0.0`.

        .. warning::

            The periodicity of the management fees must match the periodicity of
            the returns `X`. Management fees accrue with holding time, so a stated
            annual fee converts directly to the return periodicity (e.g. `0.02 / 252`
            for a 2% annual fee on daily returns).
            See :ref:`Periodicity Convention <periodicity_convention>`.

    l1_coef : float, default=0.0
        L1 regularization coefficient.
        It is used to penalize the objective function by the L1 norm of the weights.

        .. math:: l1\_coef \times \Vert w \Vert_{1} = l1\_coef \times \sum_{i=1}^{N} |w_{i}|

        Increasing this coefficient can reduce the number of non-zero weights
        (cardinality). For a long-only portfolio with a fixed budget, the L1 norm
        equals the budget, so this penalty is constant.
        The default value is `0.0`.

    l2_coef : float, default=0.0
        L2 regularization coefficient.
        It is used to penalize the objective function by the squared L2 norm of the
        weights.

        .. math:: l2\_coef \times \Vert w \Vert_{2}^{2} = l2\_coef \times \sum_{i=1}^{N} w_{i}^2

        It tends to increase robustness (out-of-sample stability).
        The default value is `0.0`.

    Attributes
    ----------
    weights_ : ndarray of shape (n_assets,) or (n_optimizations, n_assets)
        Weights of the assets.

    problem_values_ :  dict[str, float] | list[dict[str, float]] of size n_optimizations
        Expression values retrieved from the CVXPY problem.

    prior_estimator_ : BasePrior
        Fitted `prior_estimator`.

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
    For a complete tutorial on distributionally robust CVaR optimization, see the
    :ref:`distributionally_robust_examples` gallery.

    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.optimization import DistributionallyRobustCVaR
    >>> from skfolio.preprocessing import prices_to_returns
    >>>
    >>> # Use the most recent 252 daily returns
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices).tail(252)
    >>>
    >>> # Distributionally robust CVaR optimization
    >>> model = DistributionallyRobustCVaR(wasserstein_ball_radius=0.01)
    >>> model.fit(X)
    DistributionallyRobustCVaR(wasserstein_ball_radius=0.01)
    >>> print(model.weights_)
    [0.     0.     0.0706 ... 0.0706 0.0706 0.0706]
    >>>
    >>> # In this example, increasing the radius to 0.10 gives the equally weighted
    >>> # portfolio, with 5% in each of the 20 assets.
    >>> model = DistributionallyRobustCVaR(wasserstein_ball_radius=0.10)
    >>> model.fit(X)
    DistributionallyRobustCVaR(wasserstein_ball_radius=0.1)
    >>> print(model.weights_)
    [0.05 0.05 0.05 ... 0.05 0.05 0.05]

    References
    ----------
    .. [1] "Data-driven distributionally robust optimization using the Wasserstein
        metric: performance guarantees and tractable reformulations".
        Mohajerin Esfahani and Kuhn (2018).

    .. [2] "Optimization of conditional value-at-risk".
        Rockafellar and Uryasev (2000).
    """

    def __init__(
        self,
        risk_aversion: float = 1.0,
        cvar_beta: float = 0.95,
        wasserstein_ball_radius: float = 0.02,
        prior_estimator: skt.Estimator[BasePrior] | None = None,
        min_weights: skt.MultiInput | None = 0.0,
        max_weights: skt.MultiInput | None = 1.0,
        budget: float | None = 1,
        min_budget: float | None = None,
        max_budget: float | None = None,
        max_short: float | None = None,
        max_long: float | None = None,
        groups: skt.Groups | None = None,
        linear_constraints: skt.LinearConstraints | None = None,
        left_inequality: skt.Inequality | None = None,
        right_inequality: skt.Inequality | None = None,
        risk_free_rate: float = 0.0,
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
        previous_weights: skt.MultiInput | None = None,
        raise_on_failure: bool = True,
        transaction_costs: skt.MultiInput = 0.0,
        management_fees: skt.MultiInput = 0.0,
        l1_coef: float = 0.0,
        l2_coef: float = 0.0,
    ) -> None:
        super().__init__(
            risk_measure=RiskMeasure.CVAR,
            prior_estimator=prior_estimator,
            min_weights=min_weights,
            max_weights=max_weights,
            budget=budget,
            min_budget=min_budget,
            max_budget=max_budget,
            max_short=max_short,
            max_long=max_long,
            groups=groups,
            linear_constraints=linear_constraints,
            left_inequality=left_inequality,
            right_inequality=right_inequality,
            risk_free_rate=risk_free_rate,
            cvar_beta=cvar_beta,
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
            previous_weights=previous_weights,
            raise_on_failure=raise_on_failure,
            transaction_costs=transaction_costs,
            management_fees=management_fees,
            l1_coef=l1_coef,
            l2_coef=l2_coef,
        )
        self.risk_aversion = risk_aversion
        self.wasserstein_ball_radius = wasserstein_ball_radius

    def fit(
        self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
    ) -> DistributionallyRobustCVaR:
        """Fit the Distributionally Robust CVaR Optimization estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
           Price returns of the assets.

        y : array-like of shape (n_observations, n_factors), optional
            Price returns of factors.
            The default is `None`.

        **fit_params : dict
            Parameters to pass to the underlying estimators.
            Only available if `enable_metadata_routing=True`, which can be
            set by using `sklearn.set_config(enable_metadata_routing=True)`.
            See :ref:`Metadata Routing User Guide <metadata_routing>` for
            more details.

        Returns
        -------
        self : DistributionallyRobustCVaR
           Fitted estimator.
        """
        routed_params = skm.process_routing(self, "fit", **fit_params)

        # `X` is unchanged and only `feature_names_in_` is performed
        _ = skv.validate_data(
            self, X, skip_check_array=True, ensure_all_finite="allow-nan"
        )

        self._validate_params()
        _validate_non_negative_real(self.risk_aversion, "risk_aversion")
        if not 0 <= self.cvar_beta < 1:
            raise ValueError("cvar_beta must be in [0, 1).")

        self.prior_estimator_ = check_estimator(
            self.prior_estimator,
            default=EmpiricalPrior(),
            check_type=BasePrior,
        )
        self.prior_estimator_.fit(X, y, **routed_params.prior_estimator.fit)
        return_distribution = self._prepare_investable_distribution(
            self.prior_estimator_.return_distribution_, slim=True
        )
        # We compute the scenario mean in double precision to avoid accumulating
        # rounding errors with float32 returns.
        returns = np.asarray(return_distribution.returns, dtype=float)
        sample_weight = return_distribution.sample_weight
        n_observations, n_assets = returns.shape

        # set solvers params
        if self.solver == "CLARABEL":
            self._set_solver_params(default={"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9})
        else:
            self._set_solver_params(default=None)

        # set scale
        self._set_scale_objective(default=1)
        self._set_scale_constraints(default=1)

        # Asset returns in the worst-case distribution cannot fall below -100%. Moving
        # observations up to this bound uses part of the transport budget.
        radius = self.wasserstein_ball_radius
        if np.min(returns) < -1:
            projected = np.maximum(returns, -1)
            distance = np.sum(projected - returns, axis=1)
            radius = radius - np.average(distance, weights=sample_weight)
            returns = projected

        # The loss has slope 1 below the CVaR threshold and slope 1 + risk_aversion /
        # (1 - cvar_beta) above it. We divide the Wasserstein multiplier and the tail
        # correction by the tail slope to keep them on the same scale as the weights.
        tail_probability = 1 - self.cvar_beta
        tail_multiplier = self.risk_aversion / tail_probability
        tail_slope = 1 + tail_multiplier
        scale = self._scale_constraints

        w = cp.Variable(n_assets)
        factor = cp.Constant(1)
        scaled_multiplier = cp.Variable()
        multiplier = tail_slope * scaled_multiplier

        # We express the corrections in units of 1 / n_assets to reduce the numerical
        # error that accumulates when summing over many assets.
        correction = cp.Variable(n_assets) / n_assets
        tail_correction = cp.Variable(n_assets) / n_assets
        exposure_difference = cp.Variable(n_assets)
        threshold = cp.Variable()
        excess = cp.Variable(n_observations)

        constraints, _ = self._get_weight_constraints(
            n_assets=n_assets, w=w, factor=factor
        )

        # For a loss slope a and multiplier lambda, the infinity norm constraint in
        # [1, Eq. 27] bounds each correction between max(0, a*w - lambda) and
        # a*w + lambda. The correction is multiplied by the gross return. With
        # nonnegative gross returns the lower bound minimizes every loss. We only need
        # one correction per asset for each piece of the loss.
        constraints += [
            _scaled(scaled_multiplier, scale) >= 0,
            _scaled(correction, scale) >= 0,
            _scaled(correction, scale) >= _scaled(w - multiplier, scale),
            _scaled(tail_correction, scale) >= 0,
            _scaled(tail_correction, scale) >= _scaled(w - scaled_multiplier, scale),
            # For short positions, both upper bounds must be non-negative. The tail
            # slope is at least one, so the tail constraint covers both pieces.
            _scaled(scaled_multiplier, scale) >= _scaled(-w, scale),
        ]

        # We write the maximum of the two losses as the first loss plus the positive
        # part of their difference. For unscaled corrections u and v and the original
        # CVaR threshold tau, the new threshold is tail_multiplier * tau + sum(u - v).
        # A separate variable for the difference in exposures keeps CVXPY from expanding
        # the returns matrix into three copies.
        constraints += [
            _scaled(exposure_difference, scale)
            == _scaled(
                (tail_multiplier / tail_slope) * w
                + correction / tail_slope
                - tail_correction,
                scale,
            ),
            _scaled(excess, scale) >= 0,
            _scaled(-tail_slope * (returns @ exposure_difference) - threshold, scale)
            <= _scaled(excess, scale),
        ]

        # The first loss depends on the mean of the scenarios, which can differ from the
        # expected returns estimated by the prior.
        if sample_weight is None:
            mean_returns = returns.mean(axis=0)
            mean_excess = cp.sum(excess) / n_observations
        else:
            mean_returns = sample_weight @ returns
            mean_excess = sample_weight @ excess
        mean_loss = (
            -mean_returns @ w
            + (mean_returns + self.cvar_beta) @ correction
            + (tail_probability * tail_slope) * cp.sum(tail_correction)
            + tail_probability * threshold
            + mean_excess
        )

        # Costs and fees are the same in every scenario. They reduce expected return
        # and increase CVaR by the same amount, even under the worst-case distribution.
        costs_and_fees, _, _ = self._cvx_costs_and_fees(w, factor)
        worst_case_loss = (
            radius * multiplier + mean_loss + (1 + self.risk_aversion) * costs_and_fees
        )
        regularization = self._cvx_regularization(w=w)
        custom_objective = self._get_custom_objective(w=w)
        constraints += self._get_custom_constraints(w=w)

        objective = cp.Minimize(
            _scaled(
                worst_case_loss + regularization + custom_objective,
                self._scale_objective,
            )
        )

        # problem
        problem = cp.Problem(objective, constraints)

        # results
        self._solve_problem(problem=problem, w=w, factor=factor)

        return self
