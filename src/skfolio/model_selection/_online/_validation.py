"""Online model validation module."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

import datetime as dt
import numbers
from collections.abc import Generator, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import sklearn as sk
import sklearn.base as skb
import sklearn.utils as sku
import sklearn.utils.parallel as skp
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import _num_samples

import skfolio.typing as skt
from skfolio.measures import BaseMeasure, RatioMeasure
from skfolio.metrics._scorer import _BaseScorer, _EstimatorScorer
from skfolio.model_selection._validation import (
    _apply_entry_rebalancing_params,
    _get_ending_weights,
    _get_last_step,
    _is_portfolio_optimization_estimator,
    _propagate_previous_weights,
    _resolve_evaluation_portfolio_params,
    _route_params,
    _sync_measure_params_to_portfolios,
    _validate_entry_rebalancing_params,
    _validate_estimator_input,
)
from skfolio.model_selection._walk_forward import WalkForward
from skfolio.population import Population
from skfolio.portfolio import FailedPortfolio, MultiPeriodPortfolio
from skfolio.portfolio._base import _normalize_annualization_factor_alias
from skfolio.typing import ArrayLike, FloatArray
from skfolio.utils.tools import fit_single_estimator

if TYPE_CHECKING:
    from skfolio.optimization._base import BaseOptimization

__all__ = ["online_predict", "online_score"]


def online_predict(
    estimator: BaseOptimization | Sequence[tuple[str, BaseOptimization]],
    X: ArrayLike,
    y: ArrayLike | None = None,
    warmup_size: int = 252,
    test_size: int = 1,
    freq: str | pd.offsets.BaseOffset | None = None,
    freq_offset: pd.offsets.BaseOffset | dt.timedelta | None = None,
    previous: bool = False,
    purged_size: int = 0,
    reduce_test: bool = False,
    params: dict | None = None,
    portfolio_params: dict | None = None,
    entry_rebalancing_params: dict | None = None,
    *,
    n_jobs: int | None = None,
    verbose: int = 0,
    pre_dispatch: int | str = "2*n_jobs",
) -> MultiPeriodPortfolio | Population:
    r"""Generate out-of-sample portfolios using online learning.

    Walks forward through the data, updating the estimator incrementally via
    `partial_fit` and predicting on each subsequent test window. Unlike
    :func:`~skfolio.model_selection.cross_val_predict`, which clones the estimator for
    each fold, this function maintains a single stateful estimator that accumulates
    knowledge over time.

    The algorithm:

    1. Clone the estimator to ensure a clean, unfitted starting state.
    2. Initialize the estimator on the first `warmup_size` observations via `partial_fit`.
    3. At each step, predict on the test window, then update the model with the newly
       observed data via `partial_fit`.

    If the estimator declares `needs_previous_weights=True`, portfolio weights are
    automatically propagated from one step to the next.

    When a collection of `(name, estimator)` pairs is provided, all estimators are
    evaluated on the same windows and their portfolios are returned together in a
    :class:`~skfolio.population.Population`.

    Parameters
    ----------
    estimator : BaseOptimization | sequence of (str, BaseOptimization)
        Portfolio optimization estimator. It must implement `partial_fit`.
        Pipelines are not supported. To evaluate several estimators, pass a collection
        of `(name, estimator)` pairs with unique string names.

    X : array-like of shape (n_observations, n_assets)
        Price returns of the assets. Must be a DataFrame with a `DatetimeIndex` when
        `freq` is provided.

    y : array-like of shape (n_observations, n_targets), optional
        Target data to pass to `partial_fit`.

    warmup_size : int, default=252
        Number of initial observations (or periods when `freq` is set) used for the
        first `partial_fit` call. No predictions are made during warmup.

    test_size : int, default=1
        Length of each test set.
        If `freq` is `None` (default), it represents the number of observations.
        Otherwise, it represents the number of periods defined by `freq`. Controls the
        rebalancing frequency.

    freq : str | pandas.offsets.BaseOffset, optional
        If provided, it must be a frequency string or a pandas DateOffset, and `X` must
        be a DataFrame with an index of type `DatetimeIndex`. In that case,
        `warmup_size` and `test_size` represent the number of periods defined by `freq`
        instead of the number of observations.

    freq_offset : pandas.offsets.BaseOffset | datetime.timedelta, optional
        Only used if `freq` is provided. Offsets `freq` by a pandas DateOffset or a
        datetime timedelta offset.

    previous : bool, default=False
        Only used if `freq` is provided. If set to `True`, and if the period start or
        period end is not in the `DatetimeIndex`, the previous observation is used;
        otherwise, the next observation is used.

    purged_size : int, default=0
        The number of observations to exclude from the end of each training window
        before the test window. Use `purged_size >= 1` when execution is delayed
        relative to observation.

    reduce_test : bool, default=False
        If set to `True`, the last test window is returned even if it is partial,
        otherwise it is ignored.

    params : dict, optional
        Parameters to pass to the underlying estimator's `partial_fit` through metadata
        routing.

    portfolio_params : dict, optional
        Portfolio parameters for the evaluation.

        Parameters shared by :class:`~skfolio.portfolio.Portfolio` and
        :class:`~skfolio.portfolio.MultiPeriodPortfolio` (`compounded`,
        `risk_free_rate`, `annualization_factor`, `fitness_measures` and the risk
        measure parameters) are applied to the returned `MultiPeriodPortfolio` and to
        each `Portfolio` it contains. A value passed here takes precedence over the
        optimizer's `portfolio_params`. When omitted here, it is inherited from the
        optimizer's `portfolio_params`. When omitted from both, `risk_free_rate` falls
        back to the optimizer's `risk_free_rate` parameter when it has one. These
        parameters only affect how the portfolios are measured, not the optimization.

        `weight_drift` applies to each `Portfolio` of the path. With
        `weight_drift=True`, the weights held within each test window drift with the
        asset returns, and the path runs sequentially: the `ending_weights` of each
        portfolio are passed as `previous_weights` to the next update. A value passed
        here overrides the optimizer's `portfolio_params`.
        Failed and empty portfolios do not update the previous holdings.

        Optimizer parameters such as `transaction_costs`, `management_fees` and
        `previous_weights` are not accepted here. Set them on the optimizer.

        `name`, `tag`, `sample_weight` and `check_observations_order` apply to the
        returned `MultiPeriodPortfolio` only.

        For a collection of `(name, estimator)` pairs, these settings apply to every
        estimator. `name` and `tag` are set from the names in the collection and cannot
        be overridden here.

    entry_rebalancing_params : dict, optional
        Portfolio optimizer parameters applied only while constructing the first
        portfolio. This is useful when the strategy starts with no existing position,
        while later portfolios represent regular rebalancing from the previously
        predicted weights. For example, the entry rebalancing can relax `max_turnover`
        or use lower `transaction_costs` to avoid a slow ramp from cash caused by
        recurring rebalancing constraints. The first portfolio is included in the
        result. The regular optimizer parameters are restored before the next online
        update. For a collection of `(name, estimator)` pairs, these settings apply to
        every estimator. For online portfolio optimizers, set parameters that
        initialize the algorithm or fitted prior (such as `update_mode`, `window`
        and `prior_estimator`) on the estimator itself. The learning rate can be
        overridden for entry.

    n_jobs : int, optional
        The number of jobs to run in parallel.
        `None` means 1 unless in a `joblib.parallel_backend` context. -1 means
        using all processors. Estimators in a collection are evaluated in parallel,
        while each estimator's online updates remain sequential. With only one
        estimator, no worker pool is used.

    verbose : int, default=0
        The verbosity level.

    pre_dispatch : int or str, default='2*n_jobs'
        Number of task batches dispatched ahead of execution. Use an integer,
        an expression such as `'2*n_jobs'`, or `'all'` to dispatch all tasks.
        Lower values can reduce memory usage.

    Returns
    -------
    prediction : MultiPeriodPortfolio | Population
        A :class:`~skfolio.portfolio.MultiPeriodPortfolio` containing one
        :class:`~skfolio.portfolio.Portfolio` per test window, ordered chronologically.
        A collection of `(name, estimator)` pairs always returns a
        :class:`~skfolio.population.Population`, with one `MultiPeriodPortfolio` per
        estimator in input order. Each `MultiPeriodPortfolio` uses the estimator's
        name as both its `name` and `tag`.

    Raises
    ------
    TypeError
        If the estimator is not a portfolio optimization estimator, does not
        implement `partial_fit`, or is a pipeline or frozen estimator. Also raised
        for malformed collection pairs or names that are not strings.

    ValueError
        If `warmup_size < 1`, `test_size < 1`, or the data is too short for at least one
        test window, if a collection is empty, names are empty or duplicated, or
        `portfolio_params` overrides its names or tags, or if `entry_rebalancing_params`
        contains unknown estimator parameters.

    See Also
    --------
    :ref:`sphx_glr_auto_examples_online_learning_plot_3_online_portfolio_optimization_evaluation.py`
        Online evaluation of portfolio optimization using `online_predict`.

    Notes
    -----
    When the estimator needs previous weights, each portfolio's `ending_weights` are
    passed as `previous_weights` to the next update. Otherwise, previous weights are
    assigned to the predicted portfolios afterward for turnover and cost calculations.
    Ending weights equal the target `weights` when `weight_drift=False` and the
    weights after the last observation when `weight_drift=True`. Failed and empty
    portfolios are skipped when propagating holdings, preserving the last valid weights.

    Examples
    --------
    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.model_selection import online_predict
    >>> from skfolio.moments import EWCovariance, EWMu
    >>> from skfolio.optimization import MeanRisk
    >>> from skfolio.preprocessing import prices_to_returns
    >>> from skfolio.prior import EmpiricalPrior
    >>>
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices).tail(504)
    >>>
    >>> fast_model = MeanRisk(
    ...     prior_estimator=EmpiricalPrior(
    ...         mu_estimator=EWMu(half_life=20),
    ...         covariance_estimator=EWCovariance(half_life=20),
    ...     ),
    ... )
    >>> # MultiPeriodPortfolio
    >>> mpp = online_predict(fast_model, X, warmup_size=252, test_size=5)

    To compare estimators on the same windows, pass a list of `(name, estimator)` pairs:

    >>> slow_model = MeanRisk(
    ...     prior_estimator=EmpiricalPrior(
    ...         mu_estimator=EWMu(half_life=60),
    ...         covariance_estimator=EWCovariance(half_life=60),
    ...     ),
    ... )
    >>> estimators = [
    ...     ("fast", fast_model),
    ...     ("slow", slow_model),
    ... ]
    >>> population = online_predict(estimators, X, warmup_size=252, test_size=5)
    >>> [mpp.name for mpp in population]
    ['fast', 'slow']
    """
    named_estimators, is_collection = _validate_estimator_input(
        estimator, portfolio_params=portfolio_params, caller="online_predict"
    )

    for name, est in named_estimators:
        _validate_online_estimator(
            est, caller="online_predict", require_portfolio=True, name=name
        )
        _validate_entry_rebalancing_params(est, entry_rebalancing_params)

    _validate_sizes(warmup_size, test_size)

    # TODO remove deprecated annualized_factor in v2.0
    # Normalize before dispatch so the deprecation warning points to the caller.
    portfolio_params = _normalize_annualization_factor_alias(
        {} if portfolio_params is None else portfolio_params, stacklevel=4
    )

    X, y = sku.indexable(X, y)
    routed_params = _route_params(
        [est for _, est in named_estimators],
        params,
        owner="online_predict",
        callee="partial_fit",
    )
    fit_params = routed_params.estimator_params

    # Online updates are sequential, so a single estimator needs no worker pool.
    parallel = skp.Parallel(
        n_jobs=1 if len(named_estimators) == 1 else n_jobs,
        verbose=verbose,
        pre_dispatch=pre_dispatch,
    )

    predictions = parallel(
        skp.delayed(_online_predict)(
            sk.clone(est),
            X,
            y,
            sku.Bunch(estimator_params=est_params),
            warmup_size=warmup_size,
            test_size=test_size,
            freq=freq,
            freq_offset=freq_offset,
            previous=previous,
            purged_size=purged_size,
            reduce_test=reduce_test,
            portfolio_params=(
                portfolio_params
                if name is None
                else {**portfolio_params, "name": name, "tag": name}
            ),
            entry_rebalancing_params=entry_rebalancing_params,
        )
        for (name, est), est_params in zip(named_estimators, fit_params, strict=True)
    )
    return Population(predictions) if is_collection else predictions[0]


def online_score(
    estimator: skb.BaseEstimator,
    X: ArrayLike,
    y: ArrayLike | None = None,
    warmup_size: int = 252,
    test_size: int = 1,
    freq: str | pd.offsets.BaseOffset | None = None,
    freq_offset: pd.offsets.BaseOffset | dt.timedelta | None = None,
    previous: bool = False,
    purged_size: int = 0,
    reduce_test: bool = False,
    scoring: skt.Scoring = None,
    params: dict | None = None,
    per_step: bool = False,
    portfolio_params: dict | None = None,
    entry_rebalancing_params: dict | None = None,
) -> float | dict[str, float] | FloatArray | dict[str, FloatArray]:
    r"""Score an online estimator using walk-forward evaluation.

    Walks forward through the data, updating the estimator incrementally via
    `partial_fit` and scoring on each subsequent test window. This is the scoring
    counterpart of :func:`online_predict`.

    The function handles both *non-predictor estimators* (e.g. covariance, expected
    returns, prior) and *portfolio optimization* estimators:

    * **non-predictor estimators** are scored on each test window independently.
      By default the average of per-step scores is returned.
    * **Portfolio optimization estimators** are evaluated by collecting out-of-sample
      predictions into a :class:`~skfolio.portfolio.MultiPeriodPortfolio` and computing
      the requested measure on the full multi-period portfolio.

    Parameters
    ----------
    estimator : BaseEstimator
        Estimator instance to use to fit the data. It must implement `partial_fit`.
        Pipelines are not supported.

    X : array-like of shape (n_observations, n_assets)
        Price returns of the assets. Must be a DataFrame with a `DatetimeIndex` when
        `freq` is provided.

    y : array-like of shape (n_observations, n_targets), optional
        Target data to pass to `partial_fit`.

    warmup_size : int, default=252
        Number of initial observations (or periods when `freq` is set) used for the
        first `partial_fit` call. No scores are produced during warmup.

    test_size : int, default=1
        Length of each test set.
        If `freq` is `None` (default), it represents the number of observations.
        Otherwise, it represents the number of periods defined by `freq`.

    freq : str | pandas.offsets.BaseOffset, optional
        If provided, it must be a frequency string or a pandas DateOffset, and `X` must
        be a DataFrame with an index of type `DatetimeIndex`. In that case,
        `warmup_size` and `test_size` represent the number of periods defined by `freq`
        instead of the number of observations.

    freq_offset : pandas.offsets.BaseOffset | datetime.timedelta, optional
        Only used if `freq` is provided. Offsets `freq` by a pandas DateOffset or a
        datetime timedelta offset.

    previous : bool, default=False
        Only used if `freq` is provided. If set to `True`, and if the period start or
        period end is not in the `DatetimeIndex`, the previous observation is used;
        otherwise, the next observation is used.

    purged_size : int, default=0
        The number of observations to exclude from the end of each training
        window before the test window.

    reduce_test : bool, default=False
        If set to `True`, the last test window is returned even if it is partial,
        otherwise it is ignored.

    scoring : callable, dict, BaseMeasure, or None
        Scoring specification. Semantics depend on the estimator type:

        * **Non-predictor estimators** (e.g. covariance, expected returns, prior):
          `None` uses `estimator.score`; otherwise pass a callable
          scorer(estimator, X_test)` or a dict of such callables.
        * **Portfolio optimization estimators**:
          a :class:`~skfolio.measures.BaseMeasure` or a dict of measures. `None`
          defaults to :attr:`~skfolio.measures.RatioMeasure.SHARPE_RATIO`.

        .. note ::
            For portfolio optimization estimators, online evaluation scores the
            aggregated out-of-sample :class:`~skfolio.portfolio.MultiPeriodPortfolio`,
            rather than scoring each test window independently and averaging as in
            :class:`~sklearn.model_selection.GridSearchCV`. Pass the measure enum
            directly; `make_scorer` is not supported.

    params : dict, optional
        Parameters to pass to the underlying estimator's `partial_fit`
        through metadata routing.

    per_step : bool, default=False
        If `True`, return per-step score arrays instead of aggregated
        scalars. Only supported for non-predictor estimators; raises
        `ValueError` for portfolio optimization estimators.

    portfolio_params : dict, optional
        Portfolio parameters for the evaluation of a portfolio optimizer.

        Parameters shared by :class:`~skfolio.portfolio.Portfolio` and
        :class:`~skfolio.portfolio.MultiPeriodPortfolio` (`compounded`,
        `risk_free_rate`, `annualization_factor`, `fitness_measures` and the risk
        measure parameters) are applied to the scored `MultiPeriodPortfolio` and to
        each `Portfolio` it contains. A value passed here takes precedence over the
        optimizer's `portfolio_params`. When omitted here, it is inherited from the
        optimizer's `portfolio_params`. When omitted from both, `risk_free_rate` falls
        back to the optimizer's `risk_free_rate` parameter when it has one. These
        parameters only affect how the portfolios are measured, not the optimization,
        so they can change the score.

        `weight_drift` applies to each `Portfolio` of the path. With
        `weight_drift=True`, the weights held within each test window drift with the
        asset returns, and the path runs sequentially: the `ending_weights` of each
        portfolio are passed as `previous_weights` to the next update. A value passed
        here overrides the optimizer's `portfolio_params`.
        Failed and empty portfolios do not update the previous holdings.

        Optimizer parameters such as `transaction_costs`, `management_fees` and
        `previous_weights` are not accepted here. Set them on the optimizer.

        `name`, `tag`, `sample_weight` and `check_observations_order` apply to the
        scored `MultiPeriodPortfolio` only.

    entry_rebalancing_params : dict, optional
        Portfolio optimizer parameters applied only while constructing its first
        portfolio. This is useful when the strategy starts with no existing position,
        while later portfolios represent regular rebalancing from the previously
        predicted weights. For example, the entry rebalancing can relax `max_turnover`
        or use lower `transaction_costs` to avoid a slow ramp from cash caused by
        recurring rebalancing constraints. The regular optimizer parameters are
        restored before the next online update. The same restrictions on
        algorithm and prior parameters as in `online_predict` apply.

    Returns
    -------
    score : float | dict[str, float] | ndarray | dict[str, ndarray]
        By default, an aggregate `float` (or `dict` for multi-metric).
        When `per_step=True`, a `FloatArray` of per-step scores (or
        `dict` thereof).

    Raises
    ------
    TypeError
        If the estimator does not implement `partial_fit`, is a pipeline, or is frozen.

    ValueError
        If `per_step=True` is used with a portfolio optimization estimator,
        or if `warmup_size < 1`, `test_size < 1`, or the data is too
        short for at least one test window.

    See Also
    --------
    :ref:`sphx_glr_auto_examples_online_learning_plot_2_online_hyperparameter_tuning.py`
        Programmatic comparison of covariance estimators with `online_score`.
    :ref:`sphx_glr_auto_examples_online_learning_plot_3_online_portfolio_optimization_evaluation.py`
        Portfolio-level evaluation with `online_score`.

    Examples
    --------
    non-predictor estimator (default `estimator.score`):

    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.model_selection import online_score
    >>> from skfolio.moments import EWCovariance
    >>> from skfolio.preprocessing import prices_to_returns
    >>>
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices).tail(504)
    >>> score = online_score(EWCovariance(), X, warmup_size=252)

    Portfolio optimization estimator:

    >>> from skfolio.measures import RatioMeasure
    >>> from skfolio.moments import EWMu
    >>> from skfolio.optimization import MeanRisk
    >>> from skfolio.prior import EmpiricalPrior
    >>>
    >>> model = MeanRisk(
    ...     prior_estimator=EmpiricalPrior(
    ...         mu_estimator=EWMu(half_life=40),
    ...         covariance_estimator=EWCovariance(half_life=40),
    ...     ),
    ... )
    >>> score = online_score(
    ...     model,
    ...     X,
    ...     warmup_size=252,
    ...     test_size=5,
    ...     scoring=RatioMeasure.SHARPE_RATIO,
    ... )
    """
    _validate_online_estimator(estimator, caller="online_score")
    _validate_sizes(warmup_size, test_size)

    estimator = sk.clone(estimator)
    X, y = sku.indexable(X, y)
    routed_params = _route_params(
        estimator, params, owner="online_score", callee="partial_fit"
    )

    is_portfolio = _is_portfolio_optimization_estimator(estimator)
    _validate_scoring(scoring, is_portfolio)

    if entry_rebalancing_params is not None and not is_portfolio:
        raise ValueError(
            "`entry_rebalancing_params` is only supported for portfolio optimization "
            "estimators."
        )

    if per_step and is_portfolio:
        raise ValueError(
            "per_step=True is not supported for portfolio optimization "
            "estimators. Use online_predict to obtain the "
            "MultiPeriodPortfolio and compute measures on it directly."
        )

    if per_step:
        return _online_score(
            estimator,
            X,
            y,
            scoring,
            routed_params,
            warmup_size=warmup_size,
            test_size=test_size,
            freq=freq,
            freq_offset=freq_offset,
            previous=previous,
            purged_size=purged_size,
            reduce_test=reduce_test,
        )

    agg, _ = _evaluate_online(
        estimator,
        X,
        y,
        scoring=scoring,
        routed_params=routed_params,
        warmup_size=warmup_size,
        test_size=test_size,
        freq=freq,
        freq_offset=freq_offset,
        previous=previous,
        purged_size=purged_size,
        reduce_test=reduce_test,
        portfolio_params=portfolio_params,
        entry_rebalancing_params=entry_rebalancing_params,
    )
    return agg


def _online_walk_forward(
    estimator: skb.BaseEstimator,
    X: ArrayLike,
    y: ArrayLike | None,
    warmup_size: int,
    test_size: int,
    routed_params: sku.Bunch,
    freq: str | pd.offsets.BaseOffset | None = None,
    freq_offset: pd.offsets.BaseOffset | dt.timedelta | None = None,
    previous: bool = False,
    purged_size: int = 0,
    reduce_test: bool = False,
    refit_last: bool = False,
    requires_row_aligned_holdings: bool = False,
    regular_params: dict | None = None,
) -> Generator[slice, None, None]:
    """Walk-forward generator shared by :func:`online_predict` and
    :func:`online_score`.

    Yields `test_slice` at each step after warming up and incrementally
    updating the estimator. The caller owns the estimator reference and may
    call `predict`, `score`, or `set_params` between yields.

    Parameters
    ----------
    estimator : BaseEstimator
        Estimator instance used to fit the data. Must support `partial_fit`.

    X : array-like of shape (n_observations, n_assets)
        The data to fit, already validated via `sku.indexable`.

    y : array-like or None
        Target data to pass to `partial_fit`.

    warmup_size : int
        Size of the first training window. The estimator is initialized via
        `partial_fit` on this window (not `fit`), so the caller is responsible
        for any cold-start configuration the estimator may require.

    test_size : int
        Size of each test window.

    routed_params : Bunch
        Parameters passed to the underlying estimator's `partial_fit`.

    freq : str or pandas DateOffset, optional
        Calendar frequency forwarded to
        :class:`~skfolio.model_selection.WalkForward`.

    freq_offset : pandas DateOffset or datetime timedelta, optional
        Optional offset applied to the walk-forward schedule.

    previous : bool, default=False
        Alignment rule used for calendar-based schedules.

    purged_size : int, default=0
        Number of observations purged between train and test windows.

    reduce_test : bool, default=False
        Whether to keep the final partial test window.

    refit_last : bool, default=False
        If `True`, perform a final `partial_fit` through the end of the input
        after yielding the last test window, including any unscored trailing
        observations. Used by the online searches to train the best estimator
        on all available data.

    requires_row_aligned_holdings : bool, default=False
        Whether regular updates depend on turnover constraints or transaction costs.
        This must reflect the regular settings before any entry overrides.

    regular_params : dict, optional
        Original settings to restore after entry. The learner can use these to
        retain history required for later decisions during warmup.

    Yields
    ------
    test_slice : slice
        Slice into `X` for the current test window.
    """
    if warmup_size == 0:
        if test_size != 1 or freq is not None or purged_size:
            raise ValueError("Continuation requires contiguous one-period evaluation")
        for i in range(_num_samples(X)):
            if i:
                fit_single_estimator(
                    estimator,
                    X,
                    y,
                    fit_params=routed_params.estimator_params,
                    indices=slice(i - 1, i),
                    method="partial_fit",
                )
            yield slice(i, i + 1)
        if refit_last and _num_samples(X):
            fit_single_estimator(
                estimator,
                X,
                y,
                fit_params=routed_params.estimator_params,
                indices=slice(_num_samples(X) - 1, _num_samples(X)),
                method="partial_fit",
            )
        return

    cv = WalkForward(
        test_size=test_size,
        train_size=warmup_size,
        freq=freq,
        freq_offset=freq_offset,
        previous=previous,
        purged_size=purged_size,
        expand_train=True,
        reduce_test=reduce_test,
    )

    splits = list(cv.split(X))
    if getattr(estimator, "_requires_single_period_evaluation", False) and any(
        len(test) != 1 for _, test in splits
    ):
        raise ValueError(
            "Online portfolio selection requires one observation per test window "
            "(test_size=1). Larger-window execution semantics are not defined."
        )

    if len(splits) == 0:
        raise ValueError(
            f"Not enough observations for at least one test window with "
            f"warmup_size={warmup_size}, test_size={test_size}, "
            f"purged_size={purged_size}."
        )

    if getattr(estimator, "_requires_single_period_evaluation", False) and purged_size:
        raise ValueError(
            "Online portfolio selection does not support purged execution gaps"
        )

    if getattr(estimator, "_requires_single_period_evaluation", False):
        if (
            refit_last
            and requires_row_aligned_holdings
            and int(splits[-1][1][-1]) + 1 < _num_samples(X)
        ):
            raise ValueError(
                "Final refitting of an unscored calendar tail requires row-aligned "
                "holdings for turnover constraints or transaction costs. Use "
                "observation-based evaluation with freq=None, or trim the final calendar "
                "window to one observation and set reduce_test=True."
            )
        expected_start = int(splits[0][0][-1]) + 1
        for train, test in splits:
            if int(test[0]) != expected_start or int(train[-1]) + 1 != expected_start:
                raise ValueError(
                    "Online portfolio selection requires contiguous execution"
                )
            expected_start = int(test[-1]) + 1

    # WalkForward with expand_train=True produces contiguous index arrays,
    # so converting first/last to a slice is safe and avoids a copy.
    initial_train = splits[0][0]
    warmup_slice = slice(int(initial_train[0]), int(initial_train[-1]) + 1)
    warmup_context = getattr(estimator, "_warmup_context", nullcontext)
    with warmup_context(regular_params):
        fit_single_estimator(
            estimator,
            X,
            y,
            fit_params=routed_params.estimator_params,
            indices=warmup_slice,
            method="partial_fit",
        )

    last_train_end = warmup_slice.stop
    last_test_slice = None

    for train_idx, test_idx in splits:
        train_end = int(train_idx[-1]) + 1

        if train_end > last_train_end:
            fit_single_estimator(
                estimator,
                X,
                y,
                fit_params=routed_params.estimator_params,
                indices=slice(last_train_end, train_end),
                method="partial_fit",
            )
            last_train_end = train_end

        last_test_slice = slice(int(test_idx[0]), int(test_idx[-1]) + 1)
        yield last_test_slice

    if refit_last and last_test_slice is not None:
        if last_test_slice.stop > last_train_end:
            fit_single_estimator(
                estimator,
                X,
                y,
                fit_params=routed_params.estimator_params,
                indices=slice(last_train_end, None),
                method="partial_fit",
            )


def _online_predict(
    estimator: Any,  # noqa: ANN401  # duck-typed estimator
    X: ArrayLike,
    y: ArrayLike | None,
    routed_params: sku.Bunch,
    *,
    warmup_size: int,
    test_size: int,
    freq: str | pd.offsets.BaseOffset | None = None,
    freq_offset: pd.offsets.BaseOffset | dt.timedelta | None = None,
    previous: bool = False,
    purged_size: int = 0,
    reduce_test: bool = False,
    refit_last: bool = False,
    portfolio_params: dict | None = None,
    entry_rebalancing_params: dict | None = None,
) -> MultiPeriodPortfolio:
    """Online prediction.

    Operates on an already-cloned, validated estimator. Public callers
    should use :func:`online_predict` instead. Expects routed `partial_fit` parameters
    and supports the internal `refit_last` option used by the online search utilities.

    Returns
    -------
    multi_period_portfolio : MultiPeriodPortfolio
        Predicted portfolios aggregated across test windows.
    """
    from skfolio.optimization._base import _has_transaction_cost

    estimator, portfolio_params, explicit_measure_param_names = (
        _resolve_evaluation_portfolio_params(
            estimator, portfolio_params, clone_estimator=False
        )
    )
    last_step = _get_last_step(estimator)
    needs_prev_weights = getattr(last_step, "needs_previous_weights", False)
    # Drift alone does not prohibit learning from a block. Capture the regular
    # execution requirements before entry overrides temporarily relax them.
    requires_row_aligned_holdings = getattr(
        last_step, "max_turnover", None
    ) is not None or _has_transaction_cost(
        getattr(last_step, "transaction_costs", None)
    )
    original_params = _apply_entry_rebalancing_params(
        estimator, entry_rebalancing_params
    )
    portfolios = []
    try:
        for test_slice in _online_walk_forward(
            estimator,
            X,
            y,
            warmup_size,
            test_size,
            routed_params,
            freq=freq,
            freq_offset=freq_offset,
            previous=previous,
            purged_size=purged_size,
            reduce_test=reduce_test,
            refit_last=refit_last,
            requires_row_aligned_holdings=requires_row_aligned_holdings,
            regular_params=original_params,
        ):
            portfolio = estimator.predict(X[test_slice])  # ty: ignore[invalid-argument-type, not-subscriptable]
            if needs_prev_weights and isinstance(portfolio, Population):
                raise ValueError(
                    "Sequential propagation of `previous_weights` requires one "
                    "Portfolio per fold. The estimator returned a Population."
                )
            portfolios.append(portfolio)

            # Entry rebalancing overrides apply only to the first portfolio.
            if original_params is not None:
                last_step.set_params(**original_params)
                original_params = None

            if (
                needs_prev_weights
                and not isinstance(portfolio, FailedPortfolio)
                and portfolio.n_observations
            ):
                # _online_walk_forward updates the estimator before yielding again.
                last_step.set_params(previous_weights=_get_ending_weights(portfolio))
    finally:
        if original_params is not None:
            last_step.set_params(**original_params)

    if not needs_prev_weights:
        portfolios = _propagate_previous_weights(portfolios=portfolios)

    mpp = MultiPeriodPortfolio(portfolios=portfolios, **portfolio_params)
    _sync_measure_params_to_portfolios(mpp, explicit_measure_param_names)
    return mpp


def _online_score(
    estimator: Any,  # noqa: ANN401  # duck-typed estimator
    X: ArrayLike,
    y: ArrayLike | None,
    scoring: skt.Scoring,
    routed_params: sku.Bunch,
    *,
    warmup_size: int,
    test_size: int,
    freq: str | pd.offsets.BaseOffset | None = None,
    freq_offset: pd.offsets.BaseOffset | dt.timedelta | None = None,
    previous: bool = False,
    purged_size: int = 0,
    reduce_test: bool = False,
    refit_last: bool = False,
) -> FloatArray | dict[str, FloatArray]:
    """Per-step scoring for non-predictor estimators.

    Returns per-step score arrays. Operates on an already-cloned, validated estimator.
    Expects routed `partial_fit` parameters and applies the provided scorer to each test
    window yielded by :func:`_online_walk_forward`.

    Returns
    -------
    scores : ndarray or dict[str, ndarray]
        Per-step score arrays.
    """
    multi_scores: dict[str, list[Any]] = (
        {name: [] for name in scoring} if isinstance(scoring, dict) else {}
    )
    scores: list[Any] = []

    for test_slice in _online_walk_forward(
        estimator,
        X,
        y,
        warmup_size,
        test_size,
        routed_params,
        freq=freq,
        freq_offset=freq_offset,
        previous=previous,
        purged_size=purged_size,
        reduce_test=reduce_test,
        refit_last=refit_last,
    ):
        X_test = X[test_slice]  # ty: ignore[invalid-argument-type, not-subscriptable]
        if isinstance(scoring, dict):
            for name, score_func in scoring.items():
                multi_scores[name].append(score_func(estimator, X_test))
        elif callable(scoring):
            scores.append(scoring(estimator, X_test))
        else:
            scores.append(estimator.score(X_test))

    if isinstance(scoring, dict):
        return {name: np.array(vals) for name, vals in multi_scores.items()}
    return np.array(scores)


def _evaluate_online(
    estimator: skb.BaseEstimator,
    X: ArrayLike,
    y: ArrayLike | None,
    *,
    scoring: skt.Scoring,
    routed_params: sku.Bunch,
    warmup_size: int,
    test_size: int,
    freq: str | pd.offsets.BaseOffset | None = None,
    freq_offset: pd.offsets.BaseOffset | dt.timedelta | None = None,
    previous: bool = False,
    purged_size: int = 0,
    reduce_test: bool = False,
    refit_last: bool = False,
    portfolio_params: dict | None = None,
    entry_rebalancing_params: dict | None = None,
) -> tuple[float | dict[str, float], MultiPeriodPortfolio | None]:
    """Unified online evaluation dispatcher.

    For portfolio estimators the score is derived from the aggregated
    :class:`~skfolio.portfolio.MultiPeriodPortfolio`. For non-predictor estimators the
    score is the average of per-step values. Expects routed `partial_fit` parameters and
    forwards `refit_last` and `portfolio_params` to the internal evaluation path when
    needed.

    Returns
    -------
    aggregate_score : float or dict[str, float]
        Aggregated score over all test windows.

    multi_period_portfolio : MultiPeriodPortfolio or None
        Multi-Period Portfolio for portfolio estimators, otherwise `None`.
    """
    is_portfolio = _is_portfolio_optimization_estimator(estimator)

    if is_portfolio:
        multi_period_portfolio = _online_predict(
            estimator,
            X,
            y,
            routed_params,
            warmup_size=warmup_size,
            test_size=test_size,
            freq=freq,
            freq_offset=freq_offset,
            previous=previous,
            purged_size=purged_size,
            reduce_test=reduce_test,
            refit_last=refit_last,
            portfolio_params=portfolio_params,
            entry_rebalancing_params=entry_rebalancing_params,
        )
        if isinstance(scoring, dict):
            agg = {
                name: _score_multi_period_portfolio(
                    multi_period_portfolio,
                    single_scoring,  # ty: ignore[invalid-argument-type]
                )
                for name, single_scoring in scoring.items()
            }
        else:
            agg = _score_multi_period_portfolio(multi_period_portfolio, scoring)  # ty: ignore[invalid-argument-type]
        return agg, multi_period_portfolio

    per_step = _online_score(
        estimator,
        X,
        y,
        scoring,
        routed_params,
        warmup_size=warmup_size,
        test_size=test_size,
        freq=freq,
        freq_offset=freq_offset,
        previous=previous,
        purged_size=purged_size,
        reduce_test=reduce_test,
        refit_last=refit_last,
    )
    if isinstance(per_step, dict):
        agg = {name: float(np.mean(vals)) for name, vals in per_step.items()}
    else:
        agg = float(np.mean(per_step))
    return agg, None


def _score_multi_period_portfolio(
    multi_period_portfolio: MultiPeriodPortfolio,
    scoring: skt.Measure | None,
) -> float:
    """Score a :class:`~skfolio.portfolio.MultiPeriodPortfolio` using a measure.

    Risk measures are negated so that higher is always better.

    Parameters
    ----------
    multi_period_portfolio : MultiPeriodPortfolio
        The multi-period portfolio to score.

    scoring : BaseMeasure or None
        The measure to evaluate. `None` defaults to
        :attr:`~skfolio.measures.RatioMeasure.SHARPE_RATIO`.

    Returns
    -------
    score : float
    """
    if scoring is None:
        scoring = RatioMeasure.SHARPE_RATIO

    value = multi_period_portfolio.get_measure(scoring)
    if scoring.is_risk:
        value = -value
    return float(value)


def _validate_online_estimator(
    estimator: skb.BaseEstimator,
    *,
    caller: str,
    require_portfolio: bool = False,
    name: str | None = None,
) -> None:
    """Validate that an estimator is compatible with online evaluation.

    Pipelines are rejected explicitly because online evaluation updates the
    estimator in place with repeated `partial_fit` calls, while
    :class:`~sklearn.pipeline.Pipeline` does not yet expose a stable incremental
    interface.

    Parameters
    ----------
    estimator : BaseEstimator
        Estimator instance to validate.

    caller : str
        Public API function performing the validation. Used in error messages.

    require_portfolio : bool, default=False
        If `True`, only portfolio optimization estimators are accepted. If `False`,
        other estimators with `partial_fit`, such as covariance estimators, are also
        accepted. Pipelines and frozen estimators are excluded in both cases.

    name : str, optional
        Name of the estimator in the input collection, used in error messages.
    """
    description = "" if name is None else f" (estimator named {name!r})"
    if isinstance(estimator, Pipeline):
        raise TypeError(f"Pipeline is not supported for `{caller}`{description}.")

    if isinstance(estimator, FrozenEstimator):
        raise TypeError(
            f"`{caller}` cannot evaluate a frozen estimator{description} "
            "because `partial_fit` would update the original estimator."
        )

    if require_portfolio and not _is_portfolio_optimization_estimator(estimator):
        raise TypeError(
            f"skfolio's `{caller}` only supports portfolio optimization "
            f"estimators{description}."
        )

    if not hasattr(estimator, "partial_fit"):
        identity = "The estimator" if name is None else f"Estimator {name!r}"
        raise TypeError(
            f"{identity} ({type(estimator).__name__}) does not "
            "implement partial_fit. Use an estimator with incremental learning "
            "support (e.g., `EmpiricalPrior` using exponentially weighted moments)."
        )


def _validate_sizes(warmup_size: int, test_size: int) -> None:
    """Validate `warmup_size` and `test_size`.

    Parameters
    ----------
    warmup_size : int
        Number of observations in the initial training window.

    test_size : int
        Number of observations in each test window.
    """
    if isinstance(warmup_size, bool) or not isinstance(warmup_size, numbers.Integral):
        raise TypeError(
            f"warmup_size must be an integer, got {type(warmup_size).__name__}."
        )
    if isinstance(test_size, bool) or not isinstance(test_size, numbers.Integral):
        raise TypeError(
            f"test_size must be an integer, got {type(test_size).__name__}."
        )
    if warmup_size < 1:
        raise ValueError(f"warmup_size must be >= 1, got {warmup_size}.")
    if test_size < 1:
        raise ValueError(f"test_size must be >= 1, got {test_size}.")


def _validate_scoring(scoring: skt.Scoring, is_portfolio: bool) -> None:
    """Validate that the scoring specification matches the estimator type.

    Parameters
    ----------
    scoring : callable, dict, BaseMeasure, or None
        Scoring specification.

    is_portfolio : bool
        Whether the estimator is a portfolio optimization estimator.
    """
    values = scoring.values() if isinstance(scoring, dict) else [scoring]
    for s in values:
        if s is None:
            continue
        if is_portfolio:
            if isinstance(s, _BaseScorer):
                raise TypeError(
                    f"Got {s!r} as scoring, but make_scorer is not supported "
                    "for online portfolio evaluation. Pass the measure "
                    "directly (e.g. scoring=RatioMeasure.SHARPE_RATIO). "
                    "make_scorer is designed for sklearn's GridSearchCV / "
                    "cross_val_score which use a per-fold predict/score "
                    "cycle. Online evaluation scores the full aggregated "
                    "MultiPeriodPortfolio instead."
                )
            if not isinstance(s, BaseMeasure):
                raise TypeError(
                    "For portfolio optimization estimators, `scoring` must be "
                    "`None`, a `BaseMeasure`, or a dict[str, BaseMeasure]."
                )
        else:
            if isinstance(s, BaseMeasure):
                raise TypeError(
                    f"Got {s!r} as scoring, but BaseMeasure scoring is only "
                    "supported for portfolio optimization estimators. For "
                    "non-predictor estimators, pass a callable scorer (e.g. "
                    "make_scorer(my_loss, response_method=None)) or use "
                    "estimator.score (scoring=None)."
                )
            if isinstance(s, _BaseScorer) and not isinstance(s, _EstimatorScorer):
                raise TypeError(
                    f"Got {s!r} as scoring, but portfolio scorers created with "
                    "`make_scorer(..., response_method='predict')` are not "
                    "supported for non-predictor estimators. Use "
                    "`make_scorer(..., response_method=None)` instead."
                )
            if not callable(s):
                raise TypeError(
                    "For non-predictor estimators, `scoring` must be `None`, a "
                    "callable, or a dict[str, callable]."
                )


def _continue_online_predict(
    estimator: skb.BaseEstimator,
    X: ArrayLike,
    y: ArrayLike | None,
    *,
    refit_last: bool,
) -> MultiPeriodPortfolio:
    """Evaluate an already initialized learner through the shared accounting path."""
    X, y = sku.indexable(X, y)
    return _online_predict(
        estimator,
        X,
        y,
        sku.Bunch(estimator_params={}),
        warmup_size=0,
        test_size=1,
        refit_last=refit_last,
    )
