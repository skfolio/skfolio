from __future__ import annotations

import copy
import math
import operator
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st

import skfolio.measures as mt
from skfolio import (
    ExtraRiskMeasure,
    FailedPortfolio,
    MultiPeriodPortfolio,
    PerfMeasure,
    Population,
    Portfolio,
    RatioMeasure,
    RiskMeasure,
)
from skfolio.containers import Graph, GraphSeries
from skfolio.datasets import load_sp500_dataset
from skfolio.portfolio import dependency_exposure
from skfolio.preprocessing import prices_to_returns
from skfolio.typing import FloatArray
from skfolio.utils.stats import rand_weights
from skfolio.utils.tools import args_names


def _portfolio_returns(asset_returns: FloatArray, weights: FloatArray) -> FloatArray:
    r"""
    Compute the portfolio returns from its assets returns and weights.
    """
    n, m = asset_returns.shape
    returns = np.zeros(n)
    for i in range(m):
        returns += asset_returns[:, i] * weights[i]
    return returns


def _dominate(fitness_1: FloatArray, fitness_2: FloatArray) -> bool:
    return np.all(fitness_1 >= fitness_2) and np.any(fitness_1 > fitness_2)


@pytest.fixture
def configured_mpp() -> MultiPeriodPortfolio:
    """Three small chronological periods with nondefault evaluation settings."""
    X = pd.DataFrame(
        [
            [0.01, -0.02],
            [-0.03, 0.01],
            [0.02, 0.04],
            [-0.01, 0.02],
            [0.03, -0.01],
            [0.01, 0.03],
            [-0.02, -0.01],
            [0.04, 0.02],
            [0.02, -0.03],
        ],
        index=pd.date_range("2020-01-01", periods=9),
        columns=["asset_a", "asset_b"],
    )
    portfolios = [
        Portfolio(X=X.iloc[start : start + 3], weights=[0.654, -0.123])
        for start in range(0, len(X), 3)
    ]
    sample_weight = np.arange(1, len(X) + 1)
    sample_weight = sample_weight / sample_weight.sum()
    return MultiPeriodPortfolio(
        portfolios=portfolios,
        name="configured",
        tag="left-tag",
        risk_free_rate=0.001,
        annualization_factor=12,
        fitness_measures=[PerfMeasure.MEAN, RiskMeasure.CVAR],
        compounded=True,
        sample_weight=sample_weight,
        min_acceptable_return=0.002,
        value_at_risk_beta=0.91,
        entropic_risk_measure_theta=2,
        entropic_risk_measure_beta=0.92,
        cvar_beta=0.93,
        evar_beta=0.94,
        drawdown_at_risk_beta=0.96,
        cdar_beta=0.97,
        edar_beta=0.98,
        check_observations_order=True,
    )


def _assert_same_multi_period_configuration(
    actual: MultiPeriodPortfolio, expected: MultiPeriodPortfolio
) -> None:
    """Assert equality for every constructor field except child portfolios."""
    actual_params = actual._get_init_params()
    expected_params = expected._get_init_params()
    for name, expected_value in expected_params.items():
        if name != "portfolios":
            np.testing.assert_equal(actual_params[name], expected_value)


def _sample_weight_portfolios() -> list[Portfolio]:
    """Create portfolios spanning three observations for sample-weight tests."""
    weights = np.array([0.6, 0.4])
    return [
        Portfolio(
            X=np.array([[0.01, 0.03], [0.02, -0.01]]),
            weights=weights,
        ),
        Portfolio(X=np.array([[0.04, 0.02]]), weights=weights),
    ]


@pytest.fixture(scope="module")
def prices():
    prices = load_sp500_dataset()
    prices = prices.loc[pd.Timestamp(2017, 1, 1) :]
    return prices


@pytest.fixture(scope="module")
def X(prices):
    X = prices_to_returns(X=prices)
    return X


@pytest.fixture(scope="module")
def periods():
    periods = [
        (pd.Timestamp(2018, 1, 1), pd.Timestamp(2018, 3, 1)),
        (pd.Timestamp(2018, 3, 15), pd.Timestamp(2018, 5, 1)),
        (pd.Timestamp(2018, 5, 1), pd.Timestamp(2018, 8, 1)),
    ]
    return periods


@pytest.fixture(scope="module")
def weights():
    weights = [
        np.array(
            [
                0.13045922,
                0.0,
                0.07275738,
                0.0,
                0.0,
                0.0,
                0.0,
                0.10378508,
                0.0,
                0.0,
                0.06514792,
                0.1572522,
                0.0,
                0.04561998,
                0.0,
                0.13172688,
                0.0,
                0.12010884,
                0.06686275,
                0.10627975,
            ]
        ),
        np.array(
            [
                0.16601113,
                0.22600576,
                0.10415873,
                0.15929996,
                0.0,
                0.0,
                0.03297379,
                0.17318809,
                0.0,
                0.01196659,
                0.06460301,
                0.0,
                0.03044458,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.03134836,
                0.0,
            ]
        ),
        np.array(
            [
                0.03336826,
                0.08888789,
                0.0,
                0.11553431,
                0.0,
                0.09538946,
                0.0,
                0.0,
                0.0,
                0.0,
                0.02055812,
                0.13314598,
                0.17740991,
                0.04196778,
                0.0,
                0.0,
                0.17062177,
                0.0,
                0.12311653,
                0.0,
            ]
        ),
    ]
    return weights


@pytest.fixture(scope="function")
def portfolio_and_returns(prices, periods, weights):
    returns = np.array([])
    portfolios = []
    for i, (period, weight) in enumerate(zip(periods, weights, strict=True)):
        X = prices_to_returns(X=prices[period[0] : period[1]])
        returns = np.concatenate([returns, _portfolio_returns(X.to_numpy(), weight)])
        portfolios.append(
            Portfolio(
                X=X,
                weights=weight,
                previous_weights=weights[i - 1] if i > 0 else None,
                name=f"portfolio_{i}",
            ),
        )
    portfolio = MultiPeriodPortfolio(
        portfolios=portfolios,
        name="mpp",
        tag="my_tag",
    )
    return portfolio, returns


@pytest.fixture(scope="function")
def portfolio_and_returns_with_failed_ptf(prices, periods, weights):
    returns = np.array([])
    portfolios = []
    for i, (period, weight) in enumerate(zip(periods, weights, strict=True)):
        X = prices_to_returns(X=prices[period[0] : period[1]])
        if i != 1:
            returns = np.concatenate(
                [returns, _portfolio_returns(X.to_numpy(), weight)]
            )
            portfolios.append(Portfolio(X=X, weights=weight, name=f"portfolio_{i}"))
        else:
            returns = np.concatenate([returns, np.full(len(X), np.nan)])
            portfolios.append(FailedPortfolio(X=X, name=f"failed_portfolio_{i}"))

    portfolio = MultiPeriodPortfolio(
        portfolios=portfolios,
        name="mpp",
        tag="my_tag",
    )
    return portfolio, returns


@pytest.fixture(scope="function")
def portfolio_and_returns_with_full_failed_ptf(prices, periods, weights):
    returns = np.array([])
    portfolios = []
    for i, period in enumerate(periods):
        X = prices_to_returns(X=prices[period[0] : period[1]])
        returns = np.concatenate([returns, np.full(len(X), np.nan)])
        portfolios.append(FailedPortfolio(X=X, name=f"failed_portfolio_{i}"))

    portfolio = MultiPeriodPortfolio(
        portfolios=portfolios,
        name="mpp",
        tag="my_tag",
    )
    return portfolio, returns


@pytest.fixture(scope="function")
def portfolio(portfolio_and_returns):
    portfolio, _ = portfolio_and_returns
    return portfolio


@pytest.fixture(
    scope="module",
    params=list(PerfMeasure)
    + list(RiskMeasure)
    + list(RiskMeasure)
    + list(ExtraRiskMeasure),
)
def measure(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=[None, 100, 1],
)
def annualization_factor(request):
    return request.param


def test_portfolio_annualized(portfolio, annualization_factor):
    if annualization_factor is not None:
        portfolio.annualization_factor = annualization_factor

    if annualization_factor is None:
        annualization_factor = 252.0
    assert portfolio.annualization_factor == annualization_factor

    np.testing.assert_almost_equal(
        portfolio.annualized_mean, portfolio.mean * annualization_factor
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_variance, portfolio.variance * annualization_factor
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_semi_variance,
        portfolio.semi_variance * annualization_factor,
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_standard_deviation,
        portfolio.standard_deviation * np.sqrt(annualization_factor),
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_semi_deviation,
        portfolio.semi_deviation * np.sqrt(annualization_factor),
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_sharpe_ratio,
        portfolio.sharpe_ratio * np.sqrt(annualization_factor),
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_sortino_ratio,
        portfolio.sortino_ratio * np.sqrt(annualization_factor),
    )


def test_portfolio_methods(portfolio_and_returns, periods):
    portfolio, returns = portfolio_and_returns
    assert portfolio.n_observations == returns.shape[0]
    assert len(portfolio) == len(periods)
    np.testing.assert_almost_equal(returns, portfolio.returns)
    np.testing.assert_almost_equal(returns.mean(), portfolio.mean)
    np.testing.assert_almost_equal(returns.std(ddof=1), portfolio.standard_deviation)
    np.testing.assert_almost_equal(
        np.sqrt(
            np.sum(np.minimum(0, returns - returns.mean()) ** 2) / (len(returns) - 1)
        ),
        portfolio.semi_deviation,
    )
    np.testing.assert_almost_equal(
        portfolio.mean / portfolio.standard_deviation, portfolio.sharpe_ratio
    )
    np.testing.assert_almost_equal(
        portfolio.mean / portfolio.semi_deviation, portfolio.sortino_ratio
    )
    np.testing.assert_almost_equal(
        portfolio.fitness, np.array([portfolio.mean, -portfolio.variance])
    )
    portfolio.fitness_measures = [PerfMeasure.MEAN, RiskMeasure.SEMI_DEVIATION]
    np.testing.assert_almost_equal(
        portfolio.fitness, np.array([portfolio.mean, -portfolio.semi_deviation])
    )
    portfolio.fitness_measures = [
        PerfMeasure.MEAN,
        RiskMeasure.SEMI_DEVIATION,
        RiskMeasure.MAX_DRAWDOWN,
    ]
    np.testing.assert_almost_equal(
        portfolio.fitness,
        np.array([portfolio.mean, -portfolio.semi_deviation, -portfolio.max_drawdown]),
    )
    assert len(portfolio.assets) == len(periods)
    assert portfolio.composition.shape[1] == len(periods)
    assert isinstance(portfolio.cumulative_returns_df, pd.Series)
    assert isinstance(portfolio.drawdowns_df, pd.Series)
    portfolio.clear()
    assert portfolio.plot_returns()
    assert portfolio.plot_cumulative_returns()
    assert portfolio.plot_drawdowns()
    assert isinstance(portfolio.composition, pd.DataFrame)
    assert portfolio.plot_composition()
    assert isinstance(portfolio.summary(), pd.Series)
    assert isinstance(portfolio.summary(formatted=False), pd.Series)
    assert portfolio.plot_weights_per_observation()
    assert isinstance(portfolio.weights_dict, dict)
    assert isinstance(portfolio.previous_weights_dict, dict)


def test_mpp_magic_methods(portfolio, periods):
    mpp = portfolio
    assert mpp[1] == mpp.portfolios[1]
    for i, p in enumerate(mpp):
        assert p.name == f"portfolio_{i}"
    p_1 = mpp[1]
    assert mpp == mpp
    assert p_1 in mpp
    assert 3 not in mpp
    assert -mpp[1] == -p_1
    assert abs(mpp)[1] == abs(p_1)
    assert round(mpp, 2)[1] == round(p_1, 2)
    assert (mpp + mpp)[1] == p_1 * 2
    assert (mpp - mpp * 0.5)[1] == p_1 * 0.5
    assert (mpp - mpp * 0.4)[1] != p_1 * 0.5
    assert (mpp - mpp * 0.4)[1] != p_1 * 0.5
    assert (mpp / 2)[1] == p_1 * 0.5
    assert (mpp // 2)[1] == p_1 // 2
    del mpp[1]
    assert p_1 not in mpp
    mpp[1] = p_1
    assert p_1 in mpp
    mpp.portfolios = [mpp[0], p_1]
    assert mpp[0] != p_1
    assert mpp[1] == p_1


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(operator.neg, id="negate"),
        pytest.param(abs, id="absolute"),
        pytest.param(lambda p: round(p, 2), id="round"),
        pytest.param(math.floor, id="floor"),
        pytest.param(math.trunc, id="truncate"),
        pytest.param(lambda p: p + p, id="add"),
        pytest.param(lambda p: p - p, id="subtract"),
        pytest.param(lambda p: p * 2, id="multiply"),
        pytest.param(lambda p: 2 * p, id="reflected-multiply"),
        pytest.param(lambda p: p // 2, id="floor-divide"),
        pytest.param(lambda p: p / 2, id="divide"),
    ],
)
def test_mpp_arithmetic_preserves_configuration(configured_mpp, operation):
    """Transform each child while preserving settings and the original weights."""
    mpp = configured_mpp
    original_weights = [p.weights.copy() for p in mpp]

    result = operation(mpp)

    _assert_same_multi_period_configuration(result, mpp)
    for actual, child, weights in zip(result, mpp, original_weights, strict=True):
        expected = operation(child)
        np.testing.assert_allclose(actual.weights, expected.weights)
        np.testing.assert_allclose(actual.returns, expected.returns)
        np.testing.assert_array_equal(child.weights, weights)


@pytest.mark.parametrize(
    "operation", [operator.mul, operator.floordiv, operator.truediv]
)
def test_mpp_arithmetic_with_period_factors(configured_mpp, operation):
    """Apply a separate factor to each period without losing configuration."""
    mpp = configured_mpp
    factors = [2, 3, 4]
    original_weights = [p.weights.copy() for p in mpp]

    result = operation(mpp, factors)

    _assert_same_multi_period_configuration(result, mpp)
    for actual, child, factor, weights in zip(
        result, mpp, factors, original_weights, strict=True
    ):
        expected = operation(child, factor)
        np.testing.assert_allclose(actual.weights, expected.weights)
        np.testing.assert_allclose(actual.returns, expected.returns)
        np.testing.assert_array_equal(child.weights, weights)


def test_mpp_identity_arithmetic_preserves_measures():
    """Multiplying monthly returns by one must not reset their annualization."""
    mpp = MultiPeriodPortfolio(
        [Portfolio(X=np.array([[0.01], [0.02]]), weights=[1.0])],
        annualization_factor=12,
        compounded=True,
    )
    # Populate the original caches before reconstructing the result.
    assert mpp.annualized_mean == pytest.approx(0.18)
    np.testing.assert_allclose(mpp.cumulative_returns, [1.01, 1.0302])

    result = mpp * 1

    assert result is not mpp
    np.testing.assert_array_equal(result.returns, mpp.returns)
    assert result.annualized_mean == pytest.approx(0.18)
    np.testing.assert_allclose(result.cumulative_returns, [1.01, 1.0302])


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_mpp_binary_arithmetic_preserves_left_identity(
    configured_mpp: MultiPeriodPortfolio,
    operation: Callable[
        [MultiPeriodPortfolio, MultiPeriodPortfolio], MultiPeriodPortfolio
    ],
) -> None:
    """Keep left identity metadata when compatible operands have other labels."""
    left = configured_mpp
    right = left.copy()
    right.name = "right"
    right.tag = "right-tag"

    result = operation(left, right)

    _assert_same_multi_period_configuration(result, left)


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("axis", ["assets", "observations"])
def test_mpp_binary_arithmetic_rejects_later_child_identity(operation, axis):
    """Check every child, including when earlier periods are compatible."""
    X = pd.DataFrame(
        [[0.01, 0.01], [0.02, 0.02], [0.03, 0.03], [0.04, 0.04]],
        columns=["A", "B"],
        index=pd.date_range("2024-01-01", periods=4),
    )
    right_X = X.iloc[2:].copy()
    if axis == "assets":
        right_X.columns = ["B", "A"]
    else:
        right_X.index += pd.Timedelta(days=10)
    first = Portfolio(X.iloc[:2], weights=[1.0, 0.0])
    left_last = Portfolio(X.iloc[2:], weights=[1.0, 0.0])
    right_last = Portfolio(right_X, weights=[1.0, 0.0])
    left = MultiPeriodPortfolio([first, left_last])
    right = MultiPeriodPortfolio([first.copy(), right_last])
    with pytest.raises(ValueError, match=f"different `{axis}`"):
        operation(left, right)
    np.testing.assert_allclose(left.returns, [0.01, 0.02, 0.03, 0.04])
    np.testing.assert_allclose(right.returns, [0.01, 0.02, 0.03, 0.04])
    np.testing.assert_array_equal(left_last.weights, [1.0, 0.0])
    np.testing.assert_array_equal(right_last.weights, [1.0, 0.0])


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize(
    ("parameter", "other_value"),
    [
        ("risk_free_rate", 0.003),
        ("annualization_factor", 52),
        ("fitness_measures", [RiskMeasure.VARIANCE]),
        ("fitness_measures", [RiskMeasure.CVAR, PerfMeasure.MEAN]),
        ("compounded", False),
        ("sample_weight", None),
        ("sample_weight", np.full(9, 1 / 9)),
        ("min_acceptable_return", 0.004),
        ("value_at_risk_beta", 0.81),
        ("entropic_risk_measure_theta", 3),
        ("entropic_risk_measure_beta", 0.82),
        ("cvar_beta", 0.83),
        ("evar_beta", 0.84),
        ("drawdown_at_risk_beta", 0.86),
        ("cdar_beta", 0.87),
        ("edar_beta", 0.88),
    ],
)
def test_mpp_binary_arithmetic_rejects_conflicting_configuration(
    configured_mpp: MultiPeriodPortfolio,
    operation: Callable[
        [MultiPeriodPortfolio, MultiPeriodPortfolio], MultiPeriodPortfolio
    ],
    parameter: str,
    other_value: Any,
) -> None:
    """Reject binary arithmetic with incompatible measurement configuration."""
    left = configured_mpp
    right = left.copy()
    setattr(right, parameter, other_value)
    left_before = left.copy()
    right_before = right.copy()

    with pytest.raises(ValueError, match=rf"different `{parameter}`"):
        operation(left, right)

    _assert_same_multi_period_configuration(left, left_before)
    _assert_same_multi_period_configuration(right, right_before)
    for current, previous in ((left, left_before), (right, right_before)):
        for child, previous_child in zip(current, previous, strict=True):
            np.testing.assert_array_equal(child.weights, previous_child.weights)


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("left_check", [False, True])
@pytest.mark.parametrize("right_check", [False, True])
def test_mpp_binary_arithmetic_preserves_left_observation_order_check(
    configured_mpp, operation, left_check, right_check
):
    """Retain the left operand's validation preference when the flags differ."""
    left = configured_mpp
    right = left.copy()
    left.check_observations_order = left_check
    right.check_observations_order = right_check

    result = operation(left, right)

    _assert_same_multi_period_configuration(result, left)
    assert left.check_observations_order is left_check
    assert right.check_observations_order is right_check


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("left_check", [False, True])
@pytest.mark.parametrize("right_check", [False, True])
def test_mpp_binary_arithmetic_validates_result_observations(
    configured_mpp, operation, left_check, right_check
):
    """Validate the actual result according to the inherited left-hand flag."""
    left = configured_mpp
    left.check_observations_order = False
    left.portfolios = list(reversed(left.portfolios))
    right = left.copy()
    left.check_observations_order = left_check
    right.check_observations_order = right_check

    if left_check:
        with pytest.raises(
            ValueError, match="Portfolios observations should not overlap"
        ):
            operation(left, right)
    else:
        result = operation(left, right)
        np.testing.assert_array_equal(result.observations, left.observations)
        assert result.check_observations_order is False


def test_portfolio_dominate(X):
    n_assets = X.shape[1]
    for _ in range(1000):
        weights_1 = rand_weights(n=n_assets)
        weights_2 = rand_weights(n=n_assets)
        portfolio_1 = Portfolio(
            X=X,
            weights=weights_1,
            fitness_measures=[
                PerfMeasure.MEAN,
                RiskMeasure.SEMI_DEVIATION,
                RiskMeasure.MAX_DRAWDOWN,
            ],
        )
        portfolio_2 = Portfolio(
            X=X,
            weights=weights_2,
            fitness_measures=[
                PerfMeasure.MEAN,
                RiskMeasure.SEMI_DEVIATION,
                RiskMeasure.MAX_DRAWDOWN,
            ],
        )

        # Doesn't dominate itself (same front)
        assert portfolio_1.dominates(portfolio_1) is False
        assert _dominate(
            portfolio_1.fitness, portfolio_2.fitness
        ) == portfolio_1.dominates(portfolio_2)


def test_portfolio_measure(portfolio, measure):
    m = getattr(portfolio, measure.value)
    assert isinstance(m, float)
    assert not np.isnan(m)


def test_portfolio_slots(portfolio):
    for attr in portfolio._slots():
        if attr[0] == "_":
            try:
                getattr(portfolio, attr[1:])
            except AttributeError:
                pass
        getattr(portfolio, attr)


def test_portfolio_clear_cache(portfolio, periods, measure):
    if measure.is_ratio:
        r = measure.linked_risk_measure
    else:
        r = measure
    if r.is_annualized:
        r = r.non_annualized_measure
    func = getattr(mt, r.value)

    args = [
        arg if arg in Portfolio._measure_global_args else f"{r.value}_{arg}"
        for arg in args_names(func)
        if arg not in ["biased", "sample_weight"]
    ]
    args = [arg for arg in args if arg not in Portfolio._read_only_attrs]
    # default
    m = getattr(portfolio, measure.value)
    for arg in args:
        if arg == "drawdowns":
            arg = "compounded"
        if arg == "compounded":
            a = not getattr(portfolio, arg)
        else:
            a = np.random.uniform(0.2, 1)
        setattr(portfolio, arg, a)
        assert getattr(portfolio, arg) == a
        new_m = getattr(portfolio, str(measure.value))
        if measure != ExtraRiskMeasure.VALUE_AT_RISK:
            assert m != new_m
        if isinstance(measure, RatioMeasure):
            assert getattr(portfolio, measure.value) == portfolio.mean / new_m


def test_constructor_sample_weight():
    """Validate sample weights after multi-period observations are installed."""
    portfolios = _sample_weight_portfolios()
    sample_weight = np.array([0.2, 0.3, 0.5])
    expected_returns = np.concatenate([portfolio.returns for portfolio in portfolios])
    expected_mean = sample_weight @ expected_returns

    portfolio = MultiPeriodPortfolio(
        portfolios=portfolios,
        sample_weight=sample_weight,
    )

    np.testing.assert_array_equal(portfolio.sample_weight, sample_weight)
    assert portfolio.mean == pytest.approx(expected_mean)


@pytest.mark.parametrize(
    ("sample_weight", "match"),
    [
        pytest.param(
            np.array([0.5, 0.5]),
            "sample_weight must have the same length as",
            id="wrong-length",
        ),
        pytest.param(
            np.array([[0.2, 0.3, 0.5]]),
            "sample_weight must be a 1D array",
            id="wrong-dimension",
        ),
        pytest.param(
            np.ones(3),
            "sample_weight must sum to one",
            id="wrong-sum",
        ),
    ],
)
def test_constructor_sample_weight_error(sample_weight: np.ndarray, match: str):
    """Reject invalid weights after deriving multi-period observations."""
    with pytest.raises(ValueError, match=match):
        MultiPeriodPortfolio(
            portfolios=_sample_weight_portfolios(),
            sample_weight=sample_weight,
        )


def test_empty_constructor_sample_weight_error():
    """Reject nonempty sample weights for an empty multi-period portfolio."""
    with pytest.raises(ValueError, match="sample_weight must have the same length as"):
        MultiPeriodPortfolio(sample_weight=np.array([1.0]))


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("min_periods", [None, 2])
def test_rolling_measure_sample_weight_failed_period(override, min_periods):
    X = pd.DataFrame(
        {"asset": [0.1, 0.0, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7]},
        index=pd.date_range("2024-01-01", periods=8),
    )
    children = [
        Portfolio(X.iloc[:1], weights=[1.0]),
        FailedPortfolio(X.iloc[1:2]),
        Portfolio(X.iloc[2:5], weights=[1.0], sample_weight=np.array([0.1, 0.3, 0.6])),
        Portfolio(X.iloc[5:], weights=[1.0]),
    ]
    sample_weight = np.arange(1, 9, dtype=float) if override else None
    if sample_weight is not None:
        sample_weight /= sample_weight.sum()
    portfolio = MultiPeriodPortfolio(children, sample_weight=sample_weight)
    resolved_weights = portfolio.sample_weight

    expected = pd.Series(np.nan, index=portfolio.observations)
    for end in range(2, len(X)):
        returns = portfolio.returns[end - 2 : end + 1]
        weights = resolved_weights[end - 2 : end + 1]
        valid = ~np.isnan(returns)
        if valid.sum() >= (3 if min_periods is None else min_periods):
            expected.iloc[end] = np.average(returns[valid], weights=weights[valid])

    pd.testing.assert_series_equal(
        portfolio.rolling_measure(PerfMeasure.MEAN, window=3, min_periods=min_periods),
        expected,
    )


def test_portfolio_read_only(portfolio, periods):
    for attr in MultiPeriodPortfolio._read_only_attrs:
        try:
            setattr(portfolio, attr, 0)
            raise
        except AttributeError as e:
            assert str(e) == f"can't set attribute '{attr}' because it is read-only"


def test_portfolio_delete_attr(portfolio, periods):
    try:
        delattr(portfolio, "dummy")
        raise
    except AttributeError as e:
        assert str(e) == "`MultiPeriodPortfolio` object has no attribute 'dummy'"


def test_portfolio_summary(portfolio, periods):
    df = portfolio.summary(formatted=False)
    assert df.loc["Number of Portfolios"] == 3.0
    assert df.loc["Number of Failed Portfolios"] == 0
    assert df.loc["Number of Fallback Portfolios"] == 0


def test_portfolio_contribution(portfolio):
    contribution = portfolio.contribution(measure=RiskMeasure.CVAR)
    assert isinstance(contribution, pd.DataFrame)
    assert contribution.shape == (17, 3)

    contribution = portfolio.contribution(
        measure=RiskMeasure.STANDARD_DEVIATION, to_df=False
    )
    assert isinstance(contribution, list)
    assert len(contribution) == 3
    assert contribution[0].shape == (20,)

    assert portfolio.plot_contribution(measure=RiskMeasure.STANDARD_DEVIATION)


def test_weights_per_observation(portfolio):
    df = portfolio.weights_per_observation
    np.testing.assert_array_equal(df.index.values, portfolio.observations)
    assert len(df.columns) == 17
    assert len(set(df.columns)) == 17
    assert portfolio.plot_weights_per_observation()


@pytest.mark.parametrize(
    ("index", "label"),
    [
        (pd.Index([2, 5]), "2 - 5"),
        (
            pd.date_range("2024-01-02 12:00", periods=2, freq="h", tz="Europe/Paris"),
            "2024-01-02 12:00:00+01:00 - 2024-01-02 13:00:00+01:00",
        ),
        (pd.Index([]), None),
    ],
)
def test_plot_composition_period_bounds(index, label):
    child = Portfolio(pd.DataFrame({"A": 0.0}, index=index), weights=[1], name="Test")
    fig = MultiPeriodPortfolio([child]).plot_composition(use_period_labels=True)
    if label is None:
        assert fig.layout.xaxis.labelalias is None
        assert fig.layout.xaxis.title.text == "Portfolio"
    else:
        assert fig.layout.xaxis.type == "category"
        assert fig.layout.xaxis.labelalias == {"Test": label}
        assert fig.layout.xaxis.title.text == "Period"


def test_plot_composition_periods():
    X = pd.DataFrame(
        0.0, index=pd.date_range("2024-01-02", periods=4), columns=["A", "B"]
    )
    children = [
        Portfolio(X.iloc[:2], weights=[0.8, 0.2], name="Strategy"),
        Portfolio(X.iloc[2:3], weights=[0.3, 0.7], name="Strategy"),
        Portfolio(X.iloc[:2], weights=[0.5, 0.5], name="Strategy"),
        Portfolio(X.iloc[:0], weights=[0.2, 0.8], name="Empty"),
    ]
    result = MultiPeriodPortfolio(children)
    names = result.composition.columns.tolist()
    before = result.plot_composition()
    fig = result.plot_composition(use_period_labels=True)
    assert before.layout.xaxis.labelalias is None
    assert before.layout.xaxis.title.text == "Portfolio"
    assert fig.layout.xaxis.title.text == "Period"
    assert fig.layout.xaxis.labelalias == {
        names[0]: "2024-01-02 - 2024-01-03",
        names[1]: "2024-01-04",
        names[2]: "2024-01-02 - 2024-01-03",
    }
    for trace, original in zip(fig.data, before.data, strict=True):
        assert list(trace.x) == list(original.x) == names
        np.testing.assert_array_equal(trace.y, original.y)
    assert [child.name for child in result] == ["Strategy"] * 3 + ["Empty"]


def test_plot_contribution_periods():
    X = pd.DataFrame(
        [[0.01, -0.02], [0.02, 0.01], [-0.01, 0.03], [0.03, -0.01]],
        index=pd.date_range("2024-01-02", periods=4),
        columns=["A", "B"],
    )
    children = [
        Portfolio(X.iloc[:2], weights=[0.8, 0.2], name="Strategy"),
        Portfolio(X.iloc[2:4], weights=[0.3, 0.7], name="Strategy"),
    ]
    result = MultiPeriodPortfolio(children)
    names = result.composition.columns.tolist()
    before = result.plot_contribution(measure=RiskMeasure.STANDARD_DEVIATION)
    fig = result.plot_contribution(
        measure=RiskMeasure.STANDARD_DEVIATION, use_period_labels=True
    )
    assert before.layout.xaxis.labelalias is None
    assert before.layout.xaxis.title.text == "Portfolio"
    assert fig.layout.xaxis.title.text == "Period"
    assert fig.layout.xaxis.labelalias == {
        names[0]: "2024-01-02 - 2024-01-03",
        names[1]: "2024-01-04 - 2024-01-05",
    }
    for trace, original in zip(fig.data, before.data, strict=True):
        assert list(trace.x) == list(original.x) == names
        np.testing.assert_array_equal(trace.y, original.y)


@pytest.mark.parametrize("weight_drift", [False, True])
def test_weights_per_observation_preserves_failed_observations(weight_drift):
    X = pd.DataFrame(
        [[0.01, -0.02], [0.03, 0.04]],
        index=pd.date_range("2024-01-01", periods=2),
        columns=["A", "B"],
    )
    failed = FailedPortfolio(X, weight_drift=weight_drift)
    before = failed.weights_per_observation.copy(deep=True)
    portfolio = MultiPeriodPortfolio([failed])

    pd.testing.assert_frame_equal(portfolio.weights_per_observation, before)
    for trace in portfolio.plot_weights_per_observation().data:
        np.testing.assert_array_equal(trace.y, before[trace.name])
    pd.testing.assert_frame_equal(failed.weights_per_observation, before)


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize("failed_assets", [["A", "B"], ["C", "D"], []])
def test_weights_per_observation_mixed_failed_observations(weight_drift, failed_assets):
    X = pd.DataFrame(
        np.tile([[0.01, -0.02], [-0.03, 0.04]], (4, 1)),
        index=pd.date_range("2024-01-01", periods=8),
        columns=["A", "B"],
    )
    invested = Portfolio(X.iloc[:2], weights=[0.6, -0.2], weight_drift=weight_drift)
    zero_weight_portfolio = Portfolio(
        X.iloc[2:4], weights=[0.0, 0.0], weight_drift=weight_drift
    )
    failed = FailedPortfolio(
        pd.DataFrame(0.0, index=X.index[4:6], columns=failed_assets),
        weight_drift=weight_drift,
    )
    disjoint = Portfolio(
        X.iloc[6:].set_axis(["E", "F"], axis=1),
        weights=[0.25, 0.75],
        weight_drift=weight_drift,
    )
    children = [failed, zero_weight_portfolio, disjoint, invested]
    before = [p.weights_per_observation.copy(deep=True) for p in children]
    returns_before = [p.returns.copy() for p in children]
    portfolio = MultiPeriodPortfolio(children)

    result = portfolio.weights_per_observation

    assert result.index.is_monotonic_increasing
    assert len(result) == len(X)
    assert result.loc[failed.observations].isna().all().all()
    for child in (invested, zero_weight_portfolio, disjoint):
        expected = child.weights_per_observation.reindex(
            columns=result.columns, fill_value=0.0
        )
        pd.testing.assert_frame_equal(result.loc[child.observations], expected)
    for trace in portfolio.plot_weights_per_observation().data:
        np.testing.assert_array_equal(trace.x, result.index)
        np.testing.assert_array_equal(trace.y, result[trace.name])
    for child, weights, returns in zip(children, before, returns_before, strict=True):
        pd.testing.assert_frame_equal(child.weights_per_observation, weights)
        np.testing.assert_array_equal(child.returns, returns)


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_weights_per_observation_empty_columns(weight_drift, failed):
    X = pd.DataFrame(index=pd.date_range("2024-01-01", periods=2))
    child = (
        FailedPortfolio(X, weight_drift=weight_drift)
        if failed
        else Portfolio(X, weights=[], weight_drift=weight_drift)
    )
    expected = child.weights_per_observation
    pd.testing.assert_frame_equal(
        MultiPeriodPortfolio([child]).weights_per_observation, expected
    )


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize("duplicate_assets", [False, True])
def test_weights_per_observation_duplicate_labels(weight_drift, duplicate_assets):
    X = pd.DataFrame(
        [[0.01, -0.02], [0.03, 0.04], [-0.01, 0.02]],
        index=pd.Index([2, 1, 1], name="observation"),
        columns=["A", "A" if duplicate_assets else "B"],
    )
    invested = Portfolio(X, weights=[0.6, -0.2], weight_drift=weight_drift)
    failed = FailedPortfolio(X, weight_drift=weight_drift)
    portfolio = MultiPeriodPortfolio([failed, invested])
    expected = pd.concat(
        [failed.weights_per_observation, invested.weights_per_observation]
    ).sort_index()

    pd.testing.assert_frame_equal(portfolio.weights_per_observation, expected)


@pytest.mark.parametrize("weight_drift", [False, True])
def test_weights_per_observation_zero_weights(weight_drift):
    X = pd.DataFrame(
        [[0.01, -0.02], [0.03, 0.04], [-0.01, 0.02], [0.04, -0.03]],
        index=pd.date_range("2024-01-01", periods=4),
        columns=["A", "B"],
    )
    invested = Portfolio(X.iloc[:2], weights=[0.6, 0.4], weight_drift=weight_drift)
    zero_weight_portfolio = Portfolio(
        X.iloc[2:], weights=[0.0, 0.0], weight_drift=weight_drift
    )
    expected = (
        pd.concat(
            [
                zero_weight_portfolio.weights_per_observation,
                invested.weights_per_observation,
            ]
        )
        .fillna(0.0)
        .sort_index()
    )

    pd.testing.assert_frame_equal(
        MultiPeriodPortfolio([zero_weight_portfolio, invested]).weights_per_observation,
        expected,
    )


def test_weights_per_observation_no_portfolios():
    with pytest.raises(ValueError, match="No objects to concatenate"):
        _ = MultiPeriodPortfolio().weights_per_observation


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_weights_per_observation_no_observations(weight_drift, failed):
    X = pd.DataFrame(columns=["A", "B"], dtype=float)
    child = (
        FailedPortfolio(X, weight_drift=weight_drift)
        if failed
        else Portfolio(X, weights=[0.6, 0.4], weight_drift=weight_drift)
    )
    pd.testing.assert_frame_equal(
        MultiPeriodPortfolio([child]).weights_per_observation,
        child.weights_per_observation,
    )


def test_long_short_exposure():
    X = pd.DataFrame(
        np.zeros((6, 3)),
        index=pd.date_range("2024-01-01", periods=6),
        columns=["A", "B", "C"],
    )
    portfolio = MultiPeriodPortfolio(
        portfolios=[
            Portfolio(X=X.iloc[:2], weights=[0.4, -0.25, -0.15]),
            FailedPortfolio(X=X.iloc[2:4]),
            Portfolio(X=X.iloc[4:], weights=[0.1, 0.0, -0.1]),
        ]
    )

    expected = pd.DataFrame(
        {
            "Long": [0.4, 0.4, np.nan, np.nan, 0.1, 0.1],
            "Short": [-0.4, -0.4, np.nan, np.nan, -0.1, -0.1],
            "Net": [0.0, 0.0, np.nan, np.nan, 0.0, 0.0],
            "Gross": [0.8, 0.8, np.nan, np.nan, 0.2, 0.2],
        },
        index=X.index,
    )
    pd.testing.assert_frame_equal(
        portfolio.long_short_exposure,
        expected,
        check_freq=False,
    )

    fig = portfolio.plot_long_short_exposure()
    assert len(fig.data) == 4
    assert [trace.name for trace in fig.data] == ["Long", "Short", "Net", "Gross"]


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize("include_other_periods", [False, True])
def test_long_short_exposure_zero_weights(weight_drift, include_other_periods):
    X = pd.DataFrame(
        [[0.1, -0.05]] * 6,
        index=pd.date_range("2024-01-01", periods=6),
        columns=["A", "B"],
    )
    zero_weight_portfolio = Portfolio(
        X=X.iloc[:2], weights=[0.0, 0.0], weight_drift=weight_drift
    )
    portfolios = [zero_weight_portfolio]
    expected = pd.DataFrame(
        0.0, index=X.index[:2], columns=["Long", "Short", "Net", "Gross"]
    )
    if include_other_periods:
        invested = Portfolio(
            X=X.iloc[4:].rename(columns={"A": "C", "B": "D"}),
            weights=[0.6, -0.4],
            weight_drift=weight_drift,
        )
        failed = FailedPortfolio(
            X=X.iloc[2:4].rename(columns={"A": "E", "B": "F"}),
            weight_drift=weight_drift,
        )
        # Different asset universes and nonchronological input must stay aligned.
        portfolios = [invested, zero_weight_portfolio, failed]
        expected = expected.reindex(X.index)
        expected.iloc[4:] = [0.6, -0.4, 0.2, 1.0]
        if weight_drift:
            # After the first invested observation, portfolio wealth is 1.08.
            expected.iloc[5] = np.array([0.66, -0.38, 0.28, 1.04]) / 1.08

    portfolio = MultiPeriodPortfolio(portfolios)
    np.testing.assert_array_equal(zero_weight_portfolio.returns, [0.0, 0.0])
    pd.testing.assert_frame_equal(
        portfolio.long_short_exposure, expected, check_freq=False
    )
    fig = portfolio.plot_long_short_exposure()
    for trace in fig.data:
        np.testing.assert_array_equal(trace.x, expected.index.to_numpy())
        np.testing.assert_allclose(trace.y, expected[trace.name], equal_nan=True)


def test_long_short_exposure_duplicate_asset_names():
    X = pd.DataFrame(
        0.0,
        index=pd.date_range("2024-01-01", periods=2),
        columns=["A", "A", "B"],
    )
    portfolio = MultiPeriodPortfolio([Portfolio(X, weights=[0.2, 0.3, 0.0])])
    expected = pd.DataFrame(
        [[0.5, 0.0, 0.5, 0.5]] * 2,
        index=X.index,
        columns=["Long", "Short", "Net", "Gross"],
    )
    pd.testing.assert_frame_equal(
        portfolio.long_short_exposure, expected, check_freq=False
    )


def test_long_short_exposure_failed_empty_universe():
    X = pd.DataFrame(index=pd.date_range("2024-01-01", periods=2))
    portfolio = MultiPeriodPortfolio([FailedPortfolio(X)])
    expected = pd.DataFrame(
        np.nan, index=X.index, columns=["Long", "Short", "Net", "Gross"]
    )
    pd.testing.assert_frame_equal(
        portfolio.long_short_exposure, expected, check_freq=False
    )


def test_long_short_exposure_duplicate_dates():
    X = pd.DataFrame(
        0.0,
        index=pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-02"]),
        columns=["A", "B"],
    )
    portfolio = MultiPeriodPortfolio(
        [
            FailedPortfolio(X.iloc[:1]),
            Portfolio(X.iloc[1:2], weights=[0.6, -0.4]),
            Portfolio(X.iloc[2:], weights=[0.0, 0.0]),
        ]
    )
    expected = pd.DataFrame(
        [[np.nan] * 4, [0.6, -0.4, 0.2, 1.0], [0.0] * 4],
        index=X.index,
        columns=["Long", "Short", "Net", "Gross"],
    )
    exposure = portfolio.long_short_exposure
    assert exposure.index.is_monotonic_increasing
    # Rows sharing a date need not preserve their input order.
    pd.testing.assert_frame_equal(
        exposure.sort_values("Long"), expected.sort_values("Long")
    )


def test_mpp_with_failed_ptf_methods(portfolio_and_returns_with_failed_ptf, periods, X):
    portfolio, returns = portfolio_and_returns_with_failed_ptf

    assert portfolio.n_failed_portfolios == 1
    assert portfolio.n_fallback_portfolios == 0
    assert portfolio.n_observations == returns.shape[0]
    assert len(portfolio) == len(periods)
    np.testing.assert_almost_equal(returns, portfolio.returns)
    assert np.isnan(portfolio.drawdowns).any()
    assert not np.isnan(portfolio.drawdowns[-1])
    assert np.isnan(portfolio.cumulative_returns).any()
    assert not np.isnan(portfolio.cumulative_returns[-1])

    assert len(portfolio.assets) == len(periods)
    assert portfolio.composition.shape[1] == len(periods)
    assert isinstance(portfolio.cumulative_returns_df, pd.Series)
    assert isinstance(portfolio.drawdowns_df, pd.Series)
    portfolio.clear()
    assert portfolio.plot_returns()
    assert portfolio.plot_cumulative_returns()
    assert portfolio.plot_drawdowns()
    assert isinstance(portfolio.composition, pd.DataFrame)
    assert portfolio.plot_composition()
    assert isinstance(portfolio.summary(), pd.Series)
    summary = portfolio.summary(formatted=False)
    assert summary.loc["Number of Failed Portfolios"] == 1
    assert summary.loc["Number of Fallback Portfolios"] == 0
    assert not np.isnan(summary.values).any()
    assert portfolio.plot_weights_per_observation()
    contrib = portfolio.contribution(measure=RatioMeasure.SHARPE_RATIO)
    assert not np.isnan(contrib).all().all()
    assert np.isnan(contrib["failed_portfolio_1"]).all()


def test_portfolio_measure_nan(portfolio_and_returns_with_failed_ptf, measure):
    portfolio, _ = portfolio_and_returns_with_failed_ptf

    m = getattr(portfolio, measure.value)
    assert isinstance(m, float)
    assert not np.isnan(m)


def test_mpp_with_full_failed_ptf_methods(
    portfolio_and_returns_with_full_failed_ptf, periods, X
):
    portfolio, returns = portfolio_and_returns_with_full_failed_ptf

    assert portfolio.n_failed_portfolios == 3
    assert portfolio.n_fallback_portfolios == 0
    assert portfolio.n_observations == returns.shape[0]
    assert len(portfolio) == len(periods)
    np.testing.assert_almost_equal(returns, portfolio.returns)
    assert np.isnan(portfolio.drawdowns).all()
    assert np.isnan(portfolio.cumulative_returns).all()

    assert len(portfolio.assets) == len(periods)
    assert portfolio.composition.shape[1] == len(periods)
    assert isinstance(portfolio.cumulative_returns_df, pd.Series)
    assert isinstance(portfolio.drawdowns_df, pd.Series)
    portfolio.clear()
    assert portfolio.plot_returns()
    assert portfolio.plot_cumulative_returns()
    assert portfolio.plot_drawdowns()
    assert isinstance(portfolio.composition, pd.DataFrame)
    assert portfolio.plot_composition()
    assert isinstance(portfolio.summary(), pd.Series)
    summary = portfolio.summary(formatted=False)
    assert summary.loc["Number of Failed Portfolios"] == 3
    assert summary.loc["Number of Fallback Portfolios"] == 0
    assert np.isnan(summary.values[:-4]).all()
    assert portfolio.plot_weights_per_observation()
    contrib = portfolio.contribution(measure=RatioMeasure.SHARPE_RATIO)
    assert np.isnan(contrib).all().all()


def test_portfolio_measure_all_nan(portfolio_and_returns_with_full_failed_ptf, measure):
    portfolio, _ = portfolio_and_returns_with_full_failed_ptf

    m = getattr(portfolio, measure.value)
    assert isinstance(m, float)
    assert np.isnan(m)


def test_weight_dict(X, weights, portfolio_and_returns):
    portfolio, _ = portfolio_and_returns

    for i in range(len(weights)):
        np.testing.assert_almost_equal(
            [portfolio.weights_dict[f"portfolio_{i}"][x] for x in X.columns], weights[i]
        )

    for i in range(len(weights)):
        np.testing.assert_almost_equal(
            [portfolio.previous_weights_dict[f"portfolio_{i}"][x] for x in X.columns],
            weights[i - 1] if i > 0 else np.zeros(20),
        )


def test_fallback_portfolios_include_failed(prices, periods, weights):
    # Build three portfolios: one normal without fallback, one normal with fallback,
    # and one FailedPortfolio with fallback. The failed one must be included.
    portfolios = []

    # p0: normal, no fallback
    X0 = prices_to_returns(X=prices[periods[0][0] : periods[0][1]])
    p0 = Portfolio(X=X0, weights=weights[0], name="p0")
    portfolios.append(p0)

    # p1: normal, with fallback_chain
    X1 = prices_to_returns(X=prices[periods[1][0] : periods[1][1]])
    p1 = Portfolio(
        X=X1,
        weights=weights[1],
        name="p1",
        fallback_chain=[("EqualWeighted()", "success")],
    )
    portfolios.append(p1)

    # p2: failed, with fallback_chain
    X2 = prices_to_returns(X=prices[periods[2][0] : periods[2][1]])
    p2 = FailedPortfolio(
        X=X2,
        name="p2_failed",
        fallback_chain=[
            ("MeanVariance()", "solver_error"),
            ("EqualWeighted()", "success"),
        ],
    )
    portfolios.append(p2)

    mpp = MultiPeriodPortfolio(portfolios=portfolios, name="mpp_fallback")

    # failed_portfolios should only contain the FailedPortfolio
    assert mpp.n_failed_portfolios == 1
    assert mpp.failed_portfolios == [p2]

    # fallback_portfolios should include both p1 and p2 (including the failed one)
    assert mpp.n_fallback_portfolios == 2
    fps = mpp.fallback_portfolios
    assert p1 in fps and p2 in fps
    assert len(fps) == 2

    # Summary should reflect counts
    summary = mpp.summary(formatted=False)
    assert summary.loc["Number of Failed Portfolios"] == 1
    assert summary.loc["Number of Fallback Portfolios"] == 2


def _make_factor_model(asset_names, n_obs, rng):
    """Build a minimal FactorModel for attribution tests."""
    from skfolio.prior import FactorModel

    n_assets = len(asset_names)
    n_factors = 2
    factor_names = np.array(["Mom", "Val"])
    observations = pd.bdate_range("2023-01-01", periods=n_obs)

    loading = rng.standard_normal((n_assets, n_factors)) * 0.5
    A = rng.standard_normal((n_factors, n_factors))
    factor_cov = A @ A.T / n_factors
    factor_mu = rng.standard_normal(n_factors) * 0.001
    idio_cov = rng.uniform(0.001, 0.01, size=n_assets)

    factor_returns = rng.multivariate_normal(factor_mu, factor_cov, size=n_obs)
    exposures = np.tile(loading, (n_obs, 1, 1))
    exposures += rng.standard_normal(exposures.shape) * 0.05
    idio_returns = rng.standard_normal((n_obs, n_assets)) * np.sqrt(idio_cov)

    return FactorModel(
        observations=np.asarray(observations),
        asset_names=asset_names,
        factor_names=factor_names,
        factor_families=None,
        loading_matrix=loading,
        exposures=exposures,
        factor_covariance=factor_cov,
        factor_mu=factor_mu,
        factor_returns=factor_returns,
        idio_covariance=idio_cov,
        idio_mu=None,
        idio_returns=idio_returns,
        regression_weights=np.ones((n_obs, n_assets)),
        idio_variances=np.broadcast_to(idio_cov, (n_obs, n_assets)).copy(),
    )


class TestMultiPeriodPortfolioFactorAttribution:
    """Tests for MultiPeriodPortfolio.predicted_attribution and realized_attribution."""

    @pytest.fixture()
    def fm_and_mpp(self):
        """Build a factor model and a multi-period portfolio with two periods."""
        rng = np.random.default_rng(99)
        asset_names = np.array(["A", "B", "C", "D"])
        n_obs = 60

        fm = _make_factor_model(asset_names, n_obs, rng)
        obs = fm.observations

        w1 = np.array([0.4, 0.3, 0.2, 0.1])
        X1 = pd.DataFrame(
            rng.standard_normal((30, 4)) * 0.01,
            columns=asset_names,
            index=obs[:30],
        )
        ptf1 = Portfolio(X=X1, weights=w1)

        w2 = np.array([0.1, 0.2, 0.3, 0.4])
        X2 = pd.DataFrame(
            rng.standard_normal((30, 4)) * 0.01,
            columns=asset_names,
            index=obs[30:60],
        )
        ptf2 = Portfolio(X=X2, weights=w2)

        mpp = MultiPeriodPortfolio(portfolios=[ptf1, ptf2])
        return fm, mpp

    # --- predicted_attribution ---

    def test_predicted_returns_attribution(self, fm_and_mpp):
        from skfolio.attribution import Attribution

        fm, mpp = fm_and_mpp
        result = mpp.predicted_attribution(fm)
        assert isinstance(result, Attribution)

    def test_predicted_uses_last_portfolio_weights(self, fm_and_mpp):
        fm, mpp = fm_and_mpp
        result_mpp = mpp.predicted_attribution(fm)
        result_last = mpp[-1].predicted_attribution(fm)
        np.testing.assert_almost_equal(result_mpp.total.vol, result_last.total.vol)

    def test_predicted_empty_raises(self):
        mpp = MultiPeriodPortfolio()
        rng = np.random.default_rng(0)
        fm = _make_factor_model(np.array(["A"]), 10, rng)
        with pytest.raises(ValueError, match="empty"):
            mpp.predicted_attribution(fm)

    def test_predicted_last_failed_raises(self, fm_and_mpp):
        fm, mpp = fm_and_mpp
        obs = fm.observations
        failed = FailedPortfolio(
            X=pd.DataFrame(
                np.zeros((5, 4)),
                columns=["A", "B", "C", "D"],
                index=obs[55:60],
            ),
        )
        mpp_fail = MultiPeriodPortfolio(portfolios=[mpp[0], failed])
        with pytest.raises(ValueError, match="FailedPortfolio"):
            mpp_fail.predicted_attribution(fm)

    def test_predicted_asset_not_in_model_raises(self, fm_and_mpp):
        fm, _ = fm_and_mpp
        ptf = Portfolio(
            X=pd.DataFrame(
                np.zeros((10, 2)),
                columns=["UNKNOWN", "OTHER"],
                index=fm.observations[:10],
            ),
            weights=np.array([0.5, 0.5]),
        )
        mpp = MultiPeriodPortfolio(portfolios=[ptf])
        with pytest.raises(ValueError, match="not in the factor model"):
            mpp.predicted_attribution(fm)

    # --- realized_attribution ---

    def test_realized_returns_attribution(self, fm_and_mpp):
        from skfolio.attribution import Attribution

        fm, mpp = fm_and_mpp
        result = mpp.realized_attribution(fm)
        assert isinstance(result, Attribution)

    def test_drifted_realized_attribution_uses_each_child_path(self, fm_and_mpp):
        fm, mpp = fm_and_mpp
        drifted_children = [
            Portfolio(X=ptf.X, weights=ptf.weights, weight_drift=True) for ptf in mpp
        ]
        drifted = MultiPeriodPortfolio(drifted_children)

        weight_parts = []
        for portfolio in drifted_children:
            values = np.cumprod(1 + portfolio.X, axis=0) * portfolio.weights
            wealth = values.sum(axis=1)
            weight_parts.append(
                np.vstack((portfolio.weights, values[:-1]))
                / np.r_[1, wealth[:-1]][:, None]
            )
        expected = fm.realized_attribution(
            weights=np.vstack(weight_parts),
            portfolio_returns=drifted.returns,
            annualization_factor=drifted.annualization_factor,
            compute_uncertainty=True,
        )
        result = drifted.realized_attribution(fm)

        np.testing.assert_allclose(result.total.vol, expected.total.vol)
        np.testing.assert_allclose(result.total.mu_contrib, expected.total.mu_contrib)

    def test_realized_skips_failed_portfolios(self, fm_and_mpp):
        from skfolio.attribution import Attribution

        fm, mpp = fm_and_mpp
        obs = fm.observations
        failed = FailedPortfolio(
            X=pd.DataFrame(
                np.zeros((5, 4)),
                columns=["A", "B", "C", "D"],
                index=obs[25:30],
            ),
        )
        ptf1 = mpp[0]
        ptf2 = mpp[1]
        mpp_with_failed = MultiPeriodPortfolio(
            portfolios=[ptf1, failed, ptf2],
            check_observations_order=False,
        )
        result = mpp_with_failed.realized_attribution(fm)
        assert isinstance(result, Attribution)

    def test_realized_empty_raises(self):
        mpp = MultiPeriodPortfolio()
        rng = np.random.default_rng(0)
        fm = _make_factor_model(np.array(["A"]), 10, rng)
        with pytest.raises(ValueError, match="empty"):
            mpp.realized_attribution(fm)

    def test_realized_all_failed_raises(self, fm_and_mpp):
        fm, _ = fm_and_mpp
        obs = fm.observations
        failed = FailedPortfolio(
            X=pd.DataFrame(
                np.zeros((10, 4)),
                columns=["A", "B", "C", "D"],
                index=obs[:10],
            ),
        )
        mpp = MultiPeriodPortfolio(portfolios=[failed])
        with pytest.raises(ValueError, match="All child portfolios"):
            mpp.realized_attribution(fm)

    @pytest.mark.parametrize("weight_drift", [False, True])
    def test_realized_subset_assets(self, fm_and_mpp, weight_drift):
        """Child portfolios hold subsets of the factor model's assets."""
        from skfolio.attribution import Attribution

        fm, _ = fm_and_mpp
        rng = np.random.default_rng(7)
        obs = fm.observations

        ptf1 = Portfolio(
            X=pd.DataFrame(
                rng.standard_normal((30, 2)) * 0.01,
                columns=np.array(["A", "B"]),
                index=obs[:30],
            ),
            weights=np.array([0.6, 0.4]),
            weight_drift=weight_drift,
        )
        ptf2 = Portfolio(
            X=pd.DataFrame(
                rng.standard_normal((30, 2)) * 0.01,
                columns=np.array(["C", "D"]),
                index=obs[30:60],
            ),
            weights=np.array([0.5, 0.5]),
            weight_drift=weight_drift,
        )
        mpp = MultiPeriodPortfolio(portfolios=[ptf1, ptf2])
        result = mpp.realized_attribution(fm)
        assert isinstance(result, Attribution)

    def test_realized_trims_factor_model_warmup(self, fm_and_mpp):
        """Aggregated returns are restricted to the factor model overlap."""
        from skfolio.attribution import Attribution

        fm, mpp = fm_and_mpp
        fm_warmup = fm.select_observations(fm.observations[10:50])

        result = mpp.realized_attribution(fm_warmup)

        assert isinstance(result, Attribution)

    def test_realized_internal_missing_observation_raises(self, fm_and_mpp):
        """Missing dates inside the overlap remain an alignment error."""
        fm, mpp = fm_and_mpp
        observations = np.concatenate([fm.observations[:20], fm.observations[21:]])
        fm_gap = fm.select_observations(observations)

        with pytest.raises(ValueError, match="inside the overlapping"):
            mpp.realized_attribution(fm_gap)

    @pytest.mark.parametrize("weight_drift", [False, True])
    def test_realized_asset_not_in_model_raises(self, fm_and_mpp, weight_drift):
        fm, _ = fm_and_mpp
        ptf = Portfolio(
            X=pd.DataFrame(
                np.zeros((10, 2)),
                columns=["UNKNOWN", "OTHER"],
                index=fm.observations[:10],
            ),
            weights=np.array([0.5, 0.5]),
            weight_drift=weight_drift,
        )
        mpp = MultiPeriodPortfolio(portfolios=[ptf])
        with pytest.raises(ValueError, match="not in the factor model"):
            mpp.realized_attribution(fm)

    # --- rolling_realized_attribution ---

    def test_rolling_realized_returns_attribution(self, fm_and_mpp):
        from skfolio.attribution import Attribution

        fm, mpp = fm_and_mpp
        result = mpp.rolling_realized_attribution(fm, window_size=15, step=10)
        assert isinstance(result, Attribution)
        assert result.is_rolling is True

    def test_rolling_realized_window_count(self, fm_and_mpp):
        fm, mpp = fm_and_mpp
        result = mpp.rolling_realized_attribution(fm, window_size=15, step=10)
        n_obs = len(mpp.observations)
        expected = len(np.arange(0, n_obs - 15 + 1, 10))
        assert len(result.observations) == expected

    def test_rolling_realized_trims_factor_model_warmup(self, fm_and_mpp):
        """Rolling windows use only overlapping factor model observations."""
        fm, mpp = fm_and_mpp
        fm_warmup = fm.select_observations(fm.observations[5:45])

        result = mpp.rolling_realized_attribution(fm_warmup, window_size=15, step=10)

        expected = len(np.arange(0, 39 - 15 + 1, 10))
        assert len(result.observations) == expected

    def test_rolling_realized_skips_failed_portfolios(self, fm_and_mpp):
        from skfolio.attribution import Attribution

        fm, mpp = fm_and_mpp
        obs = fm.observations
        failed = FailedPortfolio(
            X=pd.DataFrame(
                np.zeros((5, 4)),
                columns=["A", "B", "C", "D"],
                index=obs[25:30],
            ),
        )
        ptf1 = mpp[0]
        ptf2 = mpp[1]
        mpp_with_failed = MultiPeriodPortfolio(
            portfolios=[ptf1, failed, ptf2],
            check_observations_order=False,
        )
        result = mpp_with_failed.rolling_realized_attribution(
            fm, window_size=15, step=10
        )
        assert isinstance(result, Attribution)

    def test_rolling_realized_empty_raises(self):
        mpp = MultiPeriodPortfolio()
        rng = np.random.default_rng(0)
        fm = _make_factor_model(np.array(["A"]), 10, rng)
        with pytest.raises(ValueError, match="empty"):
            mpp.rolling_realized_attribution(fm, window_size=5, step=2)

    def test_rolling_realized_all_failed_raises(self, fm_and_mpp):
        fm, _ = fm_and_mpp
        obs = fm.observations
        failed = FailedPortfolio(
            X=pd.DataFrame(
                np.zeros((10, 4)),
                columns=["A", "B", "C", "D"],
                index=obs[:10],
            ),
        )
        mpp = MultiPeriodPortfolio(portfolios=[failed])
        with pytest.raises(ValueError, match="All child portfolios"):
            mpp.rolling_realized_attribution(fm, window_size=5, step=2)

    def test_rolling_realized_asset_not_in_model_raises(self, fm_and_mpp):
        fm, _ = fm_and_mpp
        ptf = Portfolio(
            X=pd.DataFrame(
                np.zeros((10, 2)),
                columns=["UNKNOWN", "OTHER"],
                index=fm.observations[:10],
            ),
            weights=np.array([0.5, 0.5]),
        )
        mpp = MultiPeriodPortfolio(portfolios=[ptf])
        with pytest.raises(ValueError, match="not in the factor model"):
            mpp.rolling_realized_attribution(fm, window_size=5, step=2)

    def test_rolling_realized_decomposition_additive(self, fm_and_mpp):
        fm, mpp = fm_and_mpp
        result = mpp.rolling_realized_attribution(fm, window_size=15, step=10)
        for i in range(len(result.observations)):
            sum_vol = (
                np.sum(result.factors.vol_contrib[i])
                + result.idio.vol_contrib[i]
                + result.unattributed.vol_contrib[i]
            )
            np.testing.assert_almost_equal(sum_vol, result.total.vol[i], decimal=8)


def _two_period_portfolios(X: pd.DataFrame) -> tuple[Portfolio, Portfolio]:
    """Two non-overlapping single-period portfolios on the first 20 assets."""
    n_assets = X.shape[1]
    p_1 = Portfolio(
        X=X["2018-01":"2018-02"], weights=rand_weights(n=n_assets, seed=1), name="p_1"
    )
    p_2 = Portfolio(
        X=X["2018-03":"2018-04"], weights=rand_weights(n=n_assets, seed=2), name="p_2"
    )
    return p_1, p_2


class TestMultiPeriodPortfolioContainer:
    def test_setitem_non_portfolio_raises(self, X):
        mpp = MultiPeriodPortfolio(portfolios=list(_two_period_portfolios(X)))
        with pytest.raises(TypeError, match="Cannot set a value with type"):
            mpp[0] = 1

    def test_non_portfolio_items_raise(self):
        with pytest.raises(
            TypeError, match="`portfolios` items must be of type `Portfolio`, got int"
        ):
            MultiPeriodPortfolio(portfolios=[1])

    def test_check_observations_order_accepts_ordered_portfolios(self, X):
        p_1, p_2 = _two_period_portfolios(X)
        mpp = MultiPeriodPortfolio(portfolios=[p_1, p_2], check_observations_order=True)
        assert len(mpp) == 2

    def test_check_observations_order_rejects_overlap(self, X):
        p_1, p_2 = _two_period_portfolios(X)
        with pytest.raises(
            ValueError, match="Portfolios observations should not overlap"
        ):
            MultiPeriodPortfolio(portfolios=[p_2, p_1], check_observations_order=True)

    def test_append_checks_observations_order(self, X):
        p_1, p_2 = _two_period_portfolios(X)
        mpp = MultiPeriodPortfolio(portfolios=[p_2], check_observations_order=True)
        with pytest.raises(
            ValueError, match="Portfolios observations should not overlap"
        ):
            mpp.append(p_1)
        mpp = MultiPeriodPortfolio(portfolios=[p_1], check_observations_order=True)
        mpp.append(p_2)
        assert len(mpp) == 2


def _one_asset_period(start: str, returns: list[float]) -> Portfolio:
    """Single-asset period with daily observations starting at `start`."""
    return Portfolio(
        pd.DataFrame(
            {"asset": returns},
            index=pd.date_range(start, periods=len(returns)),
        ),
        weights=[1.0],
    )


@pytest.fixture
def inherited_mpp():
    first = _one_asset_period("2026-01-01", [0.01, 0.03])
    first.sample_weight = [0.75, 0.25]
    second = _one_asset_period("2026-01-03", [-0.02, 0.04, 0.05])
    return MultiPeriodPortfolio([first, second], check_observations_order=True)


def test_sample_weight_inheritance_and_override(inherited_mpp):
    parent = inherited_mpp
    np.testing.assert_allclose(parent.sample_weight, [0.3, 0.1, 0.2, 0.2, 0.2])
    assert not parent.sample_weight.flags.writeable
    np.testing.assert_allclose(parent.mean, parent.sample_weight @ parent.returns)
    parent.sample_weight = np.full(5, 0.2)
    assert parent.sample_weight.flags.writeable
    np.testing.assert_allclose(parent.mean, np.mean(parent.returns))
    parent.sample_weight = None
    np.testing.assert_allclose(parent.sample_weight, [0.3, 0.1, 0.2, 0.2, 0.2])
    parent[1].sample_weight = [0.1, 0.2, 0.7]
    parent.clear()
    np.testing.assert_allclose(parent.sample_weight, [0.3, 0.1, 0.06, 0.12, 0.42])
    np.testing.assert_allclose(parent.mean, parent.sample_weight @ parent.returns)


def test_inherited_weights_follow_mutations(inherited_mpp):
    parent = inherited_mpp
    _ = parent.mean
    parent.append(_one_asset_period("2026-01-06", [0.06]))
    np.testing.assert_allclose(
        parent.sample_weight, np.array([1.5, 0.5, 1, 1, 1, 1]) / 6
    )
    parent[1] = _one_asset_period("2026-01-03", [-0.03])
    np.testing.assert_allclose(parent.sample_weight, [0.375, 0.125, 0.25, 0.25])
    del parent[2]
    np.testing.assert_allclose(parent.sample_weight, [0.5, 1 / 6, 1 / 3])
    np.testing.assert_allclose(parent.mean, parent.sample_weight @ parent.returns)
    parent.portfolios = [parent[1]]
    assert parent.sample_weight is None
    parent.portfolios = []
    assert parent.sample_weight is None
    assert np.isnan(parent.mean)


def test_portfolio_list_ownership_and_atomic_assignment(inherited_mpp):
    children = list(inherited_mpp)
    parent = MultiPeriodPortfolio(children, sample_weight=np.full(5, 0.2))
    children.clear()
    assert parent.portfolios is parent.portfolios
    assert len(parent) == 2
    before = parent.returns.copy()
    before_mean = parent.mean
    with pytest.raises(ValueError, match="sample_weight"):
        parent.portfolios = [
            *parent.portfolios,
            _one_asset_period("2026-01-06", [0.06]),
        ]
    assert len(parent) == 2
    np.testing.assert_array_equal(parent.returns, before)
    assert parent.mean == before_mean
    parent.sample_weight = None
    parent.portfolios = [*parent.portfolios, _one_asset_period("2026-01-06", [0.06])]
    assert len(parent) == 3
    assert parent.n_observations == 6


def test_copy_mutation_leaves_original_unchanged(inherited_mpp):
    parent = inherited_mpp
    cached = {
        name: getattr(parent, name).copy()
        for name in ["fitness", "cumulative_returns", "drawdowns"]
    }
    duplicate = parent.copy()
    duplicate.append(_one_asset_period("2026-01-06", [0.06]))
    assert len(parent) == 2
    assert len(duplicate) == 3
    assert duplicate[0] is parent[0]
    expected = MultiPeriodPortfolio(duplicate.portfolios)
    for name, original in cached.items():
        np.testing.assert_array_equal(getattr(parent, name), original)
        np.testing.assert_array_equal(getattr(duplicate, name), getattr(expected, name))


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "operation",
    [
        copy.copy,
        copy.deepcopy,
        lambda p: pickle.loads(pickle.dumps(p)),
        operator.neg,
        lambda p: p * 2,
        lambda p: p + p,
        lambda p: p - p,
    ],
)
def test_reconstruction_preserves_weight_configuration(
    inherited_mpp, explicit, operation
):
    if explicit:
        inherited_mpp.sample_weight = np.full(5, 0.2)
    result = operation(inherited_mpp)
    assert (result._sample_weight is not None) == explicit
    np.testing.assert_array_equal(result.sample_weight, inherited_mpp.sample_weight)


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_arithmetic_rejects_mixed_inheritance_modes(inherited_mpp, operation):
    explicit = MultiPeriodPortfolio(
        inherited_mpp.portfolios,
        sample_weight=inherited_mpp.sample_weight,
        check_observations_order=True,
    )
    for left, right in [(explicit, inherited_mpp), (inherited_mpp, explicit)]:
        with pytest.raises(ValueError, match="sample_weight"):
            operation(left, right)


def test_freezing_inherited_weights_rejects_length_changes(inherited_mpp):
    inherited_mpp.sample_weight = inherited_mpp.sample_weight
    assert inherited_mpp._sample_weight is not None
    assert not inherited_mpp.sample_weight.flags.writeable
    with pytest.raises(ValueError, match="sample_weight"):
        inherited_mpp.append(_one_asset_period("2026-01-06", [0.06]))


def test_inheritance_with_empty_periods(inherited_mpp):
    empty = _one_asset_period("2026-01-01", [])
    parent = MultiPeriodPortfolio(
        [empty, inherited_mpp[0], empty], check_observations_order=True
    )
    np.testing.assert_allclose(parent.sample_weight, [0.75, 0.25])
    parent.append(empty)
    assert parent.n_observations == 2
    # Empty nested parents have a different default observation dtype.
    parent.portfolios = [MultiPeriodPortfolio(), inherited_mpp[0]]
    np.testing.assert_allclose(parent.sample_weight, [0.75, 0.25])
    assert (
        MultiPeriodPortfolio(
            [empty, empty], check_observations_order=True
        ).sample_weight
        is None
    )


def test_append_checks_overlap_after_empty_period(inherited_mpp):
    parent = inherited_mpp
    parent.append(_one_asset_period("2026-01-06", []))
    original_returns = parent.returns.copy()
    with pytest.raises(ValueError, match="should not overlap"):
        parent.append(_one_asset_period("2026-01-05", [0.06]))
    assert len(parent) == 3
    np.testing.assert_array_equal(parent.returns, original_returns)
    parent.append(_one_asset_period("2026-01-06", [0.06]))
    assert len(parent) == 4
    assert parent.n_observations == 6


def test_append_to_empty_timeline_preserves_observation_dtype():
    parent = MultiPeriodPortfolio(
        [MultiPeriodPortfolio()], check_observations_order=True
    )
    child = _one_asset_period("2026-01-01", [0.01, 0.02])
    parent.append(child)
    assert len(parent) == 2
    np.testing.assert_array_equal(parent.observations, child.observations)
    np.testing.assert_array_equal(parent.returns, child.returns)


@pytest.mark.parametrize("explicit", [False, True])
def test_weighted_measures_preserve_failed_periods(
    portfolio_and_returns_with_failed_ptf, measure, explicit
):
    parent, _ = portfolio_and_returns_with_failed_ptf
    if explicit:
        parent.sample_weight = np.full(parent.n_observations, 1 / parent.n_observations)
    else:
        for child in parent:
            child.sample_weight = np.full(
                child.n_observations, 1 / child.n_observations
            )
        parent.clear()
    assert parent.n_failed_portfolios == 1
    assert np.isnan(parent.returns).any()
    result = getattr(parent, measure.value)
    assert not np.isnan(result)


def test_failed_child_does_not_change_inherited_measures(inherited_mpp):
    parent = inherited_mpp
    before = [parent.mean, parent.variance, parent.cvar, parent.sharpe_ratio]
    failed = FailedPortfolio(
        pd.DataFrame(
            {"asset": [0.01, 0.02]}, index=pd.date_range("2026-01-06", periods=2)
        )
    )
    parent.append(failed)
    np.testing.assert_allclose(
        [parent.mean, parent.variance, parent.cvar, parent.sharpe_ratio], before
    )
    assert parent.n_observations == 7
    assert parent.n_failed_portfolios == 1
    assert np.isnan(parent.returns[-2:]).all()
    parent.portfolios = [failed]
    parent.sample_weight = [0.25, 0.75]
    assert np.isnan(parent.mean)
    assert np.isnan(parent.cvar)


class TestMultiPeriodPortfolioSampleWeightAlignment:
    """Mutations must not leave `sample_weight` misaligned (issue #334)."""

    @pytest.fixture
    def weighted_mpp(self) -> MultiPeriodPortfolio:
        return MultiPeriodPortfolio(
            portfolios=[_one_asset_period("2026-01-01", [0.01, 0.02])],
            sample_weight=[0.25, 0.75],
        )

    def test_append_misaligned_sample_weight_raises_before_mutation(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        with pytest.raises(ValueError, match="does not match the length of"):
            weighted_mpp.append(_one_asset_period("2026-01-03", [0.03, 0.04]))
        # The object is left untouched.
        assert len(weighted_mpp) == 1
        assert len(weighted_mpp.returns) == 2
        np.testing.assert_array_equal(weighted_mpp.sample_weight, [0.25, 0.75])
        assert float(weighted_mpp.mean) == pytest.approx(0.0175)

    def test_append_without_sample_weight_still_works(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        weighted_mpp.sample_weight = None
        weighted_mpp.append(_one_asset_period("2026-01-03", [0.03, 0.04]))
        assert len(weighted_mpp) == 2
        assert len(weighted_mpp.returns) == 4

    def test_append_with_matching_sample_weight_assignment_works(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        weighted_mpp.sample_weight = None
        weighted_mpp.append(_one_asset_period("2026-01-03", [0.03, 0.04]))
        weighted_mpp.sample_weight = [0.1, 0.2, 0.3, 0.4]
        np.testing.assert_array_equal(weighted_mpp.sample_weight, [0.1, 0.2, 0.3, 0.4])

    def test_delitem_misaligned_sample_weight_raises_before_mutation(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        with pytest.raises(ValueError, match="does not match the length of"):
            del weighted_mpp[0]
        assert len(weighted_mpp) == 1
        assert len(weighted_mpp.returns) == 2

    def test_setitem_different_length_raises_before_mutation(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        with pytest.raises(ValueError, match="does not match the length of"):
            weighted_mpp[0] = _one_asset_period("2026-01-01", [0.01])
        assert len(weighted_mpp.returns) == 2
        np.testing.assert_array_equal(weighted_mpp.sample_weight, [0.25, 0.75])

    def test_setitem_same_length_keeps_sample_weight(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        weighted_mpp[0] = _one_asset_period("2026-01-01", [0.05, 0.06])
        np.testing.assert_array_equal(weighted_mpp.sample_weight, [0.25, 0.75])
        assert float(weighted_mpp.mean) == pytest.approx(0.25 * 0.05 + 0.75 * 0.06)

    def test_portfolios_setter_misaligned_sample_weight_raises_before_mutation(
        self, weighted_mpp: MultiPeriodPortfolio
    ):
        with pytest.raises(ValueError, match="does not match the length of"):
            weighted_mpp.portfolios = [_one_asset_period("2026-01-01", [0.01])]
        assert len(weighted_mpp) == 1
        assert len(weighted_mpp.returns) == 2
        np.testing.assert_array_equal(weighted_mpp.sample_weight, [0.25, 0.75])


class TestMultiPeriodPortfolioArithmetic:
    @pytest.fixture
    def mpp(self, X):
        return MultiPeriodPortfolio(portfolios=list(_two_period_portfolios(X)))

    def test_neg(self, mpp):
        neg = -mpp
        assert isinstance(neg, MultiPeriodPortfolio)
        for p, q in zip(neg, mpp, strict=True):
            np.testing.assert_array_equal(p.weights, -q.weights)

    @pytest.mark.parametrize(
        "operation,expected",
        [
            (math.floor, [[-2.0, -1.0, 0.0, 2.0], [1.0, 0.0, -1.0, -2.0]]),
            (math.trunc, [[-1.0, 0.0, 0.0, 2.0], [1.0, 0.0, 0.0, -1.0]]),
        ],
        ids=["floor", "trunc"],
    )
    def test_rounding_weights(self, operation, expected):
        X = np.random.default_rng(0).normal(0, 0.01, (8, 4))
        weights = [[-1.8, -0.2, 0.2, 2.8], [1.8, 0.2, -0.2, -1.8]]
        mpp = MultiPeriodPortfolio(
            portfolios=[
                Portfolio(X=X[:4], weights=weights[0]),
                Portfolio(X=X[4:], weights=weights[1]),
            ],
            tag="rounding",
        )

        result = operation(mpp)

        assert isinstance(result, MultiPeriodPortfolio)
        assert result is not mpp
        assert result.tag == mpp.tag
        assert len(result) == 2
        for original, rounded, before, after in zip(
            mpp, result, weights, expected, strict=True
        ):
            assert isinstance(rounded, Portfolio)
            assert rounded is not original
            np.testing.assert_array_equal(original.weights, before)
            np.testing.assert_array_equal(rounded.weights, after)
            np.testing.assert_allclose(rounded.returns, original.X @ after)

    def test_add_errors(self, mpp):
        with pytest.raises(
            TypeError, match="Cannot add a MultiPeriodPortfolio with an object of type"
        ):
            _ = mpp + 1
        with pytest.raises(
            TypeError, match="Cannot add two MultiPeriodPortfolio of different sizes"
        ):
            _ = mpp + MultiPeriodPortfolio(portfolios=[mpp[0]])

    def test_sub_errors(self, mpp):
        with pytest.raises(
            TypeError,
            match="Cannot subtract a MultiPeriodPortfolio with an object of type",
        ):
            _ = mpp - 1
        with pytest.raises(
            TypeError,
            match="Cannot subtract two MultiPeriodPortfolio of different sizes",
        ):
            _ = mpp - MultiPeriodPortfolio(portfolios=[mpp[0]])

    def test_elementwise_scaling(self, mpp):
        factors = [2.0, 4.0]
        for op, expected in [
            (mpp * factors, [p.weights * f for p, f in zip(mpp, factors, strict=True)]),
            (
                mpp // factors,
                [p.weights // f for p, f in zip(mpp, factors, strict=True)],
            ),
            (mpp / factors, [p.weights / f for p, f in zip(mpp, factors, strict=True)]),
        ]:
            assert isinstance(op, MultiPeriodPortfolio)
            for p, w in zip(op, expected, strict=True):
                np.testing.assert_array_almost_equal(p.weights, w)


@pytest.mark.parametrize("weight_drift", [False, True])
def test_multi_period_dependency_exposure_history(weight_drift):
    dates = pd.date_range("2025-01-01", periods=5)
    first = Portfolio(
        X=pd.DataFrame([[0, 1], [0, 0]], index=dates[:2], columns=["B", "A"]),
        weights=[0.5, 0.5],
        weight_drift=weight_drift,
    )
    failed = FailedPortfolio(
        X=pd.DataFrame([[0, 0]], index=dates[2:3], columns=["B", "C"])
    )
    last = Portfolio(
        X=pd.DataFrame([[0.1], [0]], index=dates[3:], columns=["C"]), weights=[1]
    )
    portfolio = MultiPeriodPortfolio([first, failed, last])
    first_graph = Graph.from_edges(
        [("A", "S", 1), ("B", "S", 1)], nodes=["A", "B", "S"]
    )
    last_graph = Graph.from_edges([("C", "T", 1)], nodes=["C", "T"])
    graphs = GraphSeries(
        [first_graph, first_graph, None, last_graph, last_graph], observations=dates
    )
    history = portfolio.dependency_exposure(graphs)
    weights = np.array(
        [
            [0.5, 0.5, 0],
            [1 / 3, 2 / 3, 0] if weight_drift else [0.5, 0.5, 0],
            [np.nan, np.nan, np.nan],
            [0, 0, 1],
            [0, 0, 1],
        ]
    )
    expected = dependency_exposure(graphs, asset_names=["B", "A", "C"], weights=weights)
    pd.testing.assert_frame_equal(history, expected)
    assert history.loc[dates[2]].isna().all().all()
    assert history.loc[(dates[3], "S"), "total"] == 0
    assert history.loc[(dates[3], "T"), "total"] == 1
    snapshot = portfolio.dependency_exposure(last_graph)
    assert snapshot.loc["C", "weight"] == 1
    assert snapshot.loc["T", "direct"] == 1
    selected = portfolio.dependency_exposure(graphs, nodes=["S", "T"])
    pd.testing.assert_frame_equal(
        selected, history[history.index.get_level_values("dependency").isin(["S", "T"])]
    )


def test_multi_period_dependency_exposure_failed_last_snapshot():
    first = Portfolio(X=pd.DataFrame([[0]], index=[0], columns=["A"]), weights=[1])
    last = FailedPortfolio(X=pd.DataFrame([[0]], index=[1], columns=["B"]))
    portfolio = MultiPeriodPortfolio([first, last])
    graph = Graph.from_edges([("A", "S", 1)], nodes=["A", "S"])
    assert portfolio.dependency_exposure(graph).isna().all().all()
    history = portfolio.dependency_exposure(GraphSeries([graph, graph]))
    assert history.loc[0, "total"].notna().all()
    assert history.loc[1].isna().all().all()


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize("failed_subclass", [False, True])
def test_multi_period_dependency_exposure_missing_weights(
    weight_drift, failed_subclass
):
    class CustomFailedPortfolio(FailedPortfolio):
        pass

    returns = pd.DataFrame([[0], [0]], index=[0, 1], columns=["A"])
    missing = (
        CustomFailedPortfolio(X=returns, weight_drift=weight_drift)
        if failed_subclass
        else Portfolio(X=returns, weights=None, weight_drift=weight_drift)
    )
    last = Portfolio(X=pd.DataFrame([[0]], index=[2], columns=["B"]), weights=[1])
    portfolio = MultiPeriodPortfolio([missing, last])
    graph = Graph.from_edges([("B", "S", 1)], nodes=["B", "S"])

    history = portfolio.dependency_exposure(GraphSeries([graph] * 3))
    assert history.loc[[0, 1]].isna().all().all()
    pd.testing.assert_frame_equal(history.loc[2], last.dependency_exposure(graph))


def test_multi_period_dependency_exposure_longer_history():
    graph = Graph.from_edges([("A", "S", 1)], nodes=["A", "S"])
    first = Portfolio(X=pd.DataFrame([[0]], index=[2], columns=["A"]), weights=[0.3])
    second = Portfolio(X=pd.DataFrame([[0]], index=[1], columns=["A"]), weights=[0.7])
    portfolio = MultiPeriodPortfolio([first, second])
    graphs = GraphSeries([None, graph, graph, None])
    result = portfolio.dependency_exposure(graphs, nodes=["S"])
    assert result.index.tolist() == [(2, "S"), (1, "S")]
    np.testing.assert_array_equal(result["total"], [0.3, 0.7])


@pytest.mark.parametrize("history", [False, True])
def test_empty_multi_period_dependency_exposure(history):
    graph = Graph(np.zeros((1, 1)), nodes=["A"])
    with pytest.raises(ValueError, match="empty MultiPeriodPortfolio"):
        MultiPeriodPortfolio().dependency_exposure(
            GraphSeries([graph]) if history else graph
        )


@pytest.mark.parametrize("percentile_cutoff", [None, 1.0])
@pytest.mark.parametrize("weighted", [False, True])
def test_returns_distribution_ignores_failed_periods(
    portfolio_and_returns_with_failed_ptf, percentile_cutoff, weighted
):
    """Compare both plots with a KDE fitted to the two successful periods.

    Parameters
    ----------
    portfolio_and_returns_with_failed_ptf : tuple of MultiPeriodPortfolio and ndarray
        Portfolio with a failed middle period and its expected returns.
    percentile_cutoff : float or None
        Percentile excluded from each tail of the plot.
    weighted : bool
        Whether to assign unequal sample weights across the three periods.
    """
    portfolio, returns = portfolio_and_returns_with_failed_ptf
    valid = ~np.isnan(returns)
    sample_weight = None
    if weighted:
        sample_weight = np.arange(1, len(returns) + 1, dtype=float)
        portfolio.sample_weight = sample_weight / sample_weight.sum()
        sample_weight = sample_weight[valid]

    returns = returns[valid]
    cutoff = percentile_cutoff or 0.0
    lower, upper = np.percentile(returns, [cutoff, 100 - cutoff])
    expected_x = np.linspace(lower, upper, 500)
    expected_y = st.gaussian_kde(returns, weights=sample_weight)(expected_x)

    for obj in (portfolio, Population([portfolio])):
        trace = obj.plot_returns_distribution(percentile_cutoff).data[0]
        np.testing.assert_allclose(trace.x, expected_x)
        np.testing.assert_allclose(trace.y, expected_y)


def test_returns_distribution_without_observed_returns():
    """Failed portfolios are plotted without raising."""
    X = np.random.default_rng(0).normal(scale=0.01, size=(60, 3))
    failed = FailedPortfolio(X=X[:30])
    mpp = MultiPeriodPortfolio([failed, FailedPortfolio(X=X[30:])])
    success = Portfolio(X=X, weights=[0.3, 0.3, 0.4])

    assert len(failed.plot_returns_distribution().data[0].x) == 0
    assert len(mpp.plot_returns_distribution().data[0].x) == 0
    traces = Population([mpp, success]).plot_returns_distribution().data
    assert [len(trace.x) for trace in traces] == [0, 500]
