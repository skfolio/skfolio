from __future__ import annotations

import gc
import math
import operator
import pickle
import timeit
import tracemalloc
from copy import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import skfolio.measures as mt
from skfolio import (
    BasePortfolio,
    ExtraRiskMeasure,
    FailedPortfolio,
    MultiPeriodPortfolio,
    PerfMeasure,
    Portfolio,
    RatioMeasure,
    RiskMeasure,
)
from skfolio.containers import Graph, GraphSeries
from skfolio.datasets import load_sp500_dataset
from skfolio.optimization import MeanRisk
from skfolio.portfolio import dependency_exposure
from skfolio.portfolio._base import _MEASURES
from skfolio.pre_selection import SelectKExtremes
from skfolio.preprocessing import prices_to_returns
from skfolio.typing import FloatArray
from skfolio.utils.stats import rand_weights
from skfolio.utils.tools import args_names


@pytest.fixture(scope="module")
def X() -> pd.DataFrame:
    prices = load_sp500_dataset()
    prices = prices.loc[pd.Timestamp(2017, 1, 1) :]
    X = prices_to_returns(X=prices)
    return X


@pytest.fixture(scope="module")
def weights() -> FloatArray:
    weights = np.array(
        [
            0.12968013,
            0.09150399,
            0.12715628,
            0.0,
            0.0,
            0.05705225,
            0.0,
            0.0,
            0.1094415,
            0.30989117,
            0.0,
            0.0,
            0.09861857,
            0.0,
            0.0,
            0.00224294,
            0.06412114,
            0.0,
            0.0,
            0.01029202,
        ]
    )
    return weights


@pytest.fixture
def portfolio(X: pd.DataFrame, weights: FloatArray) -> Portfolio:
    portfolio = Portfolio(X=X, weights=weights, annualization_factor=252)
    return portfolio


@pytest.fixture(
    scope="module",
    params=list(PerfMeasure)
    + list(RiskMeasure)
    + list(RatioMeasure)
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


def _portfolio_returns(asset_returns: FloatArray, weights: FloatArray) -> FloatArray:
    r"""
    Compute the portfolio returns from its assets returns and weights.
    """
    n, m = asset_returns.shape
    returns = np.zeros(n)
    for i in range(m):
        returns += asset_returns[:, i] * weights[i]
    return returns


@pytest.fixture(scope="module")
def sample_weight(X):
    rng = np.random.default_rng(42)
    sample_weight = rng.random(len(X))
    sample_weight /= sample_weight.sum()
    return sample_weight


def test_pickle(portfolio):
    portfolio.sharpe_ratio = 5
    pickled = pickle.dumps(portfolio)
    unpickled = pickle.loads(pickled)
    assert unpickled.name == portfolio.name
    assert portfolio.sharpe_ratio != unpickled.sharpe_ratio

    mmp = MultiPeriodPortfolio(portfolios=[portfolio, portfolio])
    pickled = pickle.dumps(mmp)
    unpickled = pickle.loads(pickled)
    assert unpickled.portfolios[0].sharpe_ratio


def test_concatenate(X, weights):
    portfolios = [Portfolio(X=X, weights=weights), Portfolio(X=X, weights=weights)]
    c = np.concatenate(portfolios)
    assert c.shape == (X.shape[0] * 2,)


def test_garbage_collection(X, weights):
    def _touch(portfolio):
        _ = portfolio.returns
        _ = portfolio.standard_deviation
        _ = portfolio.fitness
        _ = portfolio.mean_absolute_deviation_ratio

    n_repeat = 50
    _touch(Portfolio(X=X, weights=weights))
    gc.collect()

    if not tracemalloc.is_tracing():
        tracemalloc.start()

    def _live_size():
        tracemalloc.clear_traces()
        baseline = tracemalloc.get_traced_memory()[0]
        portfolio = Portfolio(X=X, weights=weights)
        _touch(portfolio)
        return tracemalloc.get_traced_memory()[0] - baseline

    live = _live_size()
    assert live > 0

    gc.collect()
    tracemalloc.clear_traces()
    baseline = tracemalloc.get_traced_memory()[0]
    for _ in range(n_repeat):
        _touch(Portfolio(X=X, weights=weights))
    gc.collect()
    residual = tracemalloc.get_traced_memory()[0] - baseline

    assert residual < 2 * live
    tracemalloc.stop()


def test_portfolio_annualized(X, weights, annualization_factor):
    if annualization_factor is None:
        portfolio = Portfolio(X=X, weights=weights)
    else:
        portfolio = Portfolio(
            X=X, weights=weights, annualization_factor=annualization_factor
        )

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


@pytest.mark.parametrize("risk_free_rate", [0.0, 0.02 / 252, 0.05 / 252])
def test_portfolio_annualized_ratios_with_risk_free_rate(X, weights, risk_free_rate):
    """Test that annualized ratios scale the per-period ratio by the square root of
    the annualization factor and match the full-window rolling measure."""
    annualization_factor = 252.0
    portfolio = Portfolio(
        X=X,
        weights=weights,
        annualization_factor=annualization_factor,
        risk_free_rate=risk_free_rate,
    )

    np.testing.assert_almost_equal(
        portfolio.sharpe_ratio,
        (portfolio.mean - risk_free_rate) / portfolio.standard_deviation,
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_sharpe_ratio,
        portfolio.sharpe_ratio * np.sqrt(annualization_factor),
    )
    np.testing.assert_almost_equal(
        portfolio.annualized_sortino_ratio,
        portfolio.sortino_ratio * np.sqrt(annualization_factor),
    )

    # Over the full sample, the rolling measure equals the scalar measure.
    for measure in [
        RatioMeasure.ANNUALIZED_SHARPE_RATIO,
        RatioMeasure.ANNUALIZED_SORTINO_RATIO,
    ]:
        rolling = portfolio.rolling_measure(
            measure=measure, window=portfolio.n_observations
        )
        np.testing.assert_almost_equal(
            getattr(portfolio, str(measure.value)), rolling.iloc[-1]
        )


def test_portfolio_zero_risk_ratios():
    returns = np.array([0.0, 0.01, 0.0, 0.02, 0.0])
    portfolio = Portfolio(returns[:, None], weights=[1.0])

    with np.errstate(divide="ignore"):
        assert portfolio.calmar_ratio == np.inf
        assert portfolio.cdar_ratio == np.inf
        assert portfolio.edar_ratio == np.inf
        assert portfolio.average_drawdown_ratio == np.inf
        assert portfolio.drawdown_at_risk_ratio == np.inf
        assert portfolio.value_at_risk_ratio == np.inf
        assert portfolio.cvar_ratio == np.inf
        assert portfolio.evar_ratio == np.inf
        assert portfolio.worst_realization_ratio == np.inf


def test_portfolio_deprecated_annualized_factor(X, weights):
    with pytest.warns(FutureWarning, match="annualized_factor"):
        portfolio = Portfolio(X=X, weights=weights, annualized_factor=12)

    assert portfolio.annualization_factor == 12

    with pytest.warns(FutureWarning, match="annualized_factor"):
        assert portfolio.annualized_factor == 12

    with pytest.warns(FutureWarning, match="annualized_factor"):
        portfolio.annualized_factor = 52

    assert portfolio.annualization_factor == 52


def test_portfolio_annualization_factor_conflict(X, weights):
    with pytest.raises(ValueError, match="annualized_factor"):
        Portfolio(
            X=X,
            weights=weights,
            annualization_factor=252,
            annualized_factor=252,
        )


def test_portfolio_methods(X, weights):
    portfolio = Portfolio(X=X, weights=weights)
    returns = _portfolio_returns(asset_returns=X.to_numpy(), weights=weights)
    assert portfolio.n_observations == X.shape[0]
    assert portfolio.n_assets == X.shape[1]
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

    assert len(portfolio.nonzero_assets_index) == 10
    assert len(portfolio.nonzero_assets) == 10
    assert len(portfolio.composition) == 10
    idx = np.nonzero(weights)[0]
    np.testing.assert_almost_equal(portfolio.nonzero_assets_index, idx)
    names_1 = np.array(X.columns[idx])
    assert np.array_equal(portfolio.nonzero_assets, names_1)
    names_2 = portfolio.composition.index.to_numpy(copy=True)
    names_2.sort()
    names_1.sort()
    assert np.array_equal(names_1, names_2)
    assert isinstance(portfolio.cumulative_returns_df, pd.Series)
    assert isinstance(portfolio.drawdowns_df, pd.Series)
    portfolio.clear()
    assert portfolio.plot_returns()
    assert portfolio.plot_returns_distribution()
    assert portfolio.plot_cumulative_returns()
    assert portfolio.plot_drawdowns()
    assert portfolio.plot_rolling_measure(measure=RatioMeasure.SHARPE_RATIO, window=20)
    assert isinstance(portfolio.composition, pd.DataFrame)
    assert portfolio.plot_composition()
    assert isinstance(portfolio.summary(), pd.Series)
    assert isinstance(portfolio.summary(formatted=False), pd.Series)
    assert portfolio.get_weight(asset=portfolio.nonzero_assets[5])
    portfolio.annualization_factor = 252
    assert isinstance(portfolio.summary(), pd.Series)
    assert isinstance(portfolio.weights_dict, dict)
    assert isinstance(portfolio.previous_weights_dict, dict)


def test_portfolio_summary_with_infinite_measures():
    # Positive returns have no drawdown, so the drawdown ratios divide by zero.
    returns = np.array([[0.01], [0.02], [0.005], [0.015]])
    portfolio = Portfolio(returns, weights=[1.0])
    raw = portfolio.summary(formatted=False)
    non_finite = ~np.isfinite(raw.to_numpy(dtype=float))
    assert non_finite.any()

    formatted = portfolio.summary()
    assert formatted.index.equals(raw.index)
    for value, text in zip(raw[non_finite], formatted[non_finite], strict=True):
        assert text == str(float(value))


def test_portfolio_summary_confidence_levels():
    returns = np.array([[0.01], [-0.02], [0.005], [-0.015]])
    portfolio = Portfolio(
        returns, weights=[1.0], value_at_risk_beta=0.999, cvar_beta=0.975
    )
    labels = portfolio.summary().index
    assert "Value at Risk at 99.9%" in labels
    assert "CVaR at 97.5%" in labels
    assert "CVaR Ratio at 97.5%" in labels
    assert "CDaR at 95%" in labels


@pytest.mark.filterwarnings("error:The inplace keyword")
@pytest.mark.parametrize("name", ["portfolio", "asset", "weight"])
@pytest.mark.parametrize(
    "weights, expected_assets, expected_weights",
    [
        ([0.5, 0.0, -0.25, 0.75], ["D", "A", "C"], [0.75, 0.5, -0.25]),
        ([0.0, 0.0, 0.0, 0.0], [], []),
    ],
)
def test_portfolio_composition(name, weights, expected_assets, expected_weights):
    X = pd.DataFrame(np.arange(12).reshape(3, 4) / 100, columns=list("ABCD"))
    portfolio = Portfolio(X=X, weights=weights, name=name)
    expected = pd.DataFrame(
        {name: np.array(expected_weights, dtype=float)},
        index=pd.Index(expected_assets, name="asset"),
    )

    composition = portfolio.composition
    pd.testing.assert_frame_equal(composition, expected)
    composition.iloc[:, 0] = 0.0
    pd.testing.assert_frame_equal(portfolio.composition, expected)


def test_portfolio_plot_period_labels():
    X = pd.DataFrame(
        [[0.01, -0.02], [0.02, 0.01]],
        index=pd.date_range("2024-01-02", periods=2),
        columns=["A", "B"],
    )
    ptf = Portfolio(X=X, weights=[0.6, 0.4])
    for fig in (
        ptf.plot_composition(use_period_labels=True),
        ptf.plot_contribution(
            measure=RiskMeasure.STANDARD_DEVIATION, use_period_labels=True
        ),
    ):
        assert fig.layout.xaxis.type == "category"
        assert fig.layout.xaxis.title.text == "Period"
        assert fig.layout.xaxis.labelalias == {ptf.name: "2024-01-02 - 2024-01-03"}

    single = Portfolio(X=X.iloc[:1], weights=[0.6, 0.4], name="OneDay")
    fig_single = single.plot_composition(use_period_labels=True)
    assert fig_single.layout.xaxis.labelalias == {"OneDay": "2024-01-02"}

    empty = Portfolio(X=X.iloc[:0], weights=[0.6, 0.4], name="Empty")
    fig_empty = empty.plot_composition(use_period_labels=True)
    assert fig_empty.layout.xaxis.labelalias is None
    assert fig_empty.layout.xaxis.title.text == "Portfolio"


def test_portfolio_magic_methods(X, weights):
    n_assets = X.shape[1]
    ptf_1 = Portfolio(X=X, weights=rand_weights(n=n_assets))
    ptf_2 = Portfolio(X=X, weights=rand_weights(n=n_assets))
    assert ptf_1.n_observations == X.shape[0]
    assert ptf_1.n_assets == X.shape[1]
    ptf = ptf_1 + ptf_2
    assert np.array_equal(ptf.weights, ptf_1.weights + ptf_2.weights)
    ptf = ptf_1 - ptf_2
    assert np.array_equal(ptf.weights, ptf_1.weights - ptf_2.weights)
    ptf = -ptf_1
    assert np.array_equal(ptf.weights, -ptf_1.weights)
    ptf = ptf_1 * 2.3
    assert np.array_equal(ptf.weights, 2.3 * ptf_1.weights)
    ptf = ptf_1 / 2.3
    assert np.array_equal(ptf.weights, ptf_1.weights / 2.3)
    ptf = abs(ptf_1)
    assert np.array_equal(ptf.weights, abs(ptf_1.weights))
    ptf = round(ptf_1, 2)
    assert np.array_equal(ptf.weights, np.round(ptf_1.weights, 2))
    ptf = ptf_1 // 2
    assert np.array_equal(ptf.weights, ptf_1.weights // 2)
    ptf = math.floor(ptf_1)
    assert np.array_equal(ptf.weights, np.floor(ptf_1.weights))
    ptf = math.trunc(ptf_1)
    assert np.array_equal(ptf.weights, np.trunc(ptf_1.weights))
    assert ptf_1 == ptf_1
    assert ptf_1 != ptf_2
    assert (ptf_1 > ptf_2) is ptf_1.dominates(ptf_2)
    assert (ptf_1 < ptf_2) is ptf_2.dominates(ptf_1)


def test_portfolio_dominate(X):
    n_assets = X.shape[1]
    for _ in range(1000):
        weights_1 = rand_weights(n=n_assets)
        weights_2 = rand_weights(n=n_assets)
        portfolio_1 = Portfolio(
            weights=weights_1,
            fitness_measures=[
                PerfMeasure.MEAN,
                RiskMeasure.SEMI_DEVIATION,
                RiskMeasure.MAX_DRAWDOWN,
            ],
            X=X,
        )
        portfolio_2 = Portfolio(
            weights=weights_2,
            fitness_measures=[
                PerfMeasure.MEAN,
                RiskMeasure.SEMI_DEVIATION,
                RiskMeasure.MAX_DRAWDOWN,
            ],
            X=X,
        )
        # Doesn't dominate itself (same front)
        assert portfolio_1.dominates(portfolio_1) is False
        assert (
            np.all(portfolio_1.fitness >= portfolio_2.fitness)
            and np.any(portfolio_1.fitness > portfolio_2.fitness)
        ) == portfolio_1.dominates(portfolio_2)


def test_portfolio_metrics(portfolio, measure):
    m = getattr(portfolio, measure.value)
    assert isinstance(m, float)
    assert not np.isnan(m)


def test_portfolio_metrics_2(portfolio, measure):
    assert portfolio.sric
    assert portfolio.skew
    assert portfolio.kurtosis
    assert portfolio.diversification
    assert portfolio.effective_number_assets


def test_portfolio_effective_number_assets(portfolio):
    np.testing.assert_almost_equal(portfolio.effective_number_assets, 6.00342169912319)


def test_portfolio_sric(portfolio):
    np.testing.assert_almost_equal(portfolio.sric, -0.20309958369097764)


def test_portfolio_diversification(portfolio):
    np.testing.assert_almost_equal(portfolio.diversification, 1.4503211175631066)


@pytest.mark.parametrize("weighted", [False, True])
def test_portfolio_diversification_volatility_estimator(X, weighted):
    X = X.iloc[:24]
    sample_weight = None
    if weighted:
        sample_weight = np.random.default_rng(42).random(len(X))
        sample_weight /= sample_weight.sum()

    single_asset = Portfolio(X, weights={"AAPL": 1.0}, sample_weight=sample_weight)
    np.testing.assert_almost_equal(single_asset.diversification, 1.0)

    weights = np.full(X.shape[1], 1 / X.shape[1])
    portfolio = Portfolio(X, weights=weights, sample_weight=sample_weight)
    cov = np.cov(X, rowvar=False, aweights=sample_weight)
    expected = weights @ np.sqrt(np.diag(cov)) / np.sqrt(weights @ cov @ weights)
    np.testing.assert_almost_equal(portfolio.diversification, expected)


@pytest.mark.parametrize("weight_drift", [False, True])
def test_portfolio_diversification_missing_returns(X, weight_drift):
    X = X.iloc[:24]
    X_gaps = X.copy()
    X_gaps.iloc[::5, X.columns.get_loc("AAPL")] = np.nan
    single_asset = Portfolio(X_gaps, weights={"AAPL": 1.0}, weight_drift=weight_drift)
    np.testing.assert_almost_equal(single_asset.diversification, 1.0)

    weights = {"AAPL": 0.5, "BAC": 0.3, "KO": 0.2}
    expected = Portfolio(X, weights=weights, weight_drift=weight_drift)
    X_unlisted = X.assign(XOM=np.nan)
    portfolio = Portfolio(X_unlisted, weights=weights, weight_drift=weight_drift)
    np.testing.assert_almost_equal(portfolio.diversification, expected.diversification)


@pytest.mark.parametrize(
    "dtype", ["Float64", {"A": "Float64"}], ids=["nullable", "mixed"]
)
@pytest.mark.parametrize("with_missing", [False, True])
def test_nullable_portfolio_diversification(dtype, with_missing):
    ordinary = pd.DataFrame(
        [[0.01, 0.02], [0.03, 0.04], [0.05, 0.02]], columns=["A", "B"]
    )
    if with_missing:
        ordinary.iloc[1, 0] = np.nan
    nullable = ordinary.astype(dtype)
    original = nullable.copy(deep=True)
    weights = [0.5, 0.5]

    expected = Portfolio(X=ordinary, weights=weights)
    portfolio = Portfolio(X=nullable, weights=weights)

    np.testing.assert_allclose(portfolio.diversification, expected.diversification)
    assert portfolio.X is nullable
    pd.testing.assert_frame_equal(nullable, original)


def test_portfolio_slots(portfolio):
    for attr in portfolio._slots():
        if attr[0] == "_":
            try:
                getattr(portfolio, attr[1:])
            except AttributeError:
                pass
        getattr(portfolio, attr)


def test_copy(portfolio):
    with pytest.raises(AttributeError, match="has no attribute '_assets_names'"):
        _ = portfolio._assets_names
    _ = portfolio.nonzero_assets
    _ = copy(portfolio)


def test_portfolio_cache(portfolio, measure):
    # time for accessing cached attributes
    n = int(1e5)
    first_access_time = timeit.timeit(
        lambda: getattr(portfolio, measure.value), number=1
    )
    cached_access_time = (
        timeit.timeit(lambda: getattr(portfolio, measure.value), number=n) / n
    )
    assert first_access_time > 10 * cached_access_time


def test_portfolio_clear_cache(portfolio, measure):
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
            excess_mean = portfolio.mean - portfolio.risk_free_rate
            if measure.is_annualized:
                excess_mean *= portfolio.annualization_factor
            risk = getattr(portfolio, measure.linked_risk_measure.value)
            np.testing.assert_allclose(new_m, excess_mean / risk)


def test_portfolio_read_only(portfolio):
    for attr in Portfolio._read_only_attrs:
        with pytest.raises(
            AttributeError,
            match=f"can't set attribute '{attr}' because it is read-only",
        ):
            setattr(portfolio, attr, 0)


def test_portfolio_delete_attr(portfolio):
    with pytest.raises(
        AttributeError, match="`Portfolio` object has no attribute 'dummy'"
    ):
        delattr(portfolio, "dummy")


@pytest.mark.parametrize("min_periods", [None, 30])
def test_portfolio_rolling_measure(X, weights, min_periods):
    window = 30
    portfolio = Portfolio(X=X[:50], weights=weights, annualization_factor=252)
    ref = Portfolio(
        X=X.iloc[50 - window : 50], weights=weights, annualization_factor=252
    )

    for measure in _MEASURES:
        res = portfolio.rolling_measure(
            measure=measure, window=30, min_periods=min_periods
        )
        np.testing.assert_almost_equal(res.iloc[-1], getattr(ref, measure.value))


@pytest.mark.parametrize("min_periods", [None, 30])
def test_portfolio_rolling_measure_sample_weight(X, weights, min_periods):
    # Each rolling value must equal the measure of a portfolio built on that window
    # with its slice of the weights, renormalized. Checking the first, a middle and
    # the last window pins down the slice boundaries.
    window = 30
    n = 50
    sample_weight = np.random.default_rng(0).random(n)
    sample_weight /= sample_weight.sum()
    portfolio = Portfolio(
        X=X[:n],
        weights=weights,
        annualization_factor=252,
        sample_weight=sample_weight,
    )
    references = {}
    for end in [29, 40, 49]:
        start = end - window + 1
        window_weight = sample_weight[start : end + 1]
        references[end] = Portfolio(
            X=X.iloc[start : end + 1],
            weights=weights,
            annualization_factor=252,
            sample_weight=window_weight / window_weight.sum(),
        )

    for measure in _MEASURES:
        res = portfolio.rolling_measure(
            measure=measure, window=window, min_periods=min_periods
        )
        for end, ref in references.items():
            np.testing.assert_almost_equal(res.iloc[end], getattr(ref, measure.value))


@pytest.mark.parametrize(
    "measure", [PerfMeasure.MEAN, RiskMeasure.STANDARD_DEVIATION, RiskMeasure.CVAR]
)
def test_portfolio_rolling_measure_sample_weight_is_used(X, weights, measure):
    # With clearly non-uniform weights, a weight-aware measure must differ from the
    # unweighted result, otherwise the weights are being ignored.
    window = 30
    n = 50
    sample_weight = np.random.default_rng(1).random(n) ** 4
    sample_weight /= sample_weight.sum()
    kwargs = {"X": X[:n], "weights": weights, "annualization_factor": 252}
    weighted = Portfolio(sample_weight=sample_weight, **kwargs)
    unweighted = Portfolio(**kwargs)
    res_weighted = weighted.rolling_measure(measure=measure, window=window)
    res_unweighted = unweighted.rolling_measure(measure=measure, window=window)
    assert not np.allclose(res_weighted.dropna(), res_unweighted.dropna())


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("min_periods", [None, 2])
@pytest.mark.parametrize("zero_missing_weight", [False, True])
@pytest.mark.parametrize(
    "measure",
    [
        PerfMeasure.MEAN,
        RatioMeasure.ANNUALIZED_SHARPE_RATIO,
        RiskMeasure.CDAR,
        RatioMeasure.CALMAR_RATIO,
    ],
)
def test_rolling_measure_sample_weight_nonfinite_returns(
    missing, min_periods, zero_missing_weight, measure
):
    returns = np.array([0.1, missing, -0.2, 0.3, -0.4, 0.5])
    # Duplicate labels must not affect positional alignment after a skipped window.
    observations = np.array([2, 2, 5, 7, 7, 11])
    kwargs = {"returns": returns, "observations": observations}
    unweighted = BasePortfolio(**kwargs)
    sample_weight = np.ones(6)
    if zero_missing_weight:
        sample_weight[1] = 0
    weighted = BasePortfolio(
        sample_weight=sample_weight / sample_weight.sum(), **kwargs
    )

    # Windows containing infinities must not reach the drawdown calculation.
    with np.errstate(invalid="raise"):
        expected = unweighted.rolling_measure(
            measure, window=3, min_periods=min_periods
        )
        result = weighted.rolling_measure(measure, window=3, min_periods=min_periods)

    first_valid = 2 if np.isnan(missing) and min_periods == 2 else 4
    np.testing.assert_array_equal(result.notna(), np.arange(6) >= first_valid)
    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_rolling_measure_invalid_window(weighted, window):
    portfolio = BasePortfolio(
        returns=[0.1, -0.2, 0.3],
        observations=[0, 1, 2],
        sample_weight=np.full(3, 1 / 3) if weighted else None,
    )
    with pytest.raises(ValueError, match="window must be a positive integer"):
        portfolio.rolling_measure(PerfMeasure.MEAN, window=window)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("window", [np.int64(1), 3, np.uint32(3), np.uint64(3), 5])
@pytest.mark.parametrize("min_periods", [None, np.int64(1), np.uint64(1)])
def test_rolling_measure_window_boundaries(weighted, window, min_periods):
    returns = np.array([0.1, -0.2, 0.3])
    sample_weight = np.array([0.2, 0.3, 0.5]) if weighted else None
    portfolio = BasePortfolio(
        returns=returns, observations=[4, 4, 9], sample_weight=sample_weight
    )
    expected = pd.Series(np.nan, index=portfolio.observations)
    for end in range(window if min_periods is None else min_periods, len(returns) + 1):
        start = max(0, end - int(window))
        expected.iloc[end - 1] = np.average(
            returns[start:end],
            weights=sample_weight[start:end] if weighted else None,
        )
    pd.testing.assert_series_equal(
        portfolio.rolling_measure(
            PerfMeasure.MEAN, window=window, min_periods=min_periods
        ),
        expected,
    )


@pytest.mark.parametrize("min_periods", [0, -1, 4, 1.5, 2.0, True, np.bool_(False)])
def test_rolling_measure_invalid_min_periods(min_periods):
    portfolio = BasePortfolio(returns=[0.1, -0.2, 0.3], observations=[0, 1, 2])
    with pytest.raises(ValueError, match="min_periods must be"):
        portfolio.rolling_measure(window=3, min_periods=min_periods)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "returns", [[0.01, np.nan, 0.03], [np.nan, 0.01, 0.03], [0.01, 0.03, np.nan]]
)
def test_rolling_measure_min_periods_mean(returns, weighted):
    returns = np.array(returns)
    weights = np.array([0.2, 0.3, 0.5]) if weighted else None
    portfolio = BasePortfolio(returns, [0, 1, 2], sample_weight=weights)
    expected = np.full(3, np.nan)
    for end in range(2, 4):
        valid = ~np.isnan(returns[:end])
        if valid.sum() >= 2:
            expected[end - 1] = np.average(
                returns[:end][valid],
                weights=weights[:end][valid] if weighted else None,
            )
    np.testing.assert_allclose(
        portfolio.rolling_measure(PerfMeasure.MEAN, window=3, min_periods=2), expected
    )


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("compounded", [False, True])
def test_rolling_measure_min_periods_all_measures(weighted, compounded):
    returns = np.array([np.nan, -0.02, 0.01, np.nan, -0.03, 0.02, np.nan, 0.03])
    weights = np.arange(1, 9, dtype=float) / 36 if weighted else None
    returns.setflags(write=False)
    if weights is not None:
        weights.setflags(write=False)
    kwargs = {"compounded": compounded, "risk_free_rate": 0.001, "cvar_beta": 0.6}
    portfolio = BasePortfolio(returns, np.arange(8), sample_weight=weights, **kwargs)
    references = {}
    for end in range(3, 9):
        start = max(0, end - 5)
        window_weights = None if weights is None else weights[start:end]
        if window_weights is not None:
            window_weights = window_weights / window_weights.sum()
        references[end - 1] = BasePortfolio(
            returns[start:end],
            portfolio.observations[start:end],
            sample_weight=window_weights,
            **kwargs,
        )
    for measure in _MEASURES:
        result = portfolio.rolling_measure(measure, window=5, min_periods=2)
        assert result.iloc[:2].isna().all()
        for end, ref in references.items():
            # Equivalent weight normalizations can differ by roundoff near zero.
            np.testing.assert_allclose(
                result.iloc[end],
                ref.get_measure(measure),
                rtol=1e-12,
                atol=1e-15,
                err_msg=f"{measure.value}, window ending at {end}",
            )
        assert result.iloc[2:].notna().all()


@pytest.mark.parametrize("returns", [[], [np.nan] * 4])
def test_rolling_measure_min_periods_no_observations(returns):
    portfolio = BasePortfolio(returns, np.arange(len(returns)))
    pd.testing.assert_series_equal(
        portfolio.rolling_measure(PerfMeasure.MEAN, window=3, min_periods=1),
        pd.Series(np.nan, index=portfolio.observations),
    )


def test_rolling_measure_min_periods_zero_weights():
    portfolio = BasePortfolio(
        returns=[-0.1, np.nan, 0.3, -0.2, 0.4],
        observations=np.arange(5),
        sample_weight=[0, 0, 0, 0.25, 0.75],
    )
    np.testing.assert_allclose(
        portfolio.rolling_measure(PerfMeasure.MEAN, window=3, min_periods=2),
        [np.nan, np.nan, np.nan, -0.2, 0.25],
    )
    np.testing.assert_allclose(
        portfolio.rolling_measure(RiskMeasure.VARIANCE, window=3, min_periods=2),
        [np.nan, np.nan, np.nan, np.nan, 0.18],
    )
    np.testing.assert_allclose(
        portfolio.rolling_measure(RiskMeasure.MAX_DRAWDOWN, window=3, min_periods=2),
        [np.nan, np.nan, 0.1, 0.2, 0.2],
    )


def test_rolling_measure_zero_weight_windows():
    sample_weight = np.array([0.0, 0.0, 0.0, 0.2, 0.3, 0.5])
    sample_weight.setflags(write=False)
    portfolio = BasePortfolio(
        returns=[-0.2, 0.1, -0.4, 0.3, -0.1, 0.2],
        observations=np.arange(6),
        sample_weight=sample_weight,
    )
    np.testing.assert_allclose(
        portfolio.rolling_measure(PerfMeasure.MEAN, window=3),
        [np.nan, np.nan, np.nan, 0.3, 0.06, 0.13],
    )
    # A full-path extremum stays defined even when the local weight sum is zero.
    drawdowns = portfolio.rolling_measure(RiskMeasure.MAX_DRAWDOWN, window=3)
    assert drawdowns.iloc[2] == pytest.approx(0.5)
    np.testing.assert_array_equal(sample_weight, [0.0, 0.0, 0.0, 0.2, 0.3, 0.5])


def test_rolling_measure_uses_realized_returns_and_parameters():
    X = np.array(
        [[0.2, -0.1], [0.1, 0.4], [-0.3, 0.1], [0.05, -0.2], [0.1, 0.03], [-0.2, 0.3]]
    )
    sample_weight = np.arange(1, 7, dtype=float) / 21
    portfolio = Portfolio(
        X,
        weights=[0.6, 0.4],
        weight_drift=True,
        sample_weight=sample_weight,
        compounded=True,
        risk_free_rate=0.003,
        annualization_factor=12,
        cvar_beta=0.6,
    )
    results = {
        measure: portfolio.rolling_measure(measure, window=3)
        for measure in [
            RatioMeasure.ANNUALIZED_SHARPE_RATIO,
            RatioMeasure.CALMAR_RATIO,
            RiskMeasure.CVAR,
        ]
    }
    for end in range(3, len(X) + 1):
        returns = portfolio.returns[end - 3 : end]
        weights = sample_weight[end - 3 : end]
        excess_mean = np.average(returns, weights=weights) - 0.003
        std = np.sqrt(np.cov(returns, aweights=weights))
        wealth = np.r_[1.0, np.cumprod(1 + returns)]
        max_drawdown = -np.min(wealth / np.maximum.accumulate(wealth) - 1)
        expected = {
            RatioMeasure.ANNUALIZED_SHARPE_RATIO: excess_mean / std * np.sqrt(12),
            RatioMeasure.CALMAR_RATIO: excess_mean / max_drawdown,
            RiskMeasure.CVAR: mt.cvar(returns, beta=0.6, sample_weight=weights),
        }
        for measure, value in expected.items():
            assert results[measure].iloc[end - 1] == pytest.approx(value)


def test_portfolio_expected_returns_from_assets(X, weights):
    portfolio = Portfolio(X=X, weights=weights)
    rets = X.to_numpy()
    mus = np.mean(rets, axis=0)
    ptf_rets = _portfolio_returns(asset_returns=rets, weights=weights)
    np.testing.assert_almost_equal(
        portfolio.expected_returns_from_assets(assets_expected_returns=mus),
        np.mean(ptf_rets),
    )


def test_portfolio_variance_from_assets(X, weights):
    portfolio = Portfolio(X=X, weights=weights)
    rets = X.to_numpy()
    cov = np.cov(rets.T)
    ptf_rets = _portfolio_returns(asset_returns=rets, weights=weights)
    np.testing.assert_almost_equal(
        portfolio.variance_from_assets(assets_covariance=cov), np.var(ptf_rets)
    )


def test_portfolio_plot_cumulative_returns(portfolio):
    assert portfolio.plot_cumulative_returns()

    with pytest.raises(
        ValueError,
        match="Plotting with logarithm scaling must be done on cumulative returns",
    ):
        portfolio.plot_cumulative_returns(log_scale=True)

    portfolio.compounded = True
    assert portfolio.plot_cumulative_returns()
    assert portfolio.plot_cumulative_returns(log_scale=True)


def test_portfolio_plot_drawdowns(portfolio):
    assert portfolio.plot_drawdowns()
    portfolio.compounded = True
    assert portfolio.plot_drawdowns()


def test_portfolio_contribution(portfolio):
    contribution = portfolio.contribution(measure=RiskMeasure.CVAR, to_df=True)
    assert isinstance(contribution, pd.DataFrame)
    assert contribution.shape == (10, 1)
    assert np.isclose(contribution.sum().sum(), portfolio.cvar)

    contribution = portfolio.contribution(measure=RiskMeasure.STANDARD_DEVIATION)
    assert isinstance(contribution, np.ndarray)
    assert contribution.shape == (20,)

    assert np.isclose(np.sum(contribution), portfolio.standard_deviation)

    assert portfolio.plot_contribution(measure=RiskMeasure.STANDARD_DEVIATION)


@pytest.mark.parametrize(
    "measure",
    [
        RiskMeasure.MAX_DRAWDOWN,
        RiskMeasure.AVERAGE_DRAWDOWN,
        RiskMeasure.CDAR,
        RiskMeasure.EDAR,
        RiskMeasure.ULCER_INDEX,
    ],
)
def test_portfolio_drawdown_contribution_sums_to_measure(portfolio, measure):
    # Uncompounded drawdown measures are positively homogeneous in the weights, so
    # the contributions sum to the measure (Euler).
    contribution = portfolio.contribution(measure=measure)
    np.testing.assert_allclose(
        np.sum(contribution), getattr(portfolio, measure.value), rtol=1e-4
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("compounded", [False, True])
@pytest.mark.parametrize(
    "measure, expected, compounded_expected",
    [
        (RiskMeasure.MAX_DRAWDOWN, [0.015, 0.035], [0.01465, 0.03415]),
        (RiskMeasure.AVERAGE_DRAWDOWN, [0.0125, 0.0275], [0.012325, 0.027075]),
        (RiskMeasure.CDAR, [0.04 / 3, 0.03], [0.0131, 0.0883 / 3]),
        (RiskMeasure.EDAR, [0.01375, 0.03125], [0.0134875, 0.0306125]),
    ],
)
def test_portfolio_drawdown_contribution_weights_dtype(
    dtype, compounded, measure, expected, compounded_expected
):
    # Both observations lose money, so the final observation is the worst drawdown.
    X = np.array([[-0.02, -0.04], [-0.01, -0.03]])
    weights = np.array([0.5, 0.5], dtype=dtype)
    # CDaR's tail weights are [1/3, 2/3]. Choose EDaR's confidence from the relative
    # entropy to uniform probabilities, giving tilted probabilities [1/4, 3/4].
    edar_beta = 1 - np.exp(-(0.25 * np.log(0.5) + 0.75 * np.log(1.5)))
    portfolio = Portfolio(
        X, weights=weights, compounded=compounded, cdar_beta=0.25, edar_beta=edar_beta
    )

    np.testing.assert_allclose(
        portfolio.contribution(measure),
        compounded_expected if compounded else expected,
        rtol=1e-8,
    )
    np.testing.assert_array_equal(weights, [0.5, 0.5])
    np.testing.assert_array_equal(portfolio.weights, weights)
    assert portfolio.weights.dtype == dtype


@pytest.mark.parametrize("compounded", [False, True])
def test_portfolio_max_drawdown_contribution_sp500(X, compounded):
    X = X.loc["2020"].to_numpy()
    weights = np.full(X.shape[1], 1 / X.shape[1])
    portfolio = Portfolio(X, weights=weights, compounded=compounded)
    returns = X @ weights
    path = (
        np.r_[1.0, np.cumprod(1 + returns)]
        if compounded
        else np.r_[0.0, np.cumsum(returns)]
    )
    trough = np.argmin(portfolio.drawdowns) + 1
    peak = np.argmax(path[:trough])

    # Differentiate the return over the active peak-to-trough interval directly.
    if compounded:
        gross_returns = 1 + returns[peak:trough]
        gradient = -np.prod(gross_returns) * np.sum(
            X[peak:trough] / gross_returns[:, None], axis=0
        )
    else:
        gradient = -np.sum(X[peak:trough], axis=0)

    np.testing.assert_allclose(
        portfolio.contribution(RiskMeasure.MAX_DRAWDOWN),
        weights * gradient,
        rtol=1e-7,
    )


def test_weights_per_observation(portfolio):
    df = portfolio.weights_per_observation
    np.testing.assert_array_equal(df.index.values, portfolio.observations)
    assert len(df.columns) == 10
    np.testing.assert_array_equal(df.columns.values, portfolio.nonzero_assets)
    np.testing.assert_array_equal(
        df.values[0], portfolio.weights[portfolio.nonzero_assets_index]
    )


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_weights_per_observation_float_dtype(dtype):
    portfolio = Portfolio(
        X=pd.DataFrame([[0, 0], [0, 0]], columns=["A", "B"]),
        weights=np.array([1, 0], dtype=dtype),
    )
    expected = pd.DataFrame({"A": [1.0, 1.0]})
    pd.testing.assert_frame_equal(portfolio.weights_per_observation, expected)


def test_sample_weight(portfolio, sample_weight):
    ref = portfolio.cvar
    portfolio.sample_weight = np.ones(len(sample_weight)) / len(sample_weight)
    v1 = portfolio.cvar
    np.testing.assert_almost_equal(ref, v1)
    portfolio.sample_weight = sample_weight
    v2 = portfolio.cvar
    _ = portfolio.summary()
    assert abs(v1 - v2) > 0.001
    portfolio.sample_weight = None
    v3 = portfolio.cvar
    np.testing.assert_almost_equal(ref, v3)


def test_sample_weight_error(portfolio, sample_weight):
    with pytest.raises(ValueError, match="sample_weight must have the same length as"):
        portfolio.sample_weight = np.ones(5)

    with pytest.raises(
        ValueError,
        match=rf"sample_weight must sum to one, got {len(sample_weight)}\.0\. Normalize",
    ):
        portfolio.sample_weight = np.ones(len(sample_weight))

    with pytest.raises(ValueError, match="sample_weight must be a 1D array"):
        portfolio.sample_weight = [[1]]


@pytest.mark.parametrize(
    "weights", [[-0.1, 0.3, 0.8], [np.nan, 0.5, 0.5], [np.inf, 0, 0], [0.2j, 0.3, 0.5]]
)
def test_portfolio_rejects_invalid_probabilities(weights):
    with pytest.raises(ValueError, match="sample_weight"):
        BasePortfolio([0.1, -0.2, 0.3], [0, 1, 2], sample_weight=weights)


@pytest.mark.parametrize(
    "sample_weight",
    [
        pytest.param(np.array([0.2, 0.3, 0.5]), id="array"),
        pytest.param([0.2, 0.3, 0.5], id="list"),
    ],
)
def test_constructor_sample_weight(sample_weight):
    """Apply valid sample weights during portfolio construction."""
    returns = np.array([0.018, 0.008, 0.032])
    expected_mean = np.average(returns, weights=sample_weight)
    expected_variance = np.cov(returns, aweights=sample_weight).item()

    base_portfolio = BasePortfolio(
        returns=returns,
        observations=np.arange(returns.size, dtype=float),
        sample_weight=sample_weight,
    )
    portfolio = Portfolio(
        X=returns[:, np.newaxis],
        weights=np.array([1.0]),
        sample_weight=sample_weight,
    )

    np.testing.assert_array_equal(base_portfolio.sample_weight, sample_weight)
    np.testing.assert_array_equal(portfolio.sample_weight, sample_weight)
    assert base_portfolio.mean == pytest.approx(expected_mean)
    assert portfolio.mean == pytest.approx(expected_mean)
    assert base_portfolio.variance == pytest.approx(expected_variance)
    assert portfolio.variance == pytest.approx(expected_variance)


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
    """Reject invalid sample weights at the shared constructor boundary."""
    returns = np.array([0.018, 0.008, 0.032])

    with pytest.raises(ValueError, match=match):
        BasePortfolio(
            returns=returns,
            observations=np.arange(returns.size, dtype=float),
            sample_weight=sample_weight,
        )
    with pytest.raises(ValueError, match=match):
        Portfolio(
            X=returns[:, np.newaxis],
            weights=np.array([1.0]),
            sample_weight=sample_weight,
        )


def test_weight_dict(X, weights):
    portfolio = Portfolio(X=X, weights=weights, previous_weights=np.arange(20))
    np.testing.assert_almost_equal(
        [portfolio.weights_dict[x] for x in X.columns], weights
    )
    np.testing.assert_almost_equal(
        [portfolio.previous_weights_dict[x] for x in X.columns], np.arange(20)
    )


@pytest.mark.parametrize("weight_drift", [False, True])
@pytest.mark.parametrize(
    "weights, expected_weights, constant_returns, drifted_returns",
    [
        (
            {"A": 0.6, "B": 0.4, "C": 0.0},
            [0.4, 0.6],
            [0.18, 0.28],
            [0.18, 1.52 / 1.18 - 1],
        ),
        (
            {"A": 0.5, "B": 0.3, "C": 0.2},
            [0.3, 0.5],
            [0.14, 0.22],
            [0.14, 1.406 / 1.14 - 1],
        ),
    ],
    ids=["excluded-zero", "excluded-nonzero"],
)
def test_weight_dict_reuses_full_universe(
    weights, expected_weights, constant_returns, drifted_returns, weight_drift
):
    """Reuse full-universe weights on reordered subsets without renormalizing."""
    X = pd.DataFrame({"A": [0.1, 0.2], "B": [0.3, 0.4], "C": [0.5, 0.6]})
    original_X = X.copy(deep=True)
    original_weights = weights.copy()
    full = Portfolio(X=X, weights=weights)
    reused = full.weights_dict
    subset = X[["B", "A"]]
    portfolio = Portfolio(X=subset, weights=reused, weight_drift=weight_drift)

    np.testing.assert_array_equal(portfolio.assets, ["B", "A"])
    np.testing.assert_array_equal(portfolio.weights, expected_weights)
    # Literal labeled dot products apply without drift. With drift, wealth starts
    # at one and retains cash: the nonzero exclusion leaves 0.2 uninvested.
    expected_returns = drifted_returns if weight_drift else constant_returns
    np.testing.assert_allclose(portfolio.returns, expected_returns, rtol=1e-14)
    assert portfolio.X is subset
    pd.testing.assert_frame_equal(X, original_X)
    assert weights == original_weights
    assert reused == original_weights
    assert full.weights_dict == original_weights


@pytest.mark.parametrize(
    "weights, expected_weights, expected_returns",
    [
        ({"B": 0.5, "A": 0.5}, [0.5, 0.5], [0.2, 0.3]),
        ({"A": 0.5, "C": 0.5}, [0.5, 0.0], [0.05, 0.1]),
        ({}, [0.0, 0.0], [0.0, 0.0]),
        ({"C": 1.0}, [0.0, 0.0], [0.0, 0.0]),
        ({"B": -0.5, "A": 1.5, "C": 0.2}, [1.5, -0.5], [0.0, 0.1]),
    ],
)
def test_weight_dict_aligns_to_current_assets(
    weights, expected_weights, expected_returns
):
    """Align labels, ignore extras, and zero-fill omissions without scaling weights."""
    X = pd.DataFrame({"A": [0.1, 0.2], "B": [0.3, 0.4]})
    original_weights = weights.copy()
    portfolio = Portfolio(X=X, weights=weights)
    np.testing.assert_array_equal(portfolio.assets, ["A", "B"])
    np.testing.assert_array_equal(portfolio.weights, expected_weights)
    # These returns are explicit labeled dot products, independent of conversion.
    np.testing.assert_allclose(portfolio.returns, expected_returns, atol=1e-16)
    assert portfolio.X is X
    assert weights == original_weights


def test_portfolio_nan_handling(X, weights):
    """Test that NaN values in X are handled gracefully."""
    X_with_nan = X.to_numpy().copy()

    # Asset index 3 has zero weight, asset index 0 has non-zero weight
    assert weights[3] == 0.0
    assert weights[0] != 0.0

    # NaN in asset returns is treated as zero for portfolio return computation.
    X_nan_zero_weight = X_with_nan.copy()
    X_nan_zero_weight[5, 3] = np.nan  # Day 5, asset 3 (zero weight)
    portfolio = Portfolio(X=X_nan_zero_weight, weights=weights)
    assert not np.any(np.isnan(portfolio.returns))

    # NaN in asset with non-zero weight contributes zero for that day.
    X_nan_nonzero_weight = X_with_nan.copy()
    X_nan_nonzero_weight[10, 0] = np.nan  # Day 10, asset 0 (non-zero weight)
    portfolio = Portfolio(X=X_nan_nonzero_weight, weights=weights)
    X_expected = np.nan_to_num(X_nan_nonzero_weight, nan=0.0)
    expected_returns = weights @ X_expected.T
    assert not np.any(np.isnan(portfolio.returns))
    np.testing.assert_array_almost_equal(portfolio.returns, expected_returns)

    # Multiple NaNs on different days
    X_multi_nan = X_with_nan.copy()
    X_multi_nan[10, 0] = np.nan  # Day 10, asset 0 (non-zero weight)
    X_multi_nan[20, 1] = np.nan  # Day 20, asset 1 (non-zero weight)
    X_multi_nan[30, 3] = np.nan  # Day 30, asset 3 (zero weight) - should be ignored
    portfolio = Portfolio(X=X_multi_nan, weights=weights)
    X_expected = np.nan_to_num(X_multi_nan, nan=0.0)
    expected_returns = weights @ X_expected.T
    assert not np.any(np.isnan(portfolio.returns))
    np.testing.assert_array_almost_equal(portfolio.returns, expected_returns)

    # NaN in asset with zero weight, verify returns match clean computation
    X_nan_zero_only = X_with_nan.copy()
    X_nan_zero_only[5, 3] = np.nan
    X_nan_zero_only[15, 4] = np.nan  # Asset 4 also has zero weight
    portfolio_nan = Portfolio(X=X_nan_zero_only, weights=weights)
    portfolio_ref = Portfolio(X=X, weights=weights)
    np.testing.assert_array_almost_equal(portfolio_nan.returns, portfolio_ref.returns)


TREEMAP_GROUPS = {
    "a": ["Equity", "US"],
    "b": ["Equity", "EU"],
    "c": ["Bond", "US"],
    "d": ["Bond", "EU"],
}


@pytest.fixture
def X_treemap() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(rng.normal(0.001, 0.02, (60, 4)), columns=["a", "b", "c", "d"])


def _get_treemap_hierarchy(fig) -> list[tuple[str, str]]:
    """Return the (label, parent label) pairs of the treemap nodes."""
    trace = fig.data[0]
    label_by_id = dict(zip(trace.ids, trace.labels, strict=True))
    return [
        (label, label_by_id.get(parent, ""))
        for label, parent in zip(trace.labels, trace.parents, strict=True)
    ]


def _get_treemap_node(fig, name: str) -> dict:
    """Return the value, net weight and color of the treemap node `name`."""
    trace = fig.data[0]
    i = [node_name for node_name, _ in trace.customdata].index(name)
    return {
        "value": trace.values[i],
        "net_weight": trace.customdata[i][1],
        "color": trace.marker.colors[i],
    }


def _parse_rgb(color: str) -> tuple[float, ...]:
    return tuple(float(c) for c in color.removeprefix("rgb(")[:-1].split(","))


def test_plot_composition_treemap(X_treemap):
    ptf = Portfolio(X=X_treemap, weights=[0.4, 0.3, 0.2, 0.1], name="ptf")
    fig = ptf.plot_composition_treemap(groups=TREEMAP_GROUPS)
    trace = fig.data[0]
    assert trace.branchvalues == "total"
    assert _get_treemap_hierarchy(fig) == [
        ("ptf  100.0%", ""),
        ("Equity  70.0%", "ptf  100.0%"),
        ("US  40.0%", "Equity  70.0%"),
        ("a", "US  40.0%"),
        ("EU  30.0%", "Equity  70.0%"),
        ("b", "EU  30.0%"),
        ("Bond  30.0%", "ptf  100.0%"),
        ("US  20.0%", "Bond  30.0%"),
        ("c", "US  20.0%"),
        ("EU  10.0%", "Bond  30.0%"),
        ("d", "EU  10.0%"),
    ]
    np.testing.assert_almost_equal(
        trace.values, [1.0, 0.7, 0.4, 0.4, 0.3, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1]
    )
    assert fig.layout.title.text == "Portfolio Composition"
    assert "Gross Weight" not in trace.hovertemplate


def test_plot_composition_treemap_group_formats(X_treemap):
    ptf = Portfolio(X=X_treemap, weights=[0.4, 0.3, 0.2, 0.1])
    fig_dict = ptf.plot_composition_treemap(groups=TREEMAP_GROUPS)
    fig_array = ptf.plot_composition_treemap(
        groups=[["Equity", "Equity", "Bond", "Bond"], ["US", "EU", "US", "EU"]]
    )
    assert _get_treemap_hierarchy(fig_dict) == _get_treemap_hierarchy(fig_array)

    fig_scalar = ptf.plot_composition_treemap(
        groups={"a": "Equity", "b": "Equity", "c": "Bond", "d": "Bond"}
    )
    fig_array = ptf.plot_composition_treemap(
        groups=[["Equity", "Equity", "Bond", "Bond"]]
    )
    assert _get_treemap_hierarchy(fig_scalar) == _get_treemap_hierarchy(fig_array)


def test_plot_composition_treemap_without_groups(X_treemap):
    ptf = Portfolio(X=X_treemap, weights=[0.4, 0.3, 0.2, 0.1], name="ptf")
    fig = ptf.plot_composition_treemap()
    assert _get_treemap_hierarchy(fig) == [
        ("ptf  100.0%", ""),
        ("a", "ptf  100.0%"),
        ("b", "ptf  100.0%"),
        ("c", "ptf  100.0%"),
        ("d", "ptf  100.0%"),
    ]


def test_plot_composition_treemap_short_positions(X_treemap):
    ptf = Portfolio(X=X_treemap, weights=[0.8, 0.5, -0.2, -0.1], name="ptf")
    fig = ptf.plot_composition_treemap(groups=TREEMAP_GROUPS)

    assert _get_treemap_node(fig, "ptf")["value"] == pytest.approx(1.6)

    short = _get_treemap_node(fig, "c")
    assert short["value"] == pytest.approx(0.2)
    assert short["net_weight"] == pytest.approx(-0.2)

    bond = _get_treemap_node(fig, "Bond")
    assert bond["value"] == pytest.approx(0.3)
    assert bond["net_weight"] == pytest.approx(-0.3)
    assert ("Bond  -30.0%", "ptf  100.0%") in _get_treemap_hierarchy(fig)

    long_red, _, long_blue = _parse_rgb(_get_treemap_node(fig, "a")["color"])
    short_red, _, short_blue = _parse_rgb(short["color"])
    assert long_blue > long_red
    assert short_red > short_blue

    assert (
        "Long 130.0% | Short -30.0% | Net 100.0% | Gross 160.0%"
        in fig.layout.title.text
    )
    assert "Gross Weight" in fig.data[0].hovertemplate


def test_plot_composition_treemap_ignores_zero_weights_and_extra_assets(X_treemap):
    ptf = Portfolio(X=X_treemap, weights=[0.6, 0.4, 0.0, 0.0], name="ptf")
    groups = {"a": ["Equity", "US"], "b": ["Equity", "EU"], "e": ["Cash", "US"]}
    fig = ptf.plot_composition_treemap(groups=groups)
    assert _get_treemap_hierarchy(fig) == [
        ("ptf  100.0%", ""),
        ("Equity  100.0%", "ptf  100.0%"),
        ("US  60.0%", "Equity  100.0%"),
        ("a", "US  60.0%"),
        ("EU  40.0%", "Equity  100.0%"),
        ("b", "EU  40.0%"),
    ]


def test_plot_composition_treemap_optimization_groups(X_treemap):
    model = MeanRisk(groups=TREEMAP_GROUPS, linear_constraints=["Equity <= 0.6"])
    ptf = model.fit_predict(X_treemap)
    fig = ptf.plot_composition_treemap(groups=model.groups)
    assert _get_treemap_node(fig, "Equity")["net_weight"] <= 0.6 + 1e-6


def test_plot_composition_treemap_pre_selection(X_treemap):
    pipe = Pipeline(
        [("pre_selection", SelectKExtremes(k=2)), ("optimization", MeanRisk())]
    ).set_output(transform="pandas")
    pipe.fit(X_treemap)
    ptf = pipe.predict(X_treemap)
    fig = ptf.plot_composition_treemap(groups=TREEMAP_GROUPS)
    leaves = {label for label in fig.data[0].labels if label in TREEMAP_GROUPS}
    assert leaves == set(ptf.nonzero_assets)


def test_plot_composition_treemap_failed_portfolio(X_treemap):
    fig = FailedPortfolio(X=X_treemap).plot_composition_treemap(groups=TREEMAP_GROUPS)
    assert not fig.data[0].labels


@pytest.mark.parametrize(
    "groups,match",
    [
        (
            {"a": ["Equity"], "b": ["Equity"], "c": ["Bond"]},
            r"missing from `groups`: \['d'\]",
        ),
        (
            {"a": ["Equity", "US"], "b": ["Equity"], "c": ["Bond"], "d": ["Bond"]},
            "same number of group levels",
        ),
        ([["Equity", "Equity", "Bond"]], "array-like of shape"),
        (["Equity", "Equity", "Bond", "Bond"], "array-like of shape"),
    ],
)
def test_plot_composition_treemap_errors(X_treemap, groups, match):
    ptf = Portfolio(X=X_treemap, weights=[0.4, 0.3, 0.2, 0.1])
    with pytest.raises(ValueError, match=match):
        ptf.plot_composition_treemap(groups=groups)


class TestPortfolioFactorAttribution:
    """Tests for Portfolio.predicted_attribution and realized_attribution."""

    @pytest.fixture()
    def factor_model_and_portfolio(self):
        """Build a small synthetic factor model and a matching portfolio."""
        from skfolio.prior import FactorModel

        rng = np.random.default_rng(42)

        n_obs = 60
        n_assets = 4
        n_factors = 2
        asset_names = np.array(["A", "B", "C", "D"])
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

        fm = FactorModel(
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

        weights = np.array([0.4, 0.3, 0.2, 0.1])
        X = pd.DataFrame(
            rng.standard_normal((n_obs, n_assets)) * 0.01,
            columns=asset_names,
            index=observations,
        )
        ptf = Portfolio(X=X, weights=weights)
        return fm, ptf

    # --- predicted_attribution ---

    def test_predicted_attribution_returns_attribution(
        self, factor_model_and_portfolio
    ):
        from skfolio.attribution import Attribution

        fm, ptf = factor_model_and_portfolio
        result = ptf.predicted_attribution(fm)
        assert isinstance(result, Attribution)

    def test_predicted_attribution_uses_portfolio_annualization_factor(
        self, factor_model_and_portfolio
    ):
        fm, ptf = factor_model_and_portfolio
        result = ptf.predicted_attribution(fm)
        result_from_fm = fm.predicted_attribution(
            weights=ptf.weights, annualization_factor=ptf.annualization_factor
        )
        np.testing.assert_almost_equal(result.total.vol, result_from_fm.total.vol)

    def test_predicted_attribution_consistent_with_factor_model(
        self, factor_model_and_portfolio
    ):
        fm, ptf = factor_model_and_portfolio
        result = ptf.predicted_attribution(fm)
        result_from_fm = fm.predicted_attribution(
            weights=ptf.weights, annualization_factor=ptf.annualization_factor
        )
        np.testing.assert_almost_equal(
            result.total.mu_contrib, result_from_fm.total.mu_contrib
        )

    def test_predicted_attribution_asset_not_in_model_raises(
        self, factor_model_and_portfolio
    ):
        fm, _ = factor_model_and_portfolio
        X_bad = pd.DataFrame(
            np.zeros((60, 2)),
            columns=["UNKNOWN_1", "UNKNOWN_2"],
            index=fm.observations,
        )
        ptf_bad = Portfolio(X=X_bad, weights=np.array([0.5, 0.5]))
        with pytest.raises(ValueError, match="not in the factor model"):
            ptf_bad.predicted_attribution(fm)

    def test_predicted_attribution_subset_assets(self, factor_model_and_portfolio):
        """Portfolio holds a subset of the factor model's assets."""
        from skfolio.attribution import Attribution

        fm, _ = factor_model_and_portfolio
        X_sub = pd.DataFrame(
            np.zeros((60, 2)),
            columns=np.array(["A", "C"]),
            index=fm.observations,
        )
        ptf_sub = Portfolio(X=X_sub, weights=np.array([0.6, 0.4]))
        result = ptf_sub.predicted_attribution(fm)
        assert isinstance(result, Attribution)

    # --- realized_attribution ---

    def test_predicted_attribution_on_failed_portfolio_raises(
        self, factor_model_and_portfolio
    ):
        fm, ptf = factor_model_and_portfolio
        failed = FailedPortfolio(X=ptf.X)
        with pytest.raises(
            ValueError,
            match=r"Cannot compute factor attribution on a failed portfolio\.",
        ):
            failed.predicted_attribution(fm)

    def test_realized_attribution_observations_out_of_order_raises(
        self, factor_model_and_portfolio
    ):
        fm, ptf = factor_model_and_portfolio
        X_reversed = pd.DataFrame(
            np.asarray(ptf.X), columns=ptf.assets, index=fm.observations[::-1]
        )
        ptf_reversed = Portfolio(X=X_reversed, weights=ptf.weights)
        with pytest.raises(ValueError, match="duplicate-free subset"):
            ptf_reversed.realized_attribution(fm)

    def test_realized_attribution_returns_attribution(self, factor_model_and_portfolio):
        from skfolio.attribution import Attribution

        fm, ptf = factor_model_and_portfolio
        result = ptf.realized_attribution(fm)
        assert isinstance(result, Attribution)

    @pytest.mark.parametrize("position", [0, 20, -1])
    def test_realized_window_does_not_match_nat(
        self, factor_model_and_portfolio, position
    ):
        from dataclasses import replace

        from skfolio.portfolio._portfolio import _select_realized_observation_window

        fm, _ = factor_model_and_portfolio
        dates = (
            pd.DatetimeIndex(fm.observations).tz_localize("America/New_York").to_numpy()
        )
        dates[position] = pd.NaT
        fm = replace(fm, observations=dates)
        if position == 20:
            with pytest.raises(ValueError, match="inside the overlapping"):
                _select_realized_observation_window(observations=dates, factor_model=fm)
        else:
            positions, selected = _select_realized_observation_window(
                observations=dates, factor_model=fm
            )
            assert len(positions) == len(dates) - 1
            assert not pd.isna(selected.observations).any()

    def test_realized_attribution_auto_aligns(self, factor_model_and_portfolio):
        """Factor model covers 60 obs, portfolio only first 30."""
        fm, ptf = factor_model_and_portfolio

        X_short = pd.DataFrame(
            ptf.X[:30],
            columns=ptf.assets,
            index=fm.observations[:30],
        )
        ptf_short = Portfolio(X=X_short, weights=ptf.weights)

        result = ptf_short.realized_attribution(fm)
        from skfolio.attribution import Attribution

        assert isinstance(result, Attribution)

    def test_realized_attribution_trims_factor_model_warmup(
        self, factor_model_and_portfolio
    ):
        """Portfolio can start before the factor model realized time series."""
        fm, ptf = factor_model_and_portfolio
        fm_warmup = fm.select_observations(fm.observations[10:50])

        result = ptf.realized_attribution(fm_warmup)
        result_from_fm = fm_warmup.realized_attribution(
            weights=ptf.weights,
            portfolio_returns=ptf.returns[10:50],
            annualization_factor=ptf.annualization_factor,
            compute_uncertainty=True,
        )

        np.testing.assert_almost_equal(result.total.vol, result_from_fm.total.vol)

    def test_realized_attribution_internal_missing_observation_raises(
        self, factor_model_and_portfolio
    ):
        """Missing dates inside the overlap remain an alignment error."""
        fm, ptf = factor_model_and_portfolio
        observations = np.concatenate([fm.observations[:20], fm.observations[21:]])
        fm_gap = fm.select_observations(observations)

        with pytest.raises(ValueError, match="inside the overlapping"):
            ptf.realized_attribution(fm_gap)

    @pytest.mark.parametrize("weight_drift", [False, True])
    def test_realized_attribution_asset_not_in_model_raises(
        self, factor_model_and_portfolio, weight_drift
    ):
        fm, _ = factor_model_and_portfolio
        X_bad = pd.DataFrame(
            np.zeros((60, 2)),
            columns=["UNKNOWN_1", "UNKNOWN_2"],
            index=fm.observations,
        )
        ptf_bad = Portfolio(
            X=X_bad, weights=np.array([0.5, 0.5]), weight_drift=weight_drift
        )
        with pytest.raises(ValueError, match="not in the factor model"):
            ptf_bad.realized_attribution(fm)

    def test_realized_attribution_missing_observations_raises(
        self, factor_model_and_portfolio
    ):
        fm, ptf = factor_model_and_portfolio
        bad_dates = pd.bdate_range("2099-01-01", periods=60)
        X_bad = pd.DataFrame(
            np.asarray(ptf.X),
            columns=ptf.assets,
            index=bad_dates,
        )
        ptf_bad = Portfolio(X=X_bad, weights=ptf.weights)
        with pytest.raises(ValueError, match="not found in FactorModel"):
            ptf_bad.realized_attribution(fm)

    def test_realized_attribution_uses_portfolio_annualization_factor(
        self, factor_model_and_portfolio
    ):
        factor_model, ptf = factor_model_and_portfolio
        result = ptf.realized_attribution(factor_model)
        aligned_factor_model = factor_model.select_observations(ptf.observations)
        result_from_factor_model = aligned_factor_model.realized_attribution(
            weights=ptf.weights,
            portfolio_returns=ptf.returns,
            annualization_factor=ptf.annualization_factor,
            compute_uncertainty=True,
        )
        np.testing.assert_almost_equal(
            result.total.vol, result_from_factor_model.total.vol
        )

    def test_drifted_realized_attribution_uses_held_weights(
        self, factor_model_and_portfolio
    ):
        factor_model, ptf = factor_model_and_portfolio
        drifted = Portfolio(X=ptf.X, weights=ptf.weights, weight_drift=True)
        asset_returns = np.asarray(ptf.X)
        values = np.cumprod(1 + asset_returns, axis=0) * ptf.weights
        wealth = values.sum(axis=1)
        expected_weights = (
            np.vstack((ptf.weights, values[:-1])) / np.r_[1, wealth[:-1]][:, None]
        )

        result = drifted.realized_attribution(factor_model)
        expected = factor_model.realized_attribution(
            weights=expected_weights,
            portfolio_returns=drifted.returns,
            annualization_factor=drifted.annualization_factor,
            compute_uncertainty=True,
        )
        np.testing.assert_allclose(result.total.vol, expected.total.vol)
        np.testing.assert_allclose(result.total.mu_contrib, expected.total.mu_contrib)

        predicted = drifted.predicted_attribution(factor_model)
        target_based = factor_model.predicted_attribution(
            weights=drifted.weights,
            annualization_factor=drifted.annualization_factor,
        )
        np.testing.assert_allclose(predicted.total.vol, target_based.total.vol)

    def test_realized_attribution_compute_uncertainty_false_no_regression_inputs(
        self, factor_model_and_portfolio
    ):
        from dataclasses import replace

        from skfolio.attribution import Attribution

        fm, ptf = factor_model_and_portfolio
        fm_no_unc = replace(fm, regression_weights=None, idio_variances=None)
        result = ptf.realized_attribution(fm_no_unc, compute_uncertainty=False)
        assert isinstance(result, Attribution)
        assert result.systematic.mu_uncertainty is None

    # --- rolling_realized_attribution ---

    def test_rolling_realized_returns_attribution(self, factor_model_and_portfolio):
        from skfolio.attribution import Attribution

        fm, ptf = factor_model_and_portfolio
        result = ptf.rolling_realized_attribution(fm, window_size=20, step=10)
        assert isinstance(result, Attribution)
        assert result.is_rolling is True

    def test_rolling_realized_window_count(self, factor_model_and_portfolio):
        fm, ptf = factor_model_and_portfolio
        result = ptf.rolling_realized_attribution(fm, window_size=20, step=10)
        assert len(result.observations) > 0
        assert result.total.vol.shape[0] == len(result.observations)

    def test_rolling_realized_auto_aligns(self, factor_model_and_portfolio):
        """Factor model covers 60 obs, portfolio only first 40."""
        fm, ptf = factor_model_and_portfolio
        X_short = pd.DataFrame(
            ptf.X[:40],
            columns=ptf.assets,
            index=fm.observations[:40],
        )
        ptf_short = Portfolio(X=X_short, weights=ptf.weights)
        result = ptf_short.rolling_realized_attribution(fm, window_size=15, step=10)
        from skfolio.attribution import Attribution

        assert isinstance(result, Attribution)

    def test_rolling_realized_trims_factor_model_warmup(
        self, factor_model_and_portfolio
    ):
        """Rolling windows are computed over the overlapping realized window."""
        fm, ptf = factor_model_and_portfolio
        fm_warmup = fm.select_observations(fm.observations[5:45])

        result = ptf.rolling_realized_attribution(fm_warmup, window_size=15, step=10)

        expected = len(np.arange(0, 39 - 15 + 1, 10))
        assert len(result.observations) == expected
        np.testing.assert_array_equal(
            result.observations, fm.observations[[20, 30, 40]]
        )

    def test_rolling_realized_uses_portfolio_annualization_factor(
        self, factor_model_and_portfolio
    ):
        factor_model, ptf = factor_model_and_portfolio
        result = ptf.rolling_realized_attribution(factor_model, window_size=20, step=10)
        aligned_factor_model = factor_model.select_observations(ptf.observations)
        result_from_factor_model = aligned_factor_model.rolling_realized_attribution(
            weights=ptf.weights,
            portfolio_returns=ptf.returns,
            annualization_factor=ptf.annualization_factor,
            window_size=20,
            step=10,
            compute_uncertainty=True,
        )
        np.testing.assert_array_almost_equal(
            result.total.vol, result_from_factor_model.total.vol
        )

    def test_rolling_realized_asset_not_in_model_raises(
        self, factor_model_and_portfolio
    ):
        fm, _ = factor_model_and_portfolio
        X_bad = pd.DataFrame(
            np.zeros((60, 2)),
            columns=["UNKNOWN_1", "UNKNOWN_2"],
            index=fm.observations,
        )
        ptf_bad = Portfolio(X=X_bad, weights=np.array([0.5, 0.5]))
        with pytest.raises(ValueError, match="not in the factor model"):
            ptf_bad.rolling_realized_attribution(fm, window_size=20, step=10)

    def test_rolling_realized_failed_portfolio_raises(self, factor_model_and_portfolio):
        from skfolio.portfolio._failed_portfolio import FailedPortfolio

        fm, ptf = factor_model_and_portfolio
        failed = FailedPortfolio(X=ptf.X)
        with pytest.raises(ValueError, match="failed portfolio"):
            failed.rolling_realized_attribution(fm, window_size=20, step=10)

    def test_rolling_realized_decomposition_additive(self, factor_model_and_portfolio):
        fm, ptf = factor_model_and_portfolio
        result = ptf.rolling_realized_attribution(fm, window_size=20, step=10)
        for i in range(len(result.observations)):
            sum_vol = (
                np.sum(result.factors.vol_contrib[i])
                + result.idio.vol_contrib[i]
                + result.unattributed.vol_contrib[i]
            )
            np.testing.assert_almost_equal(sum_vol, result.total.vol[i], decimal=8)


class TestPortfolioNaNReturns:
    def test_zero_weight_nan_returns_treated_as_zero(self):
        rets = np.array([[0.01, np.nan], [0.02, np.nan], [-0.01, np.nan]])
        weights = np.array([1.0, 0.0])
        ptf = Portfolio(X=rets, weights=weights)
        np.testing.assert_array_almost_equal(ptf.returns, [0.01, 0.02, -0.01])

    def test_all_nan_with_zero_weights(self):
        rets = np.full((5, 3), np.nan)
        weights = np.zeros(3)
        ptf = Portfolio(X=rets, weights=weights)
        np.testing.assert_array_equal(ptf.returns, np.zeros(5))

    def test_mixed_nan_and_finite(self):
        rets = np.array([[0.01, np.nan, 0.03], [0.02, 0.05, np.nan]])
        weights = np.array([0.5, 0.0, 0.5])
        ptf = Portfolio(X=rets, weights=weights)
        np.testing.assert_array_almost_equal(
            ptf.returns, [0.5 * 0.01 + 0.5 * 0.03, 0.5 * 0.02]
        )

    def test_original_X_preserved_with_nan(self):
        rets = np.array([[0.01, np.nan], [0.02, np.nan]])
        original = rets.copy()
        weights = np.array([1.0, 0.0])
        ptf = Portfolio(X=rets, weights=weights)
        assert ptf.X is rets
        np.testing.assert_array_equal(rets, original)

    def test_nullable_float_returns_match_numpy_nan(self):
        """Treat nullable floating returns like ordinary floating returns."""
        observations = pd.date_range("2024-01-01", periods=3)
        columns = ["left", "right"]
        ordinary = pd.DataFrame(
            [[0.01, 0.0], [np.nan, 0.01], [0.02, 0.02]],
            index=observations,
            columns=columns,
        )
        nullable = ordinary.astype("Float64")
        weights = np.array([0.5, 0.5])
        # The missing left return contributes zero without changing either label axis.
        expected = np.array([0.005, 0.005, 0.02])

        ordinary_portfolio = Portfolio(X=ordinary, weights=weights)
        nullable_portfolio = Portfolio(X=nullable, weights=weights)

        np.testing.assert_allclose(ordinary_portfolio.returns, expected)
        np.testing.assert_allclose(nullable_portfolio.returns, expected)
        assert nullable_portfolio.assets.tolist() == columns
        np.testing.assert_array_equal(nullable_portfolio.observations, observations)
        assert nullable_portfolio.X is nullable

    def test_mixed_nullable_float_returns_match_float(self):
        """Handle nullable and NumPy-backed floating columns together."""
        observations = pd.date_range("2024-01-01", periods=3)
        X = pd.DataFrame(
            {
                "left": pd.Series(
                    [0.01, pd.NA, 0.02], index=observations, dtype="Float64"
                ),
                "right": pd.Series(
                    [0.0, 0.01, 0.02], index=observations, dtype="float64"
                ),
            }
        )

        portfolio = Portfolio(X=X, weights=np.array([0.5, 0.5]))

        np.testing.assert_allclose(portfolio.returns, [0.005, 0.005, 0.02])


class TestPortfolioValidation:
    def test_non_2d_X_with_weights_raises(self):
        # With weights, the returns conversion rejects a 1D input first.
        with pytest.raises(ValueError, match="Expected 2D array, got 1D array"):
            Portfolio(X=np.arange(5.0), weights=np.array([1.0]))

    def test_non_2d_X_without_weights_raises(self):
        with pytest.raises(ValueError, match="`X` must be a 2D array-like"):
            Portfolio(X=np.arange(5.0), weights=None)

    def test_unexpected_keyword_argument_raises(self, X, weights):
        with pytest.raises(
            TypeError,
            match=r"Portfolio.__init__\(\) got an unexpected keyword argument 'foo'",
        ):
            Portfolio(X=X, weights=weights, foo=1)

    @pytest.mark.parametrize("value", [0.05, np.float32(0.05), np.int64(1)])
    def test_scalar_previous_weights(self, X, weights, value):
        portfolio = Portfolio(X=X, weights=weights, previous_weights=value)
        np.testing.assert_array_equal(
            portfolio.previous_weights, np.full(len(weights), value)
        )
        assert portfolio.turnover == pytest.approx(np.abs(weights - value).sum())

    @pytest.mark.parametrize("value", [True, np.bool_(True), "1.0", 1 + 1j])
    def test_non_real_scalar_previous_weights(self, X, weights, value):
        with pytest.raises(ValueError, match="previous_weights"):
            Portfolio(X=X, weights=weights, previous_weights=value)

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_non_finite_scalar_previous_weights(self, X, weights, value):
        with pytest.raises(ValueError, match="previous_weights must be finite"):
            Portfolio(X=X, weights=weights, previous_weights=value)

    def test_management_fees_from_dict(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights, management_fees={"AAPL": 0.001})
        expected = np.zeros(X.shape[1])
        expected[list(X.columns).index("AAPL")] = 0.001
        np.testing.assert_array_equal(portfolio.management_fees, expected)

    def test_repr_uses_name(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights, name="my_ptf")
        assert repr(portfolio) == "<Portfolio my_ptf>"

    def test_get_weight_unknown_asset_raises(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        with pytest.raises(IndexError, match="is not a valid asset name"):
            portfolio.get_weight("NOT_AN_ASSET")


class TestPortfolioComparison:
    def test_gt_with_non_portfolio_raises(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        with pytest.raises(TypeError, match="`>` not supported between instances"):
            _ = portfolio > 1

    def test_ge_with_non_portfolio_raises(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        with pytest.raises(TypeError, match="`>=` not supported between instances"):
            _ = portfolio >= 1

    def test_ge_is_eq_or_gt(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        other = Portfolio(X=X, weights=weights * 0.5)
        assert portfolio >= Portfolio(X=X, weights=weights)
        assert (portfolio >= other) is (
            portfolio == other or portfolio.dominates(other)
        )


class TestPortfolioArithmeticIdentities:
    @pytest.mark.parametrize("operation", [operator.add, operator.sub])
    @pytest.mark.parametrize(
        "mismatch",
        ["reversed_assets", "renamed_assets", "shifted_dates", "reversed_dates"],
    )
    def test_rejects_different_identities(self, operation, mismatch):
        """Equal returns must not hide different holdings or dated observations."""
        left_X = pd.DataFrame(
            [[0.01, 0.01], [0.02, 0.02], [0.03, 0.03]],
            columns=["A", "B"],
            index=pd.date_range("2024-01-01", periods=3),
        )
        right_X = left_X.copy()
        if mismatch == "reversed_assets":
            right_X.columns = ["B", "A"]
        elif mismatch == "renamed_assets":
            right_X.columns = ["C", "D"]
        elif mismatch == "shifted_dates":
            right_X.index += pd.Timedelta(days=10)
        else:
            right_X.index = right_X.index[::-1]
        left = Portfolio(left_X, weights=[1.0, 0.0])
        right = Portfolio(right_X, weights=[1.0, 0.0])
        left_before, right_before = left_X.copy(), right_X.copy()
        # Otherwise the existing numerical X comparison could reject the fixture.
        np.testing.assert_array_equal(left_X.to_numpy(), right_X.to_numpy())
        field = "assets" if "assets" in mismatch else "observations"
        with pytest.raises(ValueError, match=f"different `{field}`"):
            operation(left, right)
        pd.testing.assert_frame_equal(left_X, left_before)
        pd.testing.assert_frame_equal(right_X, right_before)
        np.testing.assert_array_equal(left.weights, [1.0, 0.0])
        np.testing.assert_array_equal(right.weights, [1.0, 0.0])

    @pytest.mark.parametrize("operation", [operator.add, operator.sub])
    @pytest.mark.parametrize(
        "representation",
        [
            "frame",
            "array",
            "mixed_defaults",
            "nullable",
            "nan_asset",
            "pd_na_asset",
            "nat_date",
            "axis_names",
            "timezones",
            "tuple_assets",
        ],
    )
    def test_preserves_matching_identities(self, operation, representation):
        """Retain native label equality and independent portfolio returns."""
        X = pd.DataFrame(
            [[0.01, 0.03], [0.02, -0.01], [0.04, 0.02]],
            columns=["A", "B"],
            index=pd.date_range("2024-01-01", periods=3),
        )
        if representation == "array":
            X = X.to_numpy()
        elif representation == "mixed_defaults":
            X.columns = ["x0", "x1"]
            X.index = pd.RangeIndex(3)
        elif representation == "nullable":
            X = X.astype("Float64")
        elif representation == "nan_asset":
            X.columns = [np.nan, "B"]
        elif representation == "pd_na_asset":
            X.columns = pd.Index([pd.NA, "B"], dtype=object)
        elif representation == "nat_date":
            X.index = [pd.Timestamp("2024-01-01"), pd.NaT, pd.Timestamp("2024-01-03")]
        elif representation == "timezones":
            X.index = X.index.tz_localize("UTC")
        elif representation == "tuple_assets":
            X.columns = pd.MultiIndex.from_tuples([("sector", "A"), ("sector", "B")])
        other_X = X.copy()
        if representation == "mixed_defaults":
            other_X = X.to_numpy()
        elif representation == "axis_names":
            other_X.index.name = "other dates"
            other_X.columns.name = "other assets"
        elif representation == "timezones":
            other_X.index = other_X.index.tz_convert("America/New_York")
        left = Portfolio(X, weights=[0.25, 0.75], name="left")
        right = Portfolio(other_X, weights=[0.75, 0.25], name="right")
        result = operation(left, right)
        expected = (
            [0.04, 0.01, 0.06] if operation is operator.add else [0.01, -0.015, -0.01]
        )
        np.testing.assert_allclose(result.returns, expected, atol=1e-15)
        assert result.mean == pytest.approx(np.mean(expected), abs=1e-15)
        pd.testing.assert_index_equal(pd.Index(result.assets), pd.Index(left.assets))
        np.testing.assert_array_equal(result.observations, left.observations)
        assert result.name == "left"

    @pytest.mark.parametrize("operation", [operator.add, operator.sub])
    @pytest.mark.parametrize("mismatch", ["reversed_assets", "renamed_assets"])
    def test_rejects_different_assets_with_dict_previous_weights(
        self, operation, mismatch
    ):
        """Report mismatched assets before comparing named previous_weights."""
        left_X = pd.DataFrame(
            [[0.01, 0.01], [0.02, 0.02]],
            columns=["A", "B"],
            index=pd.date_range("2024-01-01", periods=2),
        )
        right_X = left_X.copy()
        if mismatch == "reversed_assets":
            right_X.columns = ["B", "A"]
            right_prev = {"A": 0.5}
        else:
            right_X.columns = ["C", "D"]
            right_prev = {"C": 0.5}
        left = Portfolio(left_X, weights=[1.0, 0.0], previous_weights={"A": 0.5})
        right = Portfolio(right_X, weights=[1.0, 0.0], previous_weights=right_prev)
        with pytest.raises(ValueError, match="different `assets`"):
            operation(left, right)


class TestPortfolioArithmeticErrors:
    @pytest.fixture
    def portfolio(self, X, weights):
        return Portfolio(X=X, weights=weights)

    def test_add_non_portfolio_raises(self, portfolio):
        with pytest.raises(
            TypeError, match="Cannot add a Portfolio with an object of type"
        ):
            _ = portfolio + 1

    def test_add_portfolios_with_different_parameters_raises(self, portfolio, X):
        other = Portfolio(X=X, weights=portfolio.weights, risk_free_rate=0.01)
        with pytest.raises(
            ValueError,
            match="Cannot combine two Portfolios with different `risk_free_rate`",
        ):
            _ = portfolio + other

    def test_sub_non_portfolio_raises(self, portfolio):
        with pytest.raises(
            TypeError, match="Cannot add a Portfolio with an object of type"
        ):
            _ = portfolio - 1

    def test_sub_portfolios_with_different_parameters_raises(self, portfolio, X):
        other = Portfolio(X=X, weights=portfolio.weights, risk_free_rate=0.01)
        with pytest.raises(
            ValueError,
            match="Cannot combine two Portfolios with different `risk_free_rate`",
        ):
            _ = portfolio - other

    def test_mul_non_number_raises(self, portfolio):
        with pytest.raises(
            TypeError, match="Portfolio can only be multiplied by a number"
        ):
            _ = portfolio * "2"

    def test_floordiv_non_number_raises(self, portfolio):
        with pytest.raises(
            TypeError, match="Portfolio can only be floor divided by a number"
        ):
            _ = portfolio // "2"

    def test_truediv_non_number_raises(self, portfolio):
        with pytest.raises(
            TypeError, match="Portfolio can only be divided by a number"
        ):
            _ = portfolio / "2"


class TestPortfolioMeasures:
    def test_fitness_measures_setter_validation(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        with pytest.raises(
            TypeError, match="`fitness_measures` must be a non-empty list of Measure"
        ):
            portfolio.fitness_measures = []
        with pytest.raises(
            TypeError, match="`fitness_measures` must be a non-empty list of Measure"
        ):
            portfolio.fitness_measures = PerfMeasure.MEAN
        with pytest.raises(
            TypeError, match="`fitness_measures` must be a list of Measure"
        ):
            portfolio.fitness_measures = [PerfMeasure.MEAN, "variance"]

    def test_measures_df(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        df = portfolio.measures_df
        expected_index = [
            m.value for enum in (PerfMeasure, RiskMeasure, RatioMeasure) for m in enum
        ]
        assert list(df.columns) == ["measures"]
        assert list(df.index) == expected_index
        assert df.loc["mean", "measures"] == portfolio.mean

    def test_get_measure_with_non_measure_raises(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        with pytest.raises(ValueError, match=r"mean is not a Measure\."):
            portfolio.get_measure("mean")

    def test_get_measure_failure_warns_and_returns_nan(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        portfolio.value_at_risk_beta = "not a number"
        with pytest.warns(
            UserWarning, match="Unable to calculate the portfolio 'value_at_risk'"
        ):
            value = portfolio.get_measure(ExtraRiskMeasure.VALUE_AT_RISK)
        assert np.isnan(value)

    def test_plot_returns_distribution_with_percentile_cutoff(self, X, weights):
        portfolio = Portfolio(X=X, weights=weights)
        fig = portfolio.plot_returns_distribution(percentile_cutoff=1.0)
        x = np.asarray(fig.data[0].x)
        assert x.min() >= np.percentile(portfolio.returns, 1.0) - 1e-12
        assert x.max() <= np.percentile(portfolio.returns, 99.0) + 1e-12


def test_failed_portfolio_floor_and_trunc_are_copies(X):
    # A failed portfolio has no weights to round, so both return a plain copy.
    failed = FailedPortfolio(X=X)
    for result in (math.floor(failed), math.trunc(failed)):
        assert isinstance(result, FailedPortfolio)
        assert result is not failed


@pytest.mark.parametrize("weight_drift", [False, True])
def test_portfolio_dependency_exposure_snapshot_and_history(weight_drift):
    returns = pd.DataFrame(
        [[1.0, 0], [0, 0], [0, 0]],
        columns=["A", "B"],
        index=pd.date_range("2025-01-02", periods=3),
    )
    portfolio = Portfolio(X=returns, weights=[0.5, 0.5], weight_drift=weight_drift)
    graph = Graph.from_edges([("A", "S", 1), ("B", "T", 1)], nodes=["A", "B", "S", "T"])
    unrelated_graph = Graph(np.zeros((1, 1)), nodes=["outside_window"])
    dates = pd.date_range("2025-01-01", periods=5)
    graphs = GraphSeries(
        [unrelated_graph, graph, graph, graph, unrelated_graph], observations=dates
    )
    snapshot = portfolio.dependency_exposure(graph)
    assert snapshot.loc["S", "total"] == 0.5
    history = portfolio.dependency_exposure(graphs)
    held_weights = (
        np.array([[0.5, 0.5], [2 / 3, 1 / 3], [2 / 3, 1 / 3]])
        if weight_drift
        else np.full((3, 2), 0.5)
    )
    expected = dependency_exposure(
        GraphSeries([graph] * 3, observations=returns.index),
        asset_names=["A", "B"],
        weights=held_weights,
    )
    pd.testing.assert_frame_equal(history, expected)
    assert "outside_window" not in history.index.get_level_values("dependency")
    selected = portfolio.dependency_exposure(graphs, nodes=["S"])
    pd.testing.assert_frame_equal(selected, history.loc[(slice(None), ["S"]), :])


@pytest.mark.parametrize("zone", ["America/New_York", "Asia/Tokyo"])
@pytest.mark.parametrize("multi_period", [False, True])
def test_timezone_aware_dependency_exposure(tmp_path, zone, multi_period):
    dates = pd.date_range("2024-03-09", periods=5, tz=zone)
    returns = pd.DataFrame(0.0, index=dates[1:-1], columns=["A", "B"])
    if multi_period:
        portfolio = MultiPeriodPortfolio(
            [
                Portfolio(X=returns.iloc[:1], weights=[0.4, 0.6]),
                Portfolio(X=returns.iloc[1:], weights=[0.4, 0.6]),
            ]
        )
    else:
        portfolio = Portfolio(X=returns, weights=[0.4, 0.6])
    graph = Graph.from_edges([("A", "S", 1)], nodes=["A", "B", "S"])
    graphs = GraphSeries([graph] * len(dates), observations=dates)
    graphs.save(tmp_path / "graphs")
    history = portfolio.dependency_exposure(GraphSeries.load(tmp_path / "graphs"))
    supplier = history.xs("S", level="dependency")
    assert supplier.index.equals(returns.index)
    np.testing.assert_allclose(supplier["total"], 0.4)
    utc_graphs = GraphSeries([graph] * len(dates), observations=dates.tz_convert("UTC"))
    np.testing.assert_array_equal(portfolio.dependency_exposure(utc_graphs), history)
    naive_graphs = GraphSeries(
        [graph] * len(dates), observations=dates.tz_localize(None)
    )
    with pytest.raises(ValueError, match="absent from GraphSeries"):
        portfolio.dependency_exposure(naive_graphs)


def test_portfolio_dependency_exposure_includes_small_positions():
    portfolio = Portfolio(
        X=pd.DataFrame([[0, 0], [0, 0]], columns=["A", "B"]), weights=[1 - 1e-8, 1e-8]
    )
    graph = Graph.from_edges([("B", "S", 1)], nodes=["A", "B", "S"])
    assert portfolio.dependency_exposure(graph).loc["S", "total"] == 1e-8
    history = portfolio.dependency_exposure(GraphSeries([graph, graph]))
    np.testing.assert_array_equal(
        history.xs("S", level="dependency")["total"], [1e-8, 1e-8]
    )
    missing_graph = Graph(np.zeros((1, 1)), nodes=["A"])
    with pytest.raises(ValueError, match="B"):
        portfolio.dependency_exposure(missing_graph)


def test_portfolio_dependency_exposure_observation_alignment():
    graph = Graph.from_edges([("A", "S", 1)], nodes=["A", "S"])
    other = Graph.from_edges([("A", "T", 1)], nodes=["A", "T"])
    portfolio = Portfolio(
        X=pd.DataFrame([[0], [0]], index=[2, 2], columns=["A"]), weights=[1]
    )
    repeated = portfolio.dependency_exposure(
        GraphSeries([graph, other], observations=[2, 2])
    )
    np.testing.assert_array_equal(repeated["total"], [1, 1, 0, 1, 0, 1])
    unique = portfolio.dependency_exposure(
        GraphSeries([other, graph], observations=[3, 2])
    )
    np.testing.assert_array_equal(unique["total"], [1, 1, 1, 1])
    with pytest.raises(ValueError, match="must be unique"):
        portfolio.dependency_exposure(GraphSeries([graph] * 3, observations=[1, 2, 2]))
    with pytest.raises(ValueError, match="absent from GraphSeries"):
        portfolio.dependency_exposure(GraphSeries([graph, graph], observations=[1, 3]))


def test_failed_portfolio_dependency_exposure():
    failed = FailedPortfolio(X=pd.DataFrame([[0], [0]], columns=["A"]))
    graph = Graph.from_edges([("A", "S", 1)], nodes=["A", "S"])
    assert failed.dependency_exposure(graph).isna().all().all()
    assert failed.dependency_exposure(GraphSeries([graph, graph])).isna().all().all()


def test_dependency_exposure_truncates_missing_observations():
    portfolio = Portfolio(
        X=pd.DataFrame(0, index=range(100), columns=["A"]), weights=[1]
    )
    graph = Graph(np.zeros((1, 1)), nodes=["A"])
    graphs = GraphSeries([graph], observations=[100])
    with pytest.raises(ValueError, match=r"\(100\): \[0, 1, 2, 3, 4\]\.\.\."):
        portfolio.dependency_exposure(graphs)
