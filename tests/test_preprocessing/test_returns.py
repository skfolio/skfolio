from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skfolio.datasets import load_factors_dataset, load_sp500_dataset
from skfolio.preprocessing import prices_to_returns


@pytest.fixture
def prices():
    prices = load_sp500_dataset()
    return prices


@pytest.fixture(scope="module")
def factor_prices():
    factor_prices = load_factors_dataset()
    return factor_prices


def test_returns(prices, factor_prices):
    # insert random nan
    for col in prices.columns:
        prices.loc[prices.sample(frac=0.1).index, col] = np.nan
    p = prices.ffill().dropna()
    X = prices_to_returns(X=prices)
    np.testing.assert_almost_equal(X.to_numpy(), p.pct_change().iloc[1:].to_numpy())

    X = prices_to_returns(X=prices, log_returns=True)
    np.testing.assert_almost_equal(
        X.to_numpy(), np.log(p / p.shift()).iloc[1:].to_numpy()
    )

    X = prices_to_returns(X=prices, nan_threshold=0.01)
    assert X.shape[0] < prices.shape[0] - 2

    X, y = prices_to_returns(X=prices, y=factor_prices)
    assert np.all(X.columns == prices.columns)
    assert np.all(y.columns == factor_prices.columns)
    assert np.all(X.index == y.index)


@pytest.mark.filterwarnings("error:The inplace keyword")
@pytest.mark.parametrize("with_factors", [False, True])
def test_returns_preserves_inputs_when_filling(with_factors):
    index = pd.date_range("2026-01-01", periods=4)
    prices = pd.DataFrame(
        {
            "A": [100.0, np.nan, 121.0, 133.1],
            "B": [50.0, 55.0, 60.5, 66.55],
            "empty": np.nan,
        },
        index=index,
    )
    factors = pd.DataFrame({"factor": [10.0, 11.0, np.nan, 12.1]}, index=index)
    original_prices = prices.copy()
    original_factors = factors.copy()

    result = prices_to_returns(prices, y=factors if with_factors else None)

    expected_returns = pd.DataFrame(
        {"A": [0.0, 0.21, 0.1], "B": [0.1, 0.1, 0.1]}, index=index[1:]
    )
    if with_factors:
        result, factor_returns = result
        expected_factors = pd.DataFrame({"factor": [0.1, 0.0, 0.1]}, index=index[1:])
        pd.testing.assert_frame_equal(factor_returns, expected_factors)

    pd.testing.assert_frame_equal(result, expected_returns)
    pd.testing.assert_frame_equal(prices, original_prices)
    pd.testing.assert_frame_equal(factors, original_factors)


def test_returns_nan_threshold_ignores_y():
    """Verify target NaNs do not affect the asset missingness threshold."""
    index = pd.date_range("2026-01-01", periods=4)
    asset_prices = pd.DataFrame({"asset": [100.0, 101.0, 102.0, 103.0]}, index=index)
    target_prices = pd.DataFrame(
        {
            "factor_1": [10.0, np.nan, 12.0, 13.0],
            "factor_2": [20.0, np.nan, 22.0, 23.0],
        },
        index=index,
    )

    result = prices_to_returns(
        X=asset_prices,
        y=target_prices,
        nan_threshold=1.0,
        drop_inceptions_nan=False,
        fill_nan=False,
    )
    assert isinstance(result, tuple)
    X, y = result

    expected_X = asset_prices.pct_change(fill_method=None).iloc[1:]
    pd.testing.assert_frame_equal(X, expected_X)
    pd.testing.assert_index_equal(X.index, y.index)


def test_returns_drop_inceptions_nan(prices):
    # Test index_intersect by making the first column mostly 0's
    prices.loc[: prices.index[-10], "AAPL"] = np.nan

    X = prices_to_returns(X=prices)
    assert X.shape[0] == 8

    X = prices_to_returns(X=prices, drop_inceptions_nan=False)
    assert X.shape[0] == prices.shape[0] - 1


@pytest.mark.parametrize("log_returns", [False, True])
def test_returns_keeps_mid_series_nan_without_fill(log_returns):
    """Verify a missing price after inception is kept as NaN returns."""
    index = pd.date_range("2024-01-01", periods=6)
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "B": [np.nan, 50.0, 51.0, np.nan, 53.0, 54.0],
        },
        index=index,
    )

    X = prices_to_returns(X=prices, log_returns=log_returns, fill_nan=False)

    expected = pd.DataFrame(
        {
            "A": [102 / 101, 103 / 102, 104 / 103, 105 / 104],
            "B": [51 / 50, np.nan, np.nan, 54 / 53],
        },
        index=index[2:],
    )
    expected = np.log(expected) if log_returns else expected - 1
    pd.testing.assert_frame_equal(X, expected)


@pytest.mark.parametrize("log_returns", [False, True])
def test_returns_drops_leading_nan_without_fill(log_returns):
    """Verify leading observations with a missing price are still dropped."""
    index = pd.date_range("2024-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 104.0],
            "B": [np.nan, np.nan, 51.0, 52.0, 53.0],
            "C": [np.nan, 20.0, 21.0, 22.0, 23.0],
        },
        index=index,
    )

    for fill_nan in [True, False]:
        X = prices_to_returns(X=prices, log_returns=log_returns, fill_nan=fill_nan)
        expected = prices.iloc[2:].pct_change().iloc[1:]
        if log_returns:
            expected = np.log1p(expected)
        pd.testing.assert_frame_equal(X, expected)


def test_returns_drops_all_nan_column():
    index = pd.date_range("2026-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 104.0],
            "B": [50.0, 51.0, 52.0, 53.0, 54.0],
            "C": np.nan,
        },
        index=index,
    )

    X = prices_to_returns(X=prices)
    pd.testing.assert_frame_equal(X, prices_to_returns(X=prices[["A", "B"]]))


@pytest.mark.parametrize("nan_threshold, n_observations", [(0.3, 3), (1, 4)])
def test_returns_drops_all_nan_column_with_nan_threshold(nan_threshold, n_observations):
    index = pd.date_range("2026-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "A": [100.0, np.nan, 102.0, 103.0, 104.0],
            "B": [50.0, 51.0, 52.0, 53.0, 54.0],
            "C": np.nan,
        },
        index=index,
    )

    X = prices_to_returns(X=prices, nan_threshold=nan_threshold, fill_nan=False)
    expected = prices_to_returns(
        X=prices[["A", "B"]], nan_threshold=nan_threshold, fill_nan=False
    )
    pd.testing.assert_frame_equal(X, expected)
    assert X.shape[0] == n_observations


def test_returns_drops_column_emptied_by_nan_threshold():
    index = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, np.nan],
            "B": [np.nan, np.nan, 10.0],
            "C": [50.0, 51.0, np.nan],
        },
        index=index,
    )

    # the threshold removes the last row, which leaves B with no values
    X = prices_to_returns(X=prices, nan_threshold=0.4)
    expected = pd.DataFrame({"A": [0.01], "C": [0.02]}, index=index[1:2])
    pd.testing.assert_frame_equal(X, expected)


def test_returns_preserves_repeated_asset_and_factor_columns():
    prices = pd.DataFrame([[10, 20], [11, 18], [22, 27]], columns=["A", "A"])
    factors = pd.DataFrame([[4, 8], [6, 4], [9, 6]], columns=["F", "F"])

    X, y = prices_to_returns(prices, factors)

    pd.testing.assert_frame_equal(X, prices_to_returns(prices))
    pd.testing.assert_frame_equal(y, prices_to_returns(factors))


def test_returns_excludes_factors_after_dropping_a_repeated_asset():
    prices = pd.DataFrame(
        [[10, np.nan], [11, np.nan], [22, np.nan]], columns=["A", "A"]
    )
    factors = pd.DataFrame({"F": [4, np.nan, 6]})

    X, y = prices_to_returns(prices, factors, nan_threshold=0.25)

    pd.testing.assert_frame_equal(X, prices_to_returns(prices.iloc[:, :1]))
    pd.testing.assert_frame_equal(y, prices_to_returns(factors))


def test_returns_drops_all_nan_factor_column():
    index = pd.date_range("2026-01-01", periods=5)
    prices = pd.DataFrame(
        {"A": [100.0, 101.0, 102.0, 103.0, 104.0]},
        index=index,
    )
    factors = pd.DataFrame(
        {"F1": [10.0, 11.0, 12.0, 13.0, 14.0], "F2": np.nan},
        index=index,
    )

    X, y = prices_to_returns(X=prices, y=factors)
    assert X.shape == (4, 1)
    pd.testing.assert_frame_equal(y, prices_to_returns(X=factors[["F1"]]))


def test_returns_requires_dataframe_inputs():
    index = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({"asset": [100.0, 101.0, 102.0]}, index=index)

    with pytest.raises(TypeError, match="`X` must be a DataFrame"):
        prices_to_returns(X=prices.to_numpy())

    with pytest.raises(TypeError, match="`y` must be a DataFrame"):
        prices_to_returns(X=prices, y=prices["asset"])


@pytest.mark.parametrize("nan_threshold", [0.0, -0.5, 1.5])
def test_returns_invalid_nan_threshold(nan_threshold):
    index = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({"asset": [100.0, 101.0, 102.0]}, index=index)
    with pytest.raises(ValueError, match="`nan_threshold` must be between 0 and 1"):
        prices_to_returns(X=prices, nan_threshold=nan_threshold)


@pytest.mark.parametrize("n_missing, dropped", [(28, False), (29, False), (30, True)])
def test_returns_nan_threshold_boundary(n_missing, dropped):
    """An observation is dropped only when its missing share exceeds the threshold."""
    index = pd.date_range("2026-01-05", periods=3)
    prices = pd.DataFrame(100.0, index=index, columns=range(100))
    prices.iloc[1, :n_missing] = np.nan
    prices.iloc[1, -1] = 80.0

    X = prices_to_returns(X=prices, nan_threshold=0.29)

    expected = [0.0] if dropped else [-0.20, 0.25]
    np.testing.assert_allclose(X.iloc[:, -1], expected)
