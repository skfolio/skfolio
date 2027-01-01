from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from skfolio.model_selection import WalkForward, cross_val_predict
from skfolio.optimization import EqualWeighted
from skfolio.pre_selection import SelectComplete, SelectNonExpiring
from skfolio.preprocessing import prices_to_returns


def generate_prices(n: int) -> list[float]:
    # Just for example purposes
    return list(100 * np.cumprod(1 + np.random.normal(0, 0.01, n)))


@pytest.fixture
def X_df():
    X_df = pd.DataFrame(
        {
            "asset1": [1, 2, 3, 4],
            "asset2": [2, 3, 4, 5],
            "asset3": [3, 4, 5, 6],
            "asset4": [4, 5, np.nan, 7],
        },
        index=pd.date_range("2023-01-01", periods=4, freq="D"),
    )
    return X_df


@pytest.fixture
def prices():
    prices = pd.DataFrame(
        {
            "inception": [np.nan] * 3 + generate_prices(10),
            "defaulted": generate_prices(6) + [0.0] + [np.nan] * 6,
            "expired": generate_prices(10) + [np.nan] * 3,
            "complete": generate_prices(13),
        },
        index=pd.date_range(start="2024-01-03", end="2024-01-19", freq="B"),
    )
    return prices


@pytest.mark.parametrize(
    "expiration_dates,expected",
    [
        (
            {
                "asset1": pd.Timestamp("2023-01-10"),
                "asset2": pd.Timestamp("2023-01-02"),
                "asset3": pd.Timestamp("2023-01-06"),
                "asset4": dt.datetime(2023, 5, 1),
            },
            pd.DataFrame(
                {"asset1": [1, 2, 3, 4], "asset4": [4, 5, np.nan, 7]},
                index=pd.date_range("2023-01-01", periods=4, freq="D"),
            ),
        ),
    ],
)
def test_select_non_expiring(X_df, expiration_dates, expected):
    with config_context(transform_output="pandas"):
        selector = SelectNonExpiring(
            expiration_dates=expiration_dates,
            expiration_lookahead=pd.DateOffset(days=5),
        )
        res = selector.fit_transform(X_df)
        pd.testing.assert_frame_equal(res, expected)


def test_select_non_expiring_retains_unlisted_timezone_aware_asset():
    """Retain an unlisted asset with timezone-aware observations."""
    X = pd.DataFrame(
        {"expired": [1.0, 2.0], "unlisted": [3.0, 4.0]},
        index=pd.date_range("2023-01-01", periods=2, freq="D", tz="UTC"),
    )
    selector = SelectNonExpiring(
        expiration_dates={"expired": dt.datetime(2023, 1, 6, tzinfo=dt.timezone.utc)},
        expiration_lookahead=pd.DateOffset(days=5),
    )

    # The unlisted asset has no expiration to compare with the aware cutoff.
    selector.fit(X)
    assert selector.to_keep_.tolist() == [False, True]


@pytest.mark.parametrize("missing", [None, pd.NaT, np.nan])
@pytest.mark.parametrize("tz", [None, "UTC"])
def test_select_non_expiring_retains_missing_dates(missing, tz):
    """Retain an asset whose expiration date is missing."""
    X = pd.DataFrame(
        {"expired": [1.0, 2.0], "missing": [3.0, 4.0], "live": [5.0, 6.0]},
        index=pd.date_range("2023-01-01", periods=2, freq="D", tz=tz),
    )
    selector = SelectNonExpiring(
        expiration_dates={
            "expired": pd.Timestamp("2023-01-06", tz=tz),
            "missing": missing,
            "live": pd.Timestamp("2030-01-01", tz=tz),
        },
        expiration_lookahead=pd.DateOffset(days=5),
    )

    selector.fit(X)
    assert selector.to_keep_.tolist() == [False, True, True]


def test_pipeline(prices):
    X = prices_to_returns(prices, drop_inceptions_nan=False, fill_nan=False)

    with config_context(transform_output="pandas"):
        model = Pipeline(
            [
                ("select_complete_assets", SelectComplete()),
                (
                    "select_non_expiring_assets",
                    SelectNonExpiring(
                        expiration_dates={"expired": dt.datetime(2024, 1, 16)},
                        expiration_lookahead=pd.offsets.BusinessDay(4),
                    ),
                ),
                ("zero_imputation", SimpleImputer(strategy="constant", fill_value=0)),
                ("optimization", EqualWeighted()),
            ]
        )
        pred = cross_val_predict(model, X, cv=WalkForward(train_size=4, test_size=4))
        expected = pd.DataFrame(
            {
                "EqualWeighted": {
                    "defaulted": 0.3333333333333333,
                    "expired": 0.3333333333333333,
                    "complete": 0.3333333333333333,
                    "inception": 0.0,
                },
                "EqualWeighted_1": {
                    "defaulted": 0.0,
                    "expired": 0.0,
                    "complete": 0.5,
                    "inception": 0.5,
                },
            },
        )
        expected.index.name = "asset"
        pd.testing.assert_frame_equal(pred.composition, expected)
        assert len(pred.returns) == 8
        assert np.all(~np.isnan(pred.returns))


def test_select_non_expiring_requires_datetime_index(X_df):
    model = SelectNonExpiring(
        expiration_dates={"asset1": pd.Timestamp("2023-01-10")},
        expiration_lookahead=pd.DateOffset(days=1),
    )
    with pytest.raises(
        ValueError, match="X must be a DataFrame with an index of type DatetimeIndex"
    ):
        model.fit(X_df.to_numpy())
    with pytest.raises(
        ValueError, match="X must be a DataFrame with an index of type DatetimeIndex"
    ):
        model.fit(X_df.reset_index(drop=True))


def test_select_non_expiring_requires_expiration_dates(X_df):
    model = SelectNonExpiring(expiration_lookahead=pd.DateOffset(days=1))
    with pytest.raises(ValueError, match="`expiration_dates` must be provided"):
        model.fit(X_df)


def test_select_non_expiring_requires_expiration_lookahead(X_df):
    model = SelectNonExpiring(
        expiration_dates={"asset1": pd.Timestamp("2023-01-10")},
    )
    with pytest.raises(ValueError, match="`expiration_lookahead` must be provided"):
        model.fit(X_df)
