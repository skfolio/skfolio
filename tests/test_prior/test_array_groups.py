"""Views on asset names when groups are an array."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skfolio.exceptions import DuplicateGroupsError, GroupNotFoundError
from skfolio.prior import BlackLitterman, EntropyPooling

_NAMES = ["SX5E", "SPX", "TLT"]
_LEVELS = [["Equity", "Equity", "Bond"], ["Europe", "US", "US"]]
_DICT_GROUPS = {
    "SX5E": ["Equity", "Europe"],
    "SPX": ["Equity", "US"],
    "TLT": ["Bond", "US"],
}
_ARRAY_GROUPS = [
    pytest.param(_LEVELS, id="list"),
    pytest.param(np.asarray(_LEVELS), id="array"),
    pytest.param([_NAMES, *_LEVELS], id="names_first"),
    pytest.param([*_LEVELS, _NAMES], id="names_last"),
]


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(0)
    common = rng.normal(0.0, 0.01, size=(400, 1))
    noise = rng.normal([0.0009, 0.0003, 0.0002], 0.01, size=(400, 3))
    return pd.DataFrame(common + noise, columns=_NAMES)


def _assert_same_distribution(model, reference):
    result, expected = model.return_distribution_, reference.return_distribution_
    np.testing.assert_allclose(result.mu, expected.mu)
    np.testing.assert_allclose(result.covariance, expected.covariance)


@pytest.mark.parametrize("groups", _ARRAY_GROUPS)
@pytest.mark.parametrize(
    "views",
    [
        {"mean_views": ["SPX == 0.0015"]},
        {"mean_views": ["SX5E == 2 * prior(SX5E)"]},
        {"mean_views": ["Equity == 0.002", "SPX >= TLT"]},
        {"variance_views": ["TLT == 1.2 * prior(TLT)"]},
        {"correlation_views": ["(SPX, SX5E) == 0.6"]},
        {"cvar_views": ["SPX == 0.04"]},
    ],
)
def test_entropy_pooling_matches_dict(returns, groups, views):
    model = EntropyPooling(groups=groups, **views).fit(returns)
    reference = EntropyPooling(groups=_DICT_GROUPS, **views).fit(returns)
    _assert_same_distribution(model, reference)


@pytest.mark.parametrize("groups", _ARRAY_GROUPS)
@pytest.mark.parametrize(
    "views", [["SPX == 0.0015"], ["SX5E - TLT == 0.0004", "Equity == 0.001"]]
)
def test_black_litterman_matches_dict(returns, groups, views):
    model = BlackLitterman(views=views, groups=groups).fit(returns)
    reference = BlackLitterman(views=views, groups=_DICT_GROUPS).fit(returns)
    _assert_same_distribution(model, reference)
    np.testing.assert_array_equal(model.groups_, reference.groups_)


def test_prior_and_correlation_views_reject_group_labels(returns):
    """A group label is not resolved to one of its assets."""
    model = EntropyPooling(mean_views=["Equity == prior(Equity)"], groups=_LEVELS)
    with pytest.raises(GroupNotFoundError, match=r"prior\(Equity\)"):
        model.fit(returns)
    model = EntropyPooling(correlation_views=["(Equity, Bond) == 0.5"], groups=_LEVELS)
    with pytest.raises(ValueError, match="unknown asset in view"):
        model.fit(returns)


def test_names_level_is_kept_without_column_names(returns):
    """Without column names, the first level still supplies the asset names."""
    X = returns.to_numpy()
    groups = [_NAMES, *_LEVELS]
    views = ["SX5E == 2 * prior(SX5E)"]
    _assert_same_distribution(
        EntropyPooling(mean_views=views, groups=groups).fit(X),
        EntropyPooling(mean_views=views, groups=_DICT_GROUPS).fit(returns),
    )
    views = ["SPX == 0.0015"]
    _assert_same_distribution(
        BlackLitterman(views=views, groups=groups).fit(X),
        BlackLitterman(views=views, groups=_DICT_GROUPS).fit(returns),
    )


@pytest.mark.parametrize("as_dict", [False, True])
def test_overlapping_asset_and_group_labels_raise(returns, as_dict):
    labels = ["SPX", "SPX", "Bond"]
    groups = dict(zip(_NAMES, labels, strict=True)) if as_dict else [labels]
    for model in (
        EntropyPooling(mean_views=["SPX == 0.001"], groups=groups),
        BlackLitterman(views=["SPX == 0.001"], groups=groups),
    ):
        with pytest.raises(DuplicateGroupsError, match="'SPX' appear in two levels"):
            model.fit(returns)


def test_numeric_group_labels(returns):
    model = EntropyPooling(
        mean_views=["SPX == 0.0015", "1 == 0.003"], groups=[[1, 1, 2]]
    ).fit(returns)
    mu = model.return_distribution_.mu
    np.testing.assert_allclose([mu[1], mu[0] + mu[1]], [0.0015, 0.003], atol=1e-6)
