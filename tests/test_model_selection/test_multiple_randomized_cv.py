"""Test Multiple Randomized CV."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import clone, config_context
from sklearn.pipeline import Pipeline

from skfolio import Population, RatioMeasure
from skfolio.model_selection import (
    MultipleRandomizedCV,
    WalkForward,
    cross_val_predict,
)
from skfolio.optimization import InverseVolatility, MeanRisk
from skfolio.pre_selection import SelectKExtremes
from skfolio.prior import TimeSeriesFactorModel


def assert_split_equal(split, res):
    for i, (train, test, assets) in enumerate(split):
        assert np.array_equal(train, res[i][0])
        assert np.array_equal(test, res[i][1])
        assert np.array_equal(assets, res[i][2])


def test_invalid_init():
    X = np.random.randn(60, 10)

    # walk_forward not correct type
    with pytest.raises(
        TypeError, match="`walk_forward` must be a `WalkForward` instance"
    ):
        cv = MultipleRandomizedCV(
            walk_forward=object(), n_subsamples=1, asset_subset_size=1
        )
        list(cv.split(X))

    # invalid num_subsamples
    wf = WalkForward(test_size=30, train_size=252)
    with pytest.raises(ValueError, match="n_subsample=0 must satisfy"):
        cv = MultipleRandomizedCV(walk_forward=wf, n_subsamples=0, asset_subset_size=1)
        list(cv.split(X))

    with pytest.raises(ValueError, match="n_subsample=1000 must satisfy"):
        cv = MultipleRandomizedCV(
            walk_forward=wf, n_subsamples=1000, asset_subset_size=1
        )
        list(cv.split(X))

    # invalid asset_subset_size
    with pytest.raises(ValueError, match="asset_subset_size=0 must satisfy"):
        cv = MultipleRandomizedCV(walk_forward=wf, n_subsamples=2, asset_subset_size=0)
        list(cv.split(X))

    with pytest.raises(ValueError, match="asset_subset_size=11 must satisfy"):
        cv = MultipleRandomizedCV(walk_forward=wf, n_subsamples=2, asset_subset_size=11)
        list(cv.split(X))

    # invalid window_size
    with pytest.raises(ValueError, match="When not None, window_size=0 must satisfy"):
        cv = MultipleRandomizedCV(
            walk_forward=wf, n_subsamples=2, asset_subset_size=2, window_size=0
        )
        list(cv.split(X))
    with pytest.raises(ValueError, match="When not None, window_size=61 must satisfy"):
        cv = MultipleRandomizedCV(
            walk_forward=wf, n_subsamples=2, asset_subset_size=2, window_size=61
        )
        list(cv.split(X))

    # invalid WalkForward vs window_size
    with pytest.raises(ValueError, match="The sum of"):
        cv = MultipleRandomizedCV(walk_forward=wf, n_subsamples=10, asset_subset_size=2)
        list(cv.split(X))


def test_get_n_splits_and_get_path_ids_before_split():
    wf = WalkForward(test_size=30, train_size=252)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=3,
        asset_subset_size=2,
        window_size=None,
        random_state=0,
    )
    # get_path_ids before split raises
    with pytest.raises(ValueError, match="Before calling"):
        cv.get_path_ids()


def test_get_n_splits_no_window_size():
    X = np.random.randn(10, 20)
    wf = WalkForward(test_size=2, train_size=3)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=3,
        asset_subset_size=2,
        random_state=42,
    )
    # pre-split: analytical
    assert cv.get_n_splits(X) == 3 * wf.get_n_splits(X)
    # post-split: exact from _path_ids
    splits = list(cv.split(X))
    assert cv.get_n_splits(X) == len(splits)
    assert cv.get_n_splits() == len(splits)


def test_get_n_splits_with_window_size_no_freq():
    X = np.random.randn(20, 10)
    wf = WalkForward(test_size=2, train_size=3)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=2,
        asset_subset_size=4,
        window_size=8,
        random_state=0,
    )
    # pre-split: analytical (non-freq WalkForward with window_size)
    assert cv.get_n_splits(X) == 2 * wf.get_n_splits(X[:8])
    # post-split: exact
    splits = list(cv.split(X))
    assert cv.get_n_splits() == len(splits)


def test_get_n_splits_freq_no_window_size(X):
    wf = WalkForward(test_size=3, train_size=12, freq="WOM-3FRI")
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=2,
        asset_subset_size=3,
        window_size=None,
        random_state=0,
    )
    # pre-split: analytical (freq but no window_size)
    assert cv.get_n_splits(X) == 2 * wf.get_n_splits(X)
    # post-split: exact
    splits = list(cv.split(X))
    assert cv.get_n_splits() == len(splits)


def test_get_n_splits_freq_with_window_size(X):
    wf = WalkForward(test_size=3, train_size=12, freq="WOM-3FRI")
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=100,
        asset_subset_size=5,
        window_size=252 * 2,
        random_state=1,
    )
    # pre-split: raises because freq + window_size
    with pytest.raises(
        ValueError,
        match="When combining a frequency-based walk-forward with `window_size`",
    ):
        cv.get_n_splits(X)

    # post-split: exact
    splits = list(cv.split(X))
    assert cv.get_n_splits() == len(splits)
    assert cv.get_n_splits() == 305


def test_get_n_splits_x_none():
    wf = WalkForward(test_size=2, train_size=3)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=2,
        asset_subset_size=2,
        random_state=0,
    )
    with pytest.raises(ValueError, match="The 'X' parameter should not be None"):
        cv.get_n_splits()


def test_split_without_window_size_1():
    X = np.random.randn(10, 20)
    wf = WalkForward(test_size=2, train_size=3)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=3,
        asset_subset_size=2,
        random_state=42,
    )
    splits = list(cv.split(X))
    assert len(splits) == 9
    # each element is a tuple of (train, test, assets)
    for _, (train, test, assets) in enumerate(splits):
        # train/test come from dummy logic
        assert train.shape == (3,)
        assert test.shape == (2,)
        # assets length matches asset_subset_size
        assert isinstance(assets, np.ndarray)
        assert assets.shape == (2,)
        # all asset indices are in valid range
        assert np.all((assets >= 0) & (assets < X.shape[1]))
        assert len(assets) == len(set(assets))

    # now get_path_ids matches subsample ids
    path_ids = cv.get_path_ids()
    assert np.array_equal(path_ids, [0, 0, 0, 1, 1, 1, 2, 2, 2])


def test_split_without_window_size_2():
    X = np.random.randn(6, 5)
    wf = WalkForward(test_size=1, train_size=2)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=2,
        asset_subset_size=3,
        random_state=0,
    )

    assert_split_equal(
        cv.split(X),
        [
            ([0, 1], [2], [1, 2, 3]),
            ([1, 2], [3], [1, 2, 3]),
            ([2, 3], [4], [1, 2, 3]),
            ([3, 4], [5], [1, 2, 3]),
            ([0, 1], [2], [2, 3, 4]),
            ([1, 2], [3], [2, 3, 4]),
            ([2, 3], [4], [2, 3, 4]),
            ([3, 4], [5], [2, 3, 4]),
        ],
    )

    assert np.array_equal(cv.get_path_ids(), [0, 0, 0, 0, 1, 1, 1, 1])

    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=2,
        asset_subset_size=3,
        random_state=1,
    )

    assert_split_equal(
        cv.split(X),
        [
            ([0, 1], [2], [0, 1, 4]),
            ([1, 2], [3], [0, 1, 4]),
            ([2, 3], [4], [0, 1, 4]),
            ([3, 4], [5], [0, 1, 4]),
            ([0, 1], [2], [0, 1, 3]),
            ([1, 2], [3], [0, 1, 3]),
            ([2, 3], [4], [0, 1, 3]),
            ([3, 4], [5], [0, 1, 3]),
        ],
    )

    assert np.array_equal(cv.get_path_ids(), [0, 0, 0, 0, 1, 1, 1, 1])


def test_split_with_window_size():
    X = np.random.randn(20, 10)
    wf = WalkForward(test_size=2, train_size=3)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=2,
        asset_subset_size=4,
        window_size=8,
        random_state=0,
    )

    assert_split_equal(
        cv.split(X),
        [
            ([12, 13, 14], [15, 16], [1, 2, 5, 9]),
            ([14, 15, 16], [17, 18], [1, 2, 5, 9]),
            ([5, 6, 7], [8, 9], [3, 7, 8, 9]),
            ([7, 8, 9], [10, 11], [3, 7, 8, 9]),
        ],
    )

    assert np.array_equal(cv.get_path_ids(), [0, 0, 1, 1])


def test_split_with_full_window_size():
    """Use the sole valid start when the window spans all observations."""
    X = np.arange(50, dtype=float).reshape(10, 5)
    cv = MultipleRandomizedCV(
        walk_forward=WalkForward(test_size=1, train_size=2),
        n_subsamples=2,
        asset_subset_size=2,
        window_size=10,
        random_state=0,
    )

    splits = list(cv.split(X))

    assert len(splits) == 16
    # Both sampled paths cover the full history and therefore start at zero.
    for path_start in (0, 8):
        train, test, _ = splits[path_start]
        np.testing.assert_array_equal(train, [0, 1])
        np.testing.assert_array_equal(test, [2])


def test_split_includes_final_window():
    """Allow the terminal valid contiguous window to be sampled."""
    X = np.arange(50, dtype=float).reshape(10, 5)
    cv = MultipleRandomizedCV(
        walk_forward=WalkForward(test_size=1, train_size=2),
        n_subsamples=2,
        asset_subset_size=2,
        window_size=4,
        random_state=9,
    )

    train, test, _ = next(cv.split(X))

    # A four-observation window in ten has starts 0 through 6; seed 9 selects 6.
    np.testing.assert_array_equal(train, [6, 7])
    np.testing.assert_array_equal(test, [8])


def test_time_aware_wf(X):
    cv = MultipleRandomizedCV(
        walk_forward=WalkForward(test_size=3, train_size=12, freq="WOM-3FRI"),
        window_size=252 * 2,
        asset_subset_size=5,
        n_subsamples=100,
        random_state=1,
    )
    splits = list(cv.split(X))
    assert len(splits) == 305

    for split in splits:
        assert 247 <= len(split[0]) <= 258
        assert 56 <= len(split[1]) <= 69
        assert len(split[2]) == 5
        assert np.all((split[2] >= 0) & (split[2] < X.shape[1]))

    path_ids = cv.get_path_ids()
    assert len(path_ids) == 305
    assert path_ids.min() == 0
    assert path_ids.max() == 99


def test_time_cross_val_predict(X):
    cv = MultipleRandomizedCV(
        walk_forward=WalkForward(test_size=3, train_size=12, freq="WOM-3FRI"),
        window_size=252 * 2,
        asset_subset_size=5,
        n_subsamples=100,
        random_state=1,
    )

    model = InverseVolatility()
    pred = cross_val_predict(model, X, cv=cv)
    assert isinstance(pred, Population)
    assert pred.plot_composition()
    assert pred.plot_cumulative_returns()
    assert pred.plot_distribution(measure_list=[RatioMeasure.SHARPE_RATIO])
    assert pred[0].plot_weights_per_observation()

    model = Pipeline(
        [("pre_selection", SelectKExtremes(k=10)), ("allocation", InverseVolatility())]
    )

    pred = cross_val_predict(model, X, cv=cv)
    assert isinstance(pred, Population)
    assert len(pred) == 100


def test_big_comb():
    X = np.random.randn(20, 10_000)
    wf = WalkForward(test_size=2, train_size=3)
    cv = MultipleRandomizedCV(
        walk_forward=wf,
        n_subsamples=5,
        asset_subset_size=1_000,
        window_size=8,
        random_state=0,
    )
    splits = list(cv.split(X))
    assert len(splits) == 10

    for _, (train, test, assets) in enumerate(splits):
        # train/test come from dummy logic
        assert train.shape == (3,)
        assert test.shape == (2,)
        # assets length matches asset_subset_size
        assert isinstance(assets, np.ndarray)
        assert assets.shape == (1000,)
        # all asset indices are in valid range
        assert np.all((assets >= 0) & (assets < X.shape[1]))
        assert len(assets) == len(set(assets))

    # now get_path_ids matches subsample ids
    path_ids = cv.get_path_ids()
    assert np.array_equal(path_ids, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])


def test_split_rejects_non_integer_parameters():
    X = np.random.default_rng(0).standard_normal((60, 10))
    wf = WalkForward(test_size=10, train_size=20)

    cv = MultipleRandomizedCV(
        walk_forward=wf, n_subsamples=2, asset_subset_size=2, window_size=30.0
    )
    with pytest.raises(ValueError, match="`window_size` must be an integer"):
        list(cv.split(X))

    cv = MultipleRandomizedCV(walk_forward=wf, n_subsamples=2, asset_subset_size=2.0)
    with pytest.raises(TypeError, match="`asset_subset_size` must be an integer"):
        list(cv.split(X))

    cv = MultipleRandomizedCV(walk_forward=wf, n_subsamples=2.0, asset_subset_size=2)
    with pytest.raises(TypeError, match="`num_subsamples` must be an integer"):
        list(cv.split(X))


@pytest.mark.parametrize("factor_key", ["factors", "factor_returns"])
def test_cross_val_predict_preserves_unlabelled_factor_columns(factor_key):
    rng = np.random.default_rng(0)
    factors = rng.normal(0.0005, 0.01, (80, 4))
    X = factors @ rng.uniform(0.1, 0.7, (4, 4)) + rng.normal(0, 0.005, factors.shape)
    cv = MultipleRandomizedCV(
        walk_forward=WalkForward(train_size=40, test_size=20),
        n_subsamples=2,
        asset_subset_size=2,
        random_state=0,
    )
    with config_context(enable_metadata_routing=True):
        prior = TimeSeriesFactorModel(factor_families=["macro"] * factors.shape[1])
        if factor_key != "factors":
            prior.set_fit_request(factors=factor_key)
        model = MeanRisk(prior_estimator=prior)
        folds = cross_val_predict(model, X, cv=cv, params={factor_key: factors})
        portfolios = (portfolio for path in folds for portfolio in path)
        for portfolio, (train, _, assets) in zip(portfolios, cv.split(X), strict=True):
            expected = clone(model).fit(
                X[np.ix_(train, assets)], **{factor_key: factors[train]}
            )
            np.testing.assert_allclose(portfolio.weights, expected.weights_)
