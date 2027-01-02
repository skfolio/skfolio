from __future__ import annotations

import numpy as np
import pytest
from sklearn import config_context

from skfolio import PerfMeasure, RatioMeasure
from skfolio.pre_selection import SelectKExtremes


def test_select_k_extremes(X):
    with config_context(transform_output="pandas"):
        model = SelectKExtremes(k=10)
        model.fit(X)
        assert np.all(
            model.feature_names_in_[model.to_keep_] == model.get_feature_names_out()
        )
        new_X = model.transform(X)
        assert new_X.shape[0] == X.shape[0]
        assert new_X.shape[1] == 10
        assert np.all(new_X.columns == model.feature_names_in_[model.to_keep_])

        means = np.asarray(np.mean(X, axis=0))

        model = SelectKExtremes(k=10, measure=PerfMeasure.MEAN)
        new_X = model.fit_transform(X)
        highest = X.columns[np.argsort(means)][-10:]
        assert set(new_X.columns) == set(highest)

        model = SelectKExtremes(k=10, measure=PerfMeasure.MEAN, highest=False)
        new_X = model.fit_transform(X)
        lowest = X.columns[np.argsort(means)][:10]
        assert set(new_X.columns) == set(lowest)


@pytest.mark.parametrize("highest", [True, False])
def test_select_k_extremes_ignores_nan_measure(highest):
    rng = np.random.default_rng(0)
    # Asset 1 has zero returns, so its Sharpe ratio is NaN (0 / 0).
    X = rng.normal([0.002, 0.0, 0.0005, 0.001], [0.01, 0.0, 0.01, 0.01], (100, 4))
    expected = [True, False, False, True] if highest else [False, False, True, True]
    with pytest.warns(RuntimeWarning, match="invalid value"):
        model = SelectKExtremes(
            k=2, measure=RatioMeasure.SHARPE_RATIO, highest=highest
        ).fit(X)
    np.testing.assert_array_equal(model.to_keep_, expected)


@pytest.mark.parametrize("k", [0, -1])
def test_select_k_extremes_non_positive_k(k):
    X = np.random.default_rng(0).standard_normal((20, 4))
    with pytest.raises(ValueError, match="`k` must be strictly positive"):
        SelectKExtremes(k=k).fit(X)
