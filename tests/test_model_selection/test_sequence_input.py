"""Cross-validation with sequence inputs that have no shape attribute."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array, csr_matrix

from skfolio.model_selection import (
    CombinatorialPurgedCV,
    WalkForward,
    cross_val_predict,
)
from skfolio.optimization import EqualWeighted


@pytest.fixture(params=[list, tuple, np.asarray, pd.DataFrame, csr_matrix, csr_array])
def input_container(request):
    return request.param


@pytest.mark.parametrize("method", ["split", "get_n_splits"])
@pytest.mark.parametrize("reduce_test", [False, True])
def test_walk_forward_array_like(input_container, method, reduce_test):
    X = input_container(np.arange(24).reshape(12, 2).tolist())
    cv = WalkForward(train_size=4, test_size=3, purged_size=1, reduce_test=reduce_test)
    expected = [
        (np.arange(4), np.arange(5, 8)),
        (np.arange(3, 7), np.arange(8, 11)),
    ]
    if reduce_test:
        expected.append((np.arange(6, 10), np.array([11])))

    if method == "get_n_splits":
        assert cv.get_n_splits(X) == len(expected)
    else:
        splits = list(cv.split(X))
        assert len(splits) == len(expected)
        for (train, test), (expected_train, expected_test) in zip(
            splits, expected, strict=True
        ):
            np.testing.assert_array_equal(train, expected_train)
            np.testing.assert_array_equal(test, expected_test)


def test_combinatorial_array_like(input_container):
    X = input_container(np.arange(36).reshape(18, 2).tolist())
    cv = CombinatorialPurgedCV(n_folds=3, n_test_folds=2, purged_size=1, embargo_size=1)
    splits = list(cv.split(X))
    expected = [
        (np.arange(14, 18), [np.arange(6), np.arange(6, 12)]),
        (np.arange(8, 11), [np.arange(6), np.arange(12, 18)]),
        (np.arange(5), [np.arange(6, 12), np.arange(12, 18)]),
    ]
    assert len(splits) == cv.get_n_splits() == len(expected)
    for (train, tests), (expected_train, expected_tests) in zip(
        splits, expected, strict=True
    ):
        np.testing.assert_array_equal(train, expected_train)
        for test, expected_test in zip(tests, expected_tests, strict=True):
            np.testing.assert_array_equal(test, expected_test)


@pytest.mark.parametrize("container", [list, tuple])
def test_cross_val_predict_sequence(container):
    X = np.random.default_rng(0).normal(0, 0.01, size=(12, 2))
    cv = WalkForward(train_size=4, test_size=3, purged_size=1, reduce_test=True)

    result = cross_val_predict(EqualWeighted(), container(X.tolist()), cv=cv)

    np.testing.assert_allclose(result.returns, X[5:].mean(axis=1))
