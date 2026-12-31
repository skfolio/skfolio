"""Public benchmark inputs are validated and consumed causally."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from skfolio.model_selection import online_predict
from skfolio.optimization.online import (
    AdaGrad,
    ExponentiatedGradient,
    OnlineMovingAverageReversion,
    PassiveAggressiveMeanReversion,
)

ESTIMATORS = [
    ExponentiatedGradient,
    AdaGrad,
    OnlineMovingAverageReversion,
    PassiveAggressiveMeanReversion,
]


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_tracking_error_stream_matches_blocks_and_reset(estimator):
    X = np.array([[0.03, -0.01], [-0.02, 0.04], [0.01, -0.03], [0.02, 0.01]])
    y = X @ np.array([0.8, 0.2])
    cap = 0.001
    model = estimator(max_tracking_error=cap, store_weights=True)
    streamed = clone(model)
    for i in range(len(X)):
        streamed.partial_fit(X[i : i + 1], y[i : i + 1])
        if i:
            active = X[: i + 1] @ streamed.weights_ - y[: i + 1]
            assert np.linalg.norm(active) / np.sqrt(i) <= cap + 1e-7
    batch = model.fit(X, y)
    np.testing.assert_allclose(batch.weights_, streamed.weights_, atol=1e-7)
    np.testing.assert_allclose(batch.all_weights_, streamed.all_weights_, atol=1e-7)
    # A future benchmark change cannot alter the target before that observation.
    changed = y.copy()
    changed[-1] += 0.001
    future = clone(model).fit(X, changed)
    np.testing.assert_allclose(future.all_weights_, batch.all_weights_, atol=1e-7)
    model.fit(X[:2], y[:2])
    assert len(model._tracking_returns_) == 2
    np.testing.assert_allclose(model.weights_, clone(model).fit(X[:2], y[:2]).weights_)


@pytest.mark.parametrize("y", [None, [0.01], [np.nan, 0.01], [[0, 0], [0, 0]], 0.01])
def test_invalid_benchmark_rejected_before_update(y):
    model = ExponentiatedGradient(max_tracking_error=0.01).fit(
        [[0.01, 0.02], [0.02, 0.01]], [0.015, 0.015]
    )
    weights = model.weights_.copy()
    with pytest.raises(ValueError, match="y"):
        model.partial_fit([[0.01, 0.02], [0.02, 0.01]], y)
    assert len(model._tracking_returns_) == 2
    np.testing.assert_array_equal(model.weights_, weights)
    assert not model._needs_reset


def test_named_benchmark_alignment_and_single_column():
    X = pd.DataFrame([[0.01, 0.02], [0.02, 0.01]], index=[1, 2])
    y = pd.Series([0.015, 0.015], index=X.index)
    model = ExponentiatedGradient(max_tracking_error=0.01)
    with pytest.raises(ValueError, match="aligned indices"):
        model.fit(X, y.iloc[::-1])
    model.fit(X, y.tolist())
    model.fit(X, y.to_frame())
    np.testing.assert_array_equal(model._tracking_benchmark_.array, y)


def test_online_evaluation_routes_benchmark_after_observation():
    X = np.random.default_rng(421).normal(0, 0.01, (8, 2))
    y = X @ np.array([0.8, 0.2])
    model = ExponentiatedGradient(max_tracking_error=0.001)
    result = online_predict(model, X, y, warmup_size=2, test_size=1)
    manual = clone(model).fit(X[:2], y[:2])
    expected = []
    for i in range(2, len(X)):
        expected.append(X[i] @ manual.weights_)
        manual.partial_fit(X[i : i + 1], y[i : i + 1])
    np.testing.assert_allclose(result.returns, expected)


@pytest.mark.xfail(strict=True, reason="The initial allocation has no tracking history")
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_fit_predict_starts_tracking_after_two_observations(estimator):
    X = np.array([[0.1, 0.0], [0.1, 0.0], [0.0, 0.0]])
    y = X @ [0.8, 0.2]
    model = estimator(max_tracking_error=0.001)
    path = model.fit_predict(X, y)
    np.testing.assert_allclose(path[0].weights, [0.5, 0.5], atol=1e-7)
    np.testing.assert_allclose(
        path[1].weights, estimator().fit(X[:1]).weights_, atol=1e-7
    )
    assert np.linalg.norm(X[:2] @ path[2].weights - y[:2]) <= 0.001 + 1e-7
    with pytest.raises(ValueError, match="benchmark returns in y"):
        model.fit_predict(X)


@pytest.mark.xfail(strict=True, reason="An entry override drops the warmup benchmark")
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_relaxed_entry_keeps_tracking_history(estimator):
    X = np.array([[0.1, 0.0], [0.1, 0.0], [0.0, 0.0], [0.0, 0.0]])
    y = X @ [0.8, 0.2]
    path = online_predict(
        estimator(max_tracking_error=0.001),
        X,
        y,
        warmup_size=2,
        entry_rebalancing_params={"max_tracking_error": None},
    )
    # Only the two warmup rows carry information about benchmark exposures.
    assert np.linalg.norm(X[:2] @ path[0].weights - y[:2]) > 0.001
    assert np.linalg.norm(X[:3] @ path[1].weights - y[:3]) / np.sqrt(2) <= 0.001 + 1e-7
