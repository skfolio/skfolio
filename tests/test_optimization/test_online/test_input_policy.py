"""Input failures must have explicit effects on a live online stream."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from skfolio.model_selection import online_predict
from skfolio.optimization.online import (
    ExponentiatedGradient,
    PassiveAggressiveMeanReversion,
)
from skfolio.optimization.online._loser import FollowTheLoser
from skfolio.optimization.online._winner import FollowTheWinner
from skfolio.prior import ReturnDistribution


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -1, -1.2])
@pytest.mark.parametrize(
    "factory", [FollowTheWinner, lambda: FollowTheLoser(strategy="pamr")]
)
def test_invalid_block_does_not_consume_valid_prefix(invalid, factory):
    estimator = factory().partial_fit([[0.1, 0.02]])
    previous = estimator.weights_.copy()
    count = estimator.n_observations_
    with pytest.raises(ValueError):
        estimator.partial_fit([[0.02, 0.01], [invalid, 0.03]])
    assert_allclose(estimator.weights_, previous)
    assert estimator.n_observations_ == count
    estimator.partial_fit([[0.01, 0.02]])
    assert estimator.n_observations_ == count + 1


def test_asset_names_are_fixed_until_explicit_reset():
    estimator = FollowTheWinner().fit(pd.DataFrame([[0.1, 0.2]], columns=["a", "b"]))
    with pytest.raises(ValueError, match="feature names"):
        estimator.partial_fit(pd.DataFrame([[0.1, 0.2]], columns=["b", "a"]))
    estimator.fit(pd.DataFrame([[0.1, 0.2, 0.3]], columns=["c", "d", "e"]))
    assert estimator.n_features_in_ == 3
    assert estimator.n_observations_ == 1


def test_named_bounds_and_groups_are_aligned():
    estimator = FollowTheWinner(
        max_weights={"a": 0.3, "b": 0.8, "c": 0.8},
        groups={"a": ["sector"], "b": ["sector"], "c": ["other"]},
        linear_constraints=["sector <= 0.6"],
    ).fit(pd.DataFrame([[0.9, 0.1, 0.01]], columns=["a", "b", "c"]))
    assert estimator.weights_[0] <= 0.3 + 1e-7
    assert estimator.weights_[:2].sum() <= 0.6 + 1e-7


@pytest.fixture(
    params=[ExponentiatedGradient, PassiveAggressiveMeanReversion], ids=["eg", "pamr"]
)
def estimator_cls(request):
    return request.param


@pytest.fixture(params=["online_predict", "predict_online"])
def evaluation_method(request):
    return request.param


@pytest.fixture
def returns():
    return np.array(
        [[0.01, 0.02], [-0.02, 0.03], [0.03, -0.01], [0.01, 0.02], [-0.01, 0.03]]
    )


def _evaluate(estimator_cls, evaluation_method, returns):
    # Keep both assets invested, including in the mean-reversion strategy.
    model = estimator_cls(min_weights=0.1)
    if evaluation_method == "online_predict":
        return online_predict(model, returns, warmup_size=2, test_size=1)
    model.fit(returns[:2])
    return model.predict_online(returns[2:])


def test_evaluation_accepts_valid_observations(
    estimator_cls, evaluation_method, returns
):
    portfolio = _evaluate(estimator_cls, evaluation_method, returns)
    assert portfolio.returns.shape == (3,)
    assert np.isfinite(portfolio.returns).all()


@pytest.mark.parametrize("position", [2, 3, 4], ids=["first", "middle", "last"])
@pytest.mark.parametrize(
    "invalid_return",
    [np.nan, -1.0, -1.01],
    ids=["missing", "bankrupt", "below-minus-one"],
)
def test_evaluation_rejects_invalid_observations_at_every_position(
    estimator_cls, evaluation_method, returns, position, invalid_return
):
    """The last observation must be checked even when it is never learned."""
    returns[position, 0] = invalid_return
    with pytest.raises(ValueError):
        _evaluate(estimator_cls, evaluation_method, returns)


@pytest.mark.parametrize("invalid_return", [np.nan, np.inf, -np.inf, -1.0, -1.01])
def test_invalid_prediction_preserves_fitted_stream(
    estimator_cls, returns, invalid_return
):
    model = estimator_cls(store_weights=True).fit(returns[:2])
    weights = model.weights_.copy()
    history = model.all_weights_.copy()
    count = model.n_observations_

    with pytest.raises(ValueError):
        model.predict([[invalid_return, 0.03]])

    assert_allclose(model.weights_, weights)
    assert_allclose(model.all_weights_, history)
    assert model.n_observations_ == count
    assert not model._needs_reset
    model.partial_fit(returns[2:3])
    assert model.n_observations_ == count + 1


def test_prediction_preserves_asset_names(estimator_cls, returns):
    X = pd.DataFrame(returns, columns=["a", "b"])
    model = estimator_cls().fit(X.iloc[:2])
    portfolio = model.predict(X.iloc[2:])
    np.testing.assert_array_equal(portfolio.X.columns, X.columns)

    with pytest.raises(ValueError, match="feature names"):
        model.predict(X.iloc[2:][["b", "a"]])
    assert model.n_observations_ == 2
    assert not model._needs_reset


@pytest.mark.parametrize("invalid_return", [None, np.nan, -1.0])
def test_prediction_validates_return_distributions(
    estimator_cls, returns, invalid_return
):
    model = estimator_cls().fit(returns[:2])
    evaluation_returns = returns[2:].copy()
    if invalid_return is not None:
        evaluation_returns[-1, 0] = invalid_return
    distribution = ReturnDistribution(
        mu=np.zeros(2),
        covariance=np.eye(2),
        returns=evaluation_returns,
    )
    if invalid_return is not None:
        with pytest.raises(ValueError):
            model.predict(distribution)
    else:
        assert_allclose(
            model.predict(distribution).returns,
            model.predict(evaluation_returns).returns,
        )
