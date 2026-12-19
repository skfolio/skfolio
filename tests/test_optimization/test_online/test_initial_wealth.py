"""Initial capital configures allocation; Portfolio owns evaluated wealth."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone

from skfolio.optimization.online import AdaGrad, ExponentiatedGradient
from skfolio.optimization.online._loser import FollowTheLoser
from skfolio.optimization.online._winner import FollowTheWinner


@pytest.fixture(
    params=[FollowTheWinner(learning_rate=0.05), FollowTheLoser(strategy="pamr")]
)
def model(request):
    return clone(request.param)


@pytest.mark.parametrize(
    "capital", [None, 1.0, 10000.0, np.array([100.0, 300.0, 600.0])]
)
def test_initial_capital_does_not_create_an_execution_account(model, capital):
    model.set_params(initial_wealth=capital)
    model.fit([[0.01, 0.02, -0.01], [0.02, -0.01, 0.01]])
    assert not hasattr(model, "wealth_")
    assert not hasattr(model, "all_wealth_")
    expected = (
        capital / capital.sum() if isinstance(capital, np.ndarray) else np.ones(3) / 3
    )
    np.testing.assert_allclose(model.initial_weights_, expected)


@pytest.mark.parametrize(
    "fee,cost", [(0.0, 0.0), (0.001, 0.0), (0.0, 0.002), (0.001, 0.002)]
)
def test_execution_returns_and_compounding_are_owned_by_portfolio(model, fee, cost):
    model.set_params(
        initial_wealth=10000.0,
        transaction_costs=cost,
        management_fees=fee,
        portfolio_params={"weight_drift": True},
    )
    X = np.array([[0.01, 0.02, -0.01], [0.02, -0.01, 0.01], [-0.01, 0.03, 0.01]])
    path = model.fit_predict(X)
    returns = []
    prev = np.zeros(3)
    for p, row in zip(path, X, strict=True):
        np.testing.assert_allclose(p.previous_weights, prev)
        returns.append(
            p.weights @ row
            - fee * p.weights.sum()
            - cost * np.abs(p.weights - prev).sum()
        )
        prev = p.ending_weights
    np.testing.assert_allclose(path.returns, returns)
    np.testing.assert_allclose(
        np.prod(1 + path.returns), np.prod(1 + np.array(returns))
    )
    assert model.n_observations_ == len(X)
    assert not hasattr(model, "wealth_")


def test_fit_resets_learning_without_resetting_external_holdings(model):
    X = np.array([[0.01, 0.02, -0.01], [0.02, 0.01, 0.0]])
    model.set_params(previous_weights=[0.2, 0.3, 0.5])
    model.fit(X)
    expected = model.weights_.copy()
    model.fit(X)
    np.testing.assert_allclose(model.weights_, expected)
    np.testing.assert_allclose(model.previous_weights, [0.2, 0.3, 0.5])
    model.partial_fit(X)
    assert model.n_observations_ == 4


class TestInitialWealthValidation:
    """Test validation of initial_wealth parameter."""

    def test_array_weights_and_array_wealth_raises_error(self):
        """Test that both array initial_weights and initial_wealth raises ValueError."""
        with pytest.raises(ValueError, match="cannot both be arrays"):
            est = FollowTheWinner(
                strategy="eg",
                initial_weights=np.array([0.3, 0.3, 0.4]),
                initial_wealth=np.array([10000.0, 20000.0, 30000.0]),
                learning_rate=0.05,
            )
            X = np.array([[0.01, 0.02, -0.01]])
            est.fit(X)

    def test_scalar_wealth_and_array_weights_compatible(self):
        """Test scalar initial_wealth with array initial_weights is allowed."""
        initial_wealth = 100000.0
        initial_weights = np.array([0.2, 0.3, 0.5])

        est = FollowTheWinner(
            strategy="eg",
            initial_wealth=initial_wealth,
            initial_weights=initial_weights,
            learning_rate=0.05,
        )

        X = np.array([[0.01, 0.02, -0.01]])
        est.fit(X)

        # Should work without error
        assert not hasattr(est, "wealth_")
        assert np.allclose(est.all_weights_[0], initial_weights)

    @pytest.mark.parametrize("initial_wealth", [-1000.0, 0.0], ids=["negative", "zero"])
    def test_nonpositive_wealth_raises_error(self, initial_wealth):
        with pytest.raises(ValueError, match="initial_wealth"):
            est = FollowTheWinner(
                strategy="eg", initial_wealth=initial_wealth, learning_rate=0.05
            )
            X = np.array([[0.01, 0.02, -0.01]])
            est.fit(X)

    def test_array_wealth_shape_mismatch(self):
        """Test array initial_wealth with wrong shape raises error."""
        with pytest.raises(ValueError, match="must have shape"):
            est = FollowTheWinner(
                strategy="eg",
                initial_wealth=np.array([10000.0, 20000.0]),  # Wrong shape
                learning_rate=0.05,
            )
            X = np.array([[0.01, 0.02, -0.01]])  # 3 assets
            est.fit(X)


@pytest.fixture(params=[ExponentiatedGradient, AdaGrad])
def estimator(request):
    return request.param(
        budget=2.0,
        max_weights=2.0,
        initial_weights=[1.0, 1.0],
        store_weights=True,
    )


def test_fit_rejects_portfolio_insolvency_with_valid_asset_returns(estimator):
    # Each asset remains solvent, but borrowing makes portfolio wealth negative:
    # 1 + [1, 1] @ [-0.6, -0.6] = -0.2.
    with pytest.raises(ValueError, match=r"(?i)(wealth|gross|return|positive)"):
        estimator.fit([[-0.6, -0.6]])


@pytest.mark.parametrize("block", [False, True], ids=["one_row", "block"])
def test_insolvency_stops_learning_and_requires_reset(estimator, block):
    estimator.fit([[0.0, 0.0]])
    count = estimator.n_observations_
    history = estimator.all_weights_.copy()
    bad = np.array([[-0.6, -0.6]])
    if block:
        # A later solvent row must not hide the failed observation.
        bad = np.vstack([bad, [0.01, 0.01]])

    with pytest.raises(ValueError, match=r"(?i)(wealth|gross|return|positive)"):
        estimator.partial_fit(bad)

    assert estimator.n_observations_ == count
    assert_allclose(estimator.all_weights_, history)
    with pytest.raises(RuntimeError, match=r"fit.*reset"):
        estimator.partial_fit([[0.01, 0.01]])
    with pytest.raises(RuntimeError, match=r"fit.*reset"):
        estimator.predict([[0.01, 0.01]])

    # Explicit reset restores a usable estimator after the failed stream.
    estimator.fit([[0.0, 0.0]])
    assert estimator.n_observations_ == 1
    assert_allclose(estimator.weights_, [1.0, 1.0], atol=1e-5)


def test_positive_wealth_under_leverage_is_still_supported(estimator):
    estimator.fit([[-0.49, -0.49]])
    expected_gross = 1.0 + estimator.initial_weights_ @ [-0.49, -0.49]
    assert expected_gross > 0.0
    assert estimator.n_observations_ == 1
    assert estimator.loss_ == pytest.approx(-np.log(expected_gross), abs=1e-10)
    assert_allclose(estimator.weights_.sum(), 2.0, atol=1e-7)


def test_fees_cannot_hide_portfolio_insolvency(estimator):
    estimator.set_params(budget=1.0, initial_weights=[0.5, 0.5], management_fees=0.001)
    with pytest.raises(ValueError, match=r"gross returns.*strictly positive"):
        estimator.fit([[-0.9998, -0.9998]])
    with pytest.raises(RuntimeError, match=r"fit.*reset"):
        estimator.partial_fit([[0.01, 0.01]])
