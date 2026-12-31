"""Public mean-reversion parameter routing and independent update references."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone

from skfolio.moments import EWCovariance, EWMu
from skfolio.optimization.online import (
    OnlineMovingAverageReversion,
    PassiveAggressiveMeanReversion,
)
from skfolio.optimization.online._loser import FollowTheLoser
from skfolio.prior import EmpiricalPrior


@pytest.fixture(params=[OnlineMovingAverageReversion, PassiveAggressiveMeanReversion])
def estimator_cls(request):
    return request.param


@pytest.fixture
def prior():
    return EmpiricalPrior(
        mu_estimator=EWMu(min_observations=1),
        covariance_estimator=EWCovariance(min_observations=2),
    )


@pytest.mark.parametrize("variant", ["simple", "slack_linear", "slack_quadratic"])
def test_pamr_public_variant_matches_closed_form(variant):
    model = PassiveAggressiveMeanReversion().set_params(
        variant=variant, aggressiveness=0.1
    )
    model = clone(model)
    model.partial_fit([[0.2, -0.1]])
    # At uniform weights the loss is 0.05 and squared centered norm is 0.045.
    tau = 0.05 / 0.045
    if variant == "slack_linear":
        tau = min(0.1, tau)
    elif variant == "slack_quadratic":
        tau = 0.05 / (0.045 + 1 / (2 * 0.1))
    expected = np.array([0.5, 0.5]) - tau * np.array([0.15, -0.15])
    assert_allclose(model.weights_, expected, atol=1e-10)
    reference = FollowTheLoser(
        strategy="pamr", pamr_variant=variant, pamr_C=0.1, update_mode="pa"
    ).fit([[0.2, -0.1]])
    assert_allclose(model.weights_, reference.weights_)


@pytest.mark.parametrize("params", [{"variant": "invalid"}, {"aggressiveness": 0}])
def test_pamr_public_parameter_validation(params):
    with pytest.raises(ValueError):
        PassiveAggressiveMeanReversion(**params).fit([[0.01, -0.01]])


@pytest.mark.xfail(
    strict=True, reason="First prior update rewrites the initial weights"
)
def test_prior_preserves_pre_observation_target(estimator_cls, prior):
    model = estimator_cls(prior_estimator=prior, min_return=0.08, store_weights=True)
    for row in ([0.1, 0.0], [0.0, 0.1]):
        model.fit([row])
        assert model.weights_ @ row >= 0.08 - 1e-7
        assert_allclose(model.initial_weights_, [0.5, 0.5], atol=1e-7)
        assert_allclose(model.all_weights_[0], model.initial_weights_)
        assert_allclose(model.loss_, -np.log1p(0.05), atol=1e-7)


@pytest.mark.xfail(
    strict=True, reason="The first PAMR step starts from the new constraint"
)
def test_executed_pamr_target_is_the_center_of_the_first_update(prior):
    def limit(w, model):
        if not hasattr(model, "prior_estimator_"):
            return w[0] <= 1
        return w[0] <= 2 * model.prior_estimator_.return_distribution_.returns[0, 0]

    model = PassiveAggressiveMeanReversion(
        prior_estimator=prior,
        add_constraints=limit,
        variant="slack_linear",
        aggressiveness=0.1,
        store_weights=True,
    )
    path = model.fit_predict(np.array([[0.2, -0.1]]))
    assert_allclose(path.returns, [0.05], atol=1e-7)
    assert_allclose(model.all_weights_[0], path[0].weights, atol=1e-7)
    # Start at [.5, .5], take the step to [.485, .515], then cap asset 0.
    assert_allclose(model.weights_, [0.4, 0.6], atol=1e-6)


@pytest.mark.xfail(strict=True, reason="Nonpositive portfolio wealth is clipped")
@pytest.mark.parametrize("asset_return", [-0.5, -0.75])
def test_insolvent_leveraged_position_requires_reset(estimator_cls, asset_return):
    model = estimator_cls(budget=2, max_weights=2)
    with pytest.raises(ValueError, match=r"gross returns.*strictly positive"):
        model.partial_fit([[asset_return, asset_return]])
    with pytest.raises(RuntimeError, match="reset"):
        model.partial_fit([[0.0, 0.0]])
    model.fit([[0.0, 0.0]])
    assert model.n_observations_ == 1
    assert model.loss_ == pytest.approx(0.0)


@pytest.mark.xfail(strict=True, reason="Positive gross returns are floored")
def test_tiny_positive_wealth_preserves_exact_loss(estimator_cls):
    r = -1.0 + 5e-14
    model = estimator_cls().fit([[r, r]])
    assert_allclose(model.loss_, -np.log1p(r))


@pytest.mark.xfail(strict=True, reason="The PA margin omits cash or financing")
@pytest.mark.parametrize("budget", [0.5, 1.2])
@pytest.mark.parametrize(
    "model,expected",
    [
        (PassiveAggressiveMeanReversion(), [1 / 3, 2 / 3]),
        (OnlineMovingAverageReversion(window=2, epsilon=1), [0.4, 0.6]),
    ],
    ids=["pamr", "olmar"],
)
def test_passive_aggressive_margin_includes_residual_cash(model, expected, budget):
    # At unit margin, net return after reallocation is zero. PAMR uses
    # [.2, -.1], OLMAR uses the relative price forecast minus one [-1/12, 1/18].
    fitted = clone(model).set_params(budget=budget).fit([[0.2, -0.1]])
    assert_allclose(fitted.weights_, budget * np.array(expected), atol=1e-9)
