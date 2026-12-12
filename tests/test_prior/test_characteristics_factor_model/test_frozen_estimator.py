import numpy as np
import pytest
from sklearn import config_context
from sklearn.frozen import FrozenEstimator

from skfolio.factor_exposure import GlobalFactor
from skfolio.linear_model import CSLinearRegression
from skfolio.moments.variance import EWVariance
from skfolio.optimization import MeanRisk, RiskBudgeting
from skfolio.prior import CharacteristicsFactorModel

from .conftest import make_panel, passthrough_factor


def test_frozen_factor_model_frontier_and_risk_budgeting():
    rng = np.random.default_rng(42)
    betas = np.tile(np.linspace(0.5, 1.5, 40), (120, 1))
    panel, returns = make_panel(
        betas * rng.normal(0.002, 0.01, (120, 1)) + rng.normal(0, 0.01, betas.shape),
        extra_fields={"beta": betas},
    )
    X = returns.iloc[:, :12]
    model = CharacteristicsFactorModel(factors=[("market", passthrough_factor("beta"))])
    with config_context(enable_metadata_routing=True):
        reference = MeanRisk(prior_estimator=model, efficient_frontier_size=3)
        reference.fit(X, characteristics=panel)

    model.fit(X, characteristics=panel)
    distribution = model.return_distribution_
    prior = FrozenEstimator(model)

    def constraint(w, optimizer):
        assert optimizer.prior_estimator_ is prior
        assert optimizer.prior_estimator_.return_distribution_ is distribution
        return []

    frontier = MeanRisk(
        prior_estimator=prior, efficient_frontier_size=3, add_constraints=constraint
    ).fit(X)
    risk_budgeting = RiskBudgeting(prior_estimator=prior).fit(X)
    assert frontier.prior_estimator_ is risk_budgeting.prior_estimator_ is prior
    np.testing.assert_allclose(frontier.weights_, reference.weights_, atol=1e-4)
    assert model.return_distribution_ is distribution


@pytest.mark.parametrize(
    "params",
    [
        {"cs_regressor": FrozenEstimator(CSLinearRegression())},
        {"idio_variance_estimator": FrozenEstimator(EWVariance())},
        {
            "idio_variance_estimator": FrozenEstimator(EWVariance()),
            "inv_idio_variance_weight_shrinkage": 0.5,
        },
    ],
)
def test_children_requiring_trainable_estimators(params):
    panel, X = make_panel(np.random.default_rng(42).normal(size=(40, 30)))
    model = CharacteristicsFactorModel(
        factors=[("market", passthrough_factor("market_cap"))], **params
    )
    with pytest.raises(TypeError, match="does not accept a frozen"):
        model.fit(X, characteristics=panel)


@pytest.mark.parametrize("method", ["fit", "partial_fit"])
@pytest.mark.parametrize("parameter", ["factors", "currency_factor"])
def test_frozen_factor_exposure_rejected(method, parameter):
    panel, X = make_panel(np.random.default_rng(42).normal(size=(40, 30)))
    exposure = GlobalFactor()
    exposure.fit_transform(panel)
    frozen = FrozenEstimator(exposure)
    if parameter == "currency_factor":
        model = CharacteristicsFactorModel(
            factors=[("market", exposure)], currency_factor=frozen
        )
        fit_params = {"currency_excess_returns": X.iloc[:, :1]}
    else:
        model = CharacteristicsFactorModel(factors=[("market", frozen)])
        fit_params = {}
    with pytest.raises(TypeError, match="frozen factor exposure"):
        getattr(model, method)(X, characteristics=panel, **fit_params)
