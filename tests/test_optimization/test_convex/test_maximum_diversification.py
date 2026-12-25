from __future__ import annotations

import numpy as np
import pytest
from sklearn import clone, config_context

from skfolio.exceptions import ConvexOptimizationError
from skfolio.measures import RiskMeasure
from skfolio.moments import EWCovariance, EWMu, ImpliedCovariance
from skfolio.optimization.convex import (
    MaximumDiversification,
    MeanRisk,
    ObjectiveFunction,
)
from skfolio.prior import EmpiricalPrior, TimeSeriesFactorModel


@pytest.mark.parametrize("first_method", ["fit", "partial_fit"])
def test_partial_fit_maximizes_diversification(first_method):
    rng = np.random.default_rng(9)
    X = rng.normal(-0.03, 0.01, (120, 4)) * [1, 2, 3, 4]
    prior = EmpiricalPrior(mu_estimator=EWMu(), covariance_estimator=EWCovariance())
    model = MaximumDiversification(prior_estimator=prior)
    original_params = model.get_params()

    def weighted_volatilities(w, estimator):
        covariance = estimator.prior_estimator_.return_distribution_.covariance
        return np.sqrt(np.diag(covariance)) @ w

    reference = MeanRisk(
        prior_estimator=clone(prior),
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        overwrite_expected_return=weighted_volatilities,
    )
    getattr(model, first_method)(X[:60])
    getattr(reference, first_method)(X[:60])
    fitted_prior = model.prior_estimator_
    model.partial_fit(X[60:])
    reference.partial_fit(X[60:])
    assert model.prior_estimator_ is fitted_prior
    assert model.get_params() == original_params
    np.testing.assert_array_equal(fitted_prior.return_distribution_.returns, X)
    np.testing.assert_allclose(model.weights_, reference.weights_, atol=1e-6)
    covariance = fitted_prior.return_distribution_.covariance
    numerator = np.sqrt(np.diag(covariance)) @ model.weights_
    np.testing.assert_allclose(model.problem_values_["expected_return"], numerator)


def test_maximum_diversification(X):
    model = MaximumDiversification()
    model.fit(X)
    ptf = model.predict(X)
    diversification = (
        model.problem_values_["expected_return"] / model.problem_values_["risk"]
    )
    np.testing.assert_almost_equal(ptf.diversification, diversification, 3)


@pytest.mark.parametrize("budget, fee", [(2.0, 0.0), (1.0, -0.01)])
def test_diversification_above_risk_free_rate(
    fixed_return_distribution_prior, budget, fee
):
    prior = fixed_return_distribution_prior([0.0, 0.0], np.eye(2) * 0.01**2)
    model = MaximumDiversification(
        prior_estimator=prior, budget=budget, management_fees=fee, risk_free_rate=0.015
    ).fit(np.eye(2))
    np.testing.assert_allclose(model.weights_, [budget / 2] * 2, atol=1e-6)


@pytest.mark.parametrize(
    "mu, min_return",
    [([0.02, 0.0], [0.006, 0.0134]), ([-0.01, -0.03], [-0.024, -0.0166])],
)
def test_min_return_after_costs_and_fees(
    fixed_return_distribution_prior, mu, min_return
):
    prior = fixed_return_distribution_prior(mu, np.eye(2) * 0.01**2)
    model = MaximumDiversification(
        prior_estimator=prior,
        previous_weights=[0.5, 0.5],
        transaction_costs=0.001,
        management_fees=0.002,
        min_return=min_return,
    ).fit(np.eye(2))
    # The second target requires 80% in the first asset after paying 0.002 in fees and
    # 0.6 * 0.001 in transaction costs.
    np.testing.assert_allclose(model.weights_, [[0.5, 0.5], [0.8, 0.2]], atol=1e-5)


@pytest.mark.parametrize("first_volatility", [0.0009, 0.01])
def test_min_return_comparison_portfolio(
    fixed_return_distribution_prior, first_volatility
):
    # The greedy portfolio selects the more volatile asset. Only the second asset meets
    # the return floor, and investing in it requires a factor of 2,000.
    prior = fixed_return_distribution_prior(
        [0.0, 0.004], np.diag([first_volatility, 0.001001]) ** 2
    )
    model = MaximumDiversification(
        prior_estimator=prior,
        min_return=0.004,
        risk_free_rate=0.001,
        threshold_long=0.05,
        solver="SCIP",
    ).fit(np.eye(2))
    np.testing.assert_allclose(model.weights_, [0, 1], atol=1e-6)


def test_min_return_above_maximum_expected_return_is_infeasible(
    fixed_return_distribution_prior,
):
    # The weighted volatilities (0.02) exceed min_return but no portfolio does.
    prior = fixed_return_distribution_prior([0.01, 0.0], np.eye(2) * 0.02**2)
    model = MaximumDiversification(prior_estimator=prior, min_return=0.011)
    with pytest.raises(ConvexOptimizationError, match="infeasible"):
        model.fit(np.eye(2))


def test_maximum_diversification_factor(X, factors):
    model = MaximumDiversification(prior_estimator=TimeSeriesFactorModel())
    model.fit(X, factors=factors)
    ptf = model.predict(X)
    diversification = (
        model.problem_values_["expected_return"] / model.problem_values_["risk"]
    )

    with pytest.raises(AssertionError, match="Arrays are not almost equal"):
        np.testing.assert_almost_equal(ptf.diversification, diversification, 3)


def test_maximum_diversification_factor_constraint(X, factors):
    factor_returns = factors.rename(columns={"MTUM": "Momentum"})
    model = MaximumDiversification(
        prior_estimator=TimeSeriesFactorModel(),
        linear_constraints=["Momentum == 0"],
    )
    model.fit(X, factors=factor_returns)

    factor_model = model.prior_estimator_.return_distribution_.factor_model
    momentum_exposure = model.weights_ @ factor_model.loading_matrix[:, 0]

    np.testing.assert_almost_equal(momentum_exposure, 0.0)


def test_maximum_diversification_factor_family_constraint(X, factors):
    factor_returns = factors.rename(columns={"MTUM": "Momentum"})
    factor_families = ["style", "quality", "style", "defensive", "style"]
    model = MaximumDiversification(
        prior_estimator=TimeSeriesFactorModel(factor_families=factor_families),
        linear_constraints=["style <= -0.05"],
    )
    model.fit(X, factors=factor_returns)

    factor_model = model.prior_estimator_.return_distribution_.factor_model
    style_mask = factor_model.factor_families == "style"
    family_exposure = (
        model.weights_ @ factor_model.loading_matrix[:, style_mask]
    ).sum()

    assert family_exposure <= -0.05


def test_metadata_routing(X, implied_vol):
    with config_context(enable_metadata_routing=True):
        model = MaximumDiversification(
            prior_estimator=EmpiricalPrior(
                covariance_estimator=ImpliedCovariance().set_fit_request(
                    implied_vol=True
                )
            )
        )

        with pytest.raises(ValueError, match="`implied_vol` cannot be None"):
            model.fit(X)

        model.fit(X, implied_vol=implied_vol)

    assert model.prior_estimator_.covariance_estimator_.r2_scores_.shape == (20,)


def test_maximum_diversification_non_investable_nan_assets(
    nan_investable_test_data, fixed_return_distribution_prior
):
    X, mu, covariance, investable_mask = nan_investable_test_data

    model = MaximumDiversification(
        prior_estimator=fixed_return_distribution_prior(mu=mu, covariance=covariance),
    )
    model.fit(X)

    return_distribution = model.prior_estimator_.return_distribution_
    assert return_distribution.n_assets == X.shape[1]
    assert return_distribution.n_investable_assets == np.count_nonzero(investable_mask)
    np.testing.assert_array_equal(model.investable_mask_, investable_mask)
    assert model.weights_.shape == (X.shape[1],)
    assert np.isfinite(model.weights_).all()
    np.testing.assert_allclose(model.weights_[~investable_mask], 0)
    np.testing.assert_allclose(model.weights_.sum(), 1)

    portfolio = model.predict(X)
    expected_returns = (
        X.iloc[:, investable_mask].to_numpy() @ model.weights_[investable_mask]
    )
    np.testing.assert_allclose(portfolio.returns, expected_returns)
