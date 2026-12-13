from __future__ import annotations

import numpy as np
import pytest
from sklearn import clone, config_context

from skfolio import RiskMeasure
from skfolio.exceptions import ConvexOptimizationError
from skfolio.moments import ImpliedCovariance
from skfolio.optimization.convex import (
    DistributionallyRobustCVaR,
    MeanRisk,
    ObjectiveFunction,
)
from skfolio.prior import EmpiricalPrior, EntropyPooling, TimeSeriesFactorModel


def test_distributionally_robust_cvar(X_small):
    risk_aversion = 2
    model = DistributionallyRobustCVaR(
        budget=1, min_weights=0, wasserstein_ball_radius=0, risk_aversion=risk_aversion
    )

    p1 = model.fit_predict(X_small)
    w1 = model.weights_

    model2 = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasure.CVAR,
        risk_aversion=risk_aversion,
        budget=1,
        min_weights=0,
    )
    model2.fit(X_small)
    w2 = model2.weights_
    np.testing.assert_almost_equal(w1, w2, 5)
    model.set_params(wasserstein_ball_radius=1e-2)
    p3 = model.fit_predict(X_small)
    assert p1.mean > p3.mean
    assert p1.cvar < p3.cvar


@pytest.mark.parametrize(
    "name, value",
    [
        ("risk_aversion", -0.25),
        ("risk_aversion", np.nan),
        ("risk_aversion", np.inf),
        ("cvar_beta", -0.1),
        ("cvar_beta", 1),
        ("cvar_beta", np.nan),
        ("cvar_beta", False),
        ("cvar_beta", "0.95"),
        ("wasserstein_ball_radius", -0.01),
        ("wasserstein_ball_radius", np.nan),
        ("wasserstein_ball_radius", np.inf),
        ("transaction_costs", -0.01),
        ("transaction_costs", np.nan),
        ("transaction_costs", {"PG": -0.01}),
    ],
)
def test_invalid_parameters(X_small, name, value):
    with pytest.raises(ValueError, match=name):
        DistributionallyRobustCVaR(**{name: value}).fit(X_small)


@pytest.mark.parametrize(
    "previous_weights, costs",
    [({"EXIT": 1.0}, {"EXIT": -0.01}), ({"C": 1.0}, [0, 0, np.inf, 0])],
)
def test_invalid_liquidation_costs(
    previous_weights, costs, nan_investable_test_data, fixed_return_distribution_prior
):
    X, mu, covariance, _ = nan_investable_test_data
    model = DistributionallyRobustCVaR(
        prior_estimator=fixed_return_distribution_prior(mu, covariance),
        previous_weights=previous_weights,
        transaction_costs=costs,
    )
    with pytest.raises(ValueError, match="transaction_costs"):
        model.fit(X)


def test_factor_and_factor_family_constraints(X_small, factors):
    model = DistributionallyRobustCVaR(
        prior_estimator=TimeSeriesFactorModel(
            factor_families=["style", "quality", "style", "defensive", "style"]
        ),
        linear_constraints=["MTUM == 0", "style == 0"],
    )
    model.fit(X_small, factors=factors.loc[X_small.index])

    factor_model = model.prior_estimator_.return_distribution_.factor_model
    exposures = model.weights_ @ factor_model.loading_matrix
    np.testing.assert_almost_equal(exposures[factor_model.factor_names == "MTUM"], [0])
    np.testing.assert_almost_equal(
        exposures[factor_model.factor_families == "style"].sum(), 0
    )


def test_zero_radius_with_costs_and_regularization(X_small):
    params = dict(
        risk_aversion=2,
        min_weights=-0.2,
        previous_weights=1 / X_small.shape[1],
        transaction_costs=0.0005,
        management_fees=np.linspace(0, 0.0002, X_small.shape[1]),
        l1_coef=0.001,
        l2_coef=0.05,
    )
    model = DistributionallyRobustCVaR(wasserstein_ball_radius=0, **params)
    portfolio = model.fit_predict(X_small)
    reference = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasure.CVAR,
        **params,
    ).fit(X_small)

    np.testing.assert_allclose(model.weights_, reference.weights_, atol=1e-5)
    turnover = np.abs(model.weights_ - params["previous_weights"]).sum()
    assert portfolio.total_cost == pytest.approx(params["transaction_costs"] * turnover)
    assert model.problem_values_["objective"] == pytest.approx(
        -reference.problem_values_["objective"], abs=1e-8
    )


def test_costs_and_fees_shift_worst_case_loss(
    nan_investable_test_data, fixed_return_distribution_prior
):
    X, mu, covariance, _ = nan_investable_test_data
    weights = [0.75, -0.25, 0.0, 0.5]
    reference = DistributionallyRobustCVaR(
        prior_estimator=fixed_return_distribution_prior(mu, covariance),
        min_weights=weights,
        max_weights=weights,
        risk_aversion=2,
        scale_objective=3,
    ).fit(X)
    model = clone(reference).set_params(
        previous_weights={"A": 0.5, "C": 0.5},
        transaction_costs={"A": 0.001, "C": 0.002},
        management_fees={"D": 0.0001},
    )
    portfolio = model.fit_predict(X)

    # We buy another 25% of A and liquidate C, which is no longer investable.
    assert portfolio.total_cost == pytest.approx(0.25 * 0.001 + 0.5 * 0.002)
    assert portfolio.total_fee == pytest.approx(0.5 * 0.0001)
    shift = (1 + model.risk_aversion) * (portfolio.total_cost + portfolio.total_fee)
    assert model.problem_values_["objective"] == pytest.approx(
        reference.problem_values_["objective"] + shift, abs=1e-8
    )


@pytest.mark.parametrize(
    "radius, beta", [(0.02, 0.95), (0.1, 0.95), (1.1, 0.95), (0.1, 0)]
)
def test_worst_case_loss_single_asset(radius, beta, fixed_return_distribution_prior):
    model = DistributionallyRobustCVaR(
        prior_estimator=fixed_return_distribution_prior(mu=[0], covariance=[[1]]),
        wasserstein_ball_radius=radius,
        cvar_beta=beta,
    ).fit(np.zeros((2, 1)))

    # Starting at zero, the worst distribution moves as much probability as possible to
    # -100%. CVaR reaches one when this probability covers the entire tail.
    mean_loss = min(radius, 1)
    cvar = min(radius / (1 - model.cvar_beta), 1)
    assert model.problem_values_["objective"] == pytest.approx(mean_loss + cvar)


@pytest.mark.parametrize("risk_aversion, expected_loss", [(1, 2.25), (0, 0.75)])
def test_short_position(risk_aversion, expected_loss, fixed_return_distribution_prior):
    # A rise in the short asset's price can produce an arbitrarily large loss. The worst
    # case spends the entire radius on the steeper piece of the loss.
    model = DistributionallyRobustCVaR(
        prior_estimator=fixed_return_distribution_prior(
            mu=[0, 0], covariance=np.eye(2)
        ),
        budget=0,
        min_weights=[1, -1],
        max_weights=[1, -1],
        risk_aversion=risk_aversion,
        cvar_beta=0.5,
        wasserstein_ball_radius=0.75,
    ).fit(np.zeros((2, 2)))

    assert model.problem_values_["objective"] == pytest.approx(expected_loss)


@pytest.mark.parametrize("radius, expected_loss", [(0.125, 0.75), (0.5, 1.625)])
def test_returns_below_support(radius, expected_loss, fixed_return_distribution_prior):
    returns = np.array([[-1.5], [0.0], [-2.0]])
    prior = fixed_return_distribution_prior(
        mu=[0], covariance=[[1]], sample_weight=np.array([0.25, 0.75, 0.0])
    )
    model = DistributionallyRobustCVaR(
        prior_estimator=prior, cvar_beta=0.5, wasserstein_ball_radius=np.array(radius)
    ).fit(returns.copy())

    # Moving the first observation to -100% costs 0.25 * 0.5. The last observation has
    # zero probability and costs nothing to move.
    assert model.problem_values_["objective"] == pytest.approx(expected_loss)
    assert model.wasserstein_ball_radius == radius
    np.testing.assert_array_equal(
        model.prior_estimator_.return_distribution_.returns, returns
    )


def test_radius_too_small_to_reach_support(fixed_return_distribution_prior):
    model = DistributionallyRobustCVaR(
        prior_estimator=fixed_return_distribution_prior(mu=[0], covariance=[[1]]),
        wasserstein_ball_radius=0.1,
        solver="SCIPY",
    )
    with pytest.raises(ConvexOptimizationError, match="unbounded"):
        model.fit(np.array([[-1.5], [-1.0]]))


def test_float32_scenario_mean():
    returns = np.zeros((1000, 2), dtype=np.float32)
    returns[100:, 0] = 0.1
    returns[::2, 1] = 0.02
    model = DistributionallyRobustCVaR(max_weights=0.6, wasserstein_ball_radius=0).fit(
        returns
    )

    # Both assets return zero in the worst 5% of scenarios, so only the mean determines
    # the allocation.
    weights = np.array([0.6, 0.4])
    np.testing.assert_allclose(model.weights_, weights, atol=1e-6)
    expected_loss = -returns.mean(axis=0, dtype=float) @ weights
    assert model.problem_values_["objective"] == pytest.approx(expected_loss, abs=1e-8)


def test_no_scenario_by_asset_variables(X_small):
    model = DistributionallyRobustCVaR(save_problem=True).fit(X_small)
    n_observations, n_assets = X_small.shape
    # One excess per observation, four variables per asset (weight, two corrections
    # and exposure difference), the CVaR threshold and the Wasserstein multiplier.
    assert model.problem_.size_metrics.num_scalar_variables <= (
        n_observations + 4 * n_assets + 2
    )


def test_metadata_routing(X_small, implied_vol_small):
    with config_context(enable_metadata_routing=True):
        model = DistributionallyRobustCVaR(
            prior_estimator=EmpiricalPrior(
                covariance_estimator=ImpliedCovariance().set_fit_request(
                    implied_vol=True
                )
            )
        )

        with pytest.raises(ValueError, match="`implied_vol` cannot be None"):
            model.fit(X_small)

        model.fit(X_small, implied_vol=implied_vol_small)

    assert model.prior_estimator_.covariance_estimator_.r2_scores_.shape == (20,)


def test_distributionally_robust_cvar_non_investable_nan_assets(
    nan_investable_test_data, fixed_return_distribution_prior
):
    X, mu, covariance, investable_mask = nan_investable_test_data

    model = DistributionallyRobustCVaR(
        prior_estimator=fixed_return_distribution_prior(mu=mu, covariance=covariance),
        wasserstein_ball_radius=0.001,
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


def test_optim_with_equal_weighted_sample_weight(X_small):
    """No sample weight and equal-weighted sample weight should give the same result"""
    ref = DistributionallyRobustCVaR()
    ref.fit(X_small)

    model = DistributionallyRobustCVaR(prior_estimator=EntropyPooling())
    model.fit(X_small)

    np.testing.assert_almost_equal(model.weights_, ref.weights_, 6)


@pytest.mark.parametrize(
    "view_params,expected_weights",
    [
        (
            dict(cvar_views=["PG == 0.06"]),
            [
                1.23663e-10,
                4.55651e-11,
                9.95123e-02,
                4.30269e-11,
                9.95123e-02,
                9.95123e-02,
                4.00570e-10,
                9.95123e-02,
                9.95123e-02,
                6.63676e-10,
                9.95123e-02,
                9.95123e-02,
                2.52827e-10,
                3.93614e-09,
                9.95123e-02,
                1.76854e-09,
                3.09124e-10,
                9.95123e-02,
                4.87690e-03,
                9.95123e-02,
            ],
        ),
    ],
)
def test_sample_weight(X_small, view_params, expected_weights):
    ref = DistributionallyRobustCVaR(wasserstein_ball_radius=0.005)
    ref.fit(X_small)

    model = clone(ref)
    model = model.set_params(prior_estimator=EntropyPooling(**view_params))
    model.fit(X_small)

    assert model.weights_[15] < ref.weights_[15]

    np.testing.assert_almost_equal(model.weights_, expected_weights, 5)

    ref_ptf = ref.predict(X_small)
    ptf = model.predict(X_small)

    assert ref_ptf.cvar < ptf.cvar

    sample_weight = model.prior_estimator_.return_distribution_.sample_weight

    ref_ptf.sample_weight = sample_weight
    ptf.sample_weight = sample_weight

    assert ref_ptf.cvar > ptf.cvar


def test_distributionally_robust_cvar_non_default_solver():
    # Any solver other than CLARABEL falls through to empty params. SCIPY ships
    # with cvxpy, so it is available wherever skfolio is installed.
    rng = np.random.default_rng(0)
    X = rng.normal(0.0005, 0.01, (60, 6))
    model = DistributionallyRobustCVaR(solver="SCIPY")
    model.fit(X)
    assert model._solver_params == {}
    np.testing.assert_almost_equal(np.sum(model.weights_), 1.0, 4)
