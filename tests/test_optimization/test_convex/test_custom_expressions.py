"""Tests for the custom expression hooks of convex optimization estimators:
`add_objective`, `add_constraints` and `overwrite_expected_return`.

The tests cover the docstring examples of these parameters and the one or two
positional arguments dispatch of `_call_custom_func`.
"""

from __future__ import annotations

import functools

import cvxpy as cp
import numpy as np
import pytest

from skfolio import RiskMeasure
from skfolio.optimization import (
    MaximumDiversification,
    MeanRisk,
    ObjectiveFunction,
    RiskBudgeting,
)


def test_add_constraints_single_argument(X_medium):
    # Effective number of assets of at least 20 (docstring example).
    model = MeanRisk(add_constraints=lambda w: cp.sum_squares(w) <= 1 / 20)
    model.fit(X_medium)
    hhi = np.sum(model.weights_**2)
    assert hhi <= 1 / 20 + 1e-8

    # The unconstrained minimum variance portfolio is more concentrated, so the
    # constraint is active and binds.
    ref = MeanRisk().fit(X_medium)
    assert np.sum(ref.weights_**2) > 1 / 20
    np.testing.assert_allclose(hhi, 1 / 20, rtol=1e-4)


def test_add_constraints_with_estimator_argument(X_medium):
    # Position risk cap using the fitted prior (docstring example).
    seen = {}

    def position_risk_cap(w, model):
        seen["estimator"] = model
        covariance = model.prior_estimator_.return_distribution_.covariance
        vols = np.sqrt(np.diag(covariance))
        return cp.multiply(vols, w) <= 0.002

    model = MeanRisk(add_constraints=position_risk_cap)
    model.fit(X_medium)

    assert seen["estimator"] is model
    vols = np.sqrt(np.diag(model.prior_estimator_.return_distribution_.covariance))
    assert np.max(model.weights_ * vols) <= 0.002 + 1e-8


def test_add_constraints_list_of_constraints(X_small):
    model = MeanRisk(
        add_constraints=lambda w: [w[0] >= 0.05, cp.sum_squares(w) <= 1 / 10]
    )
    model.fit(X_small)
    assert model.weights_[0] >= 0.05 - 1e-8
    assert np.sum(model.weights_**2) <= 1 / 10 + 1e-8


@pytest.mark.parametrize("attributes", [{"boolean": True}, {"integer": True}])
def test_custom_constraints_require_mip_solver(X_small, attributes):
    model = MeanRisk(add_constraints=lambda w: w <= cp.Variable(w.shape, **attributes))
    with pytest.raises(ValueError, match="require a mixed-integer solver"):
        model.fit(X_small)


@pytest.mark.parametrize(
    "model",
    [
        MeanRisk(objective_function=ObjectiveFunction.MAXIMIZE_RATIO),
        MaximumDiversification(),
        RiskBudgeting(),
    ],
)
def test_custom_constraints_on_asset_weights(model, X_small):
    seen = []

    def constraints(w, optimizer):
        seen.append(optimizer)
        return [w[0] == 0.1, cp.sum_squares(w) <= 0.12]

    model.set_params(add_constraints=constraints).fit(X_small)
    assert seen == [model]
    assert model.problem_values_["factor"] != pytest.approx(1)
    assert model.weights_[0] == pytest.approx(0.1, abs=1e-6)
    assert np.sum(model.weights_**2) <= 0.12 + 1e-6


@pytest.mark.parametrize("factor", [0.2, 2.5])
@pytest.mark.parametrize("bounded", [False, True])
def test_custom_turnover(fixed_return_distribution_prior, factor, bounded):
    previous_weights = np.array([0.2, 0.3, 0.5])

    def constraints(w):
        changes = cp.Variable(3, bounds=[0, 0.05]) if bounded else cp.Variable(3)
        return [
            changes >= w - previous_weights,
            changes >= previous_weights - w,
            cp.sum(changes) <= 0.2,
        ]

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        prior_estimator=fixed_return_distribution_prior([0.001] * 3, np.eye(3)),
        risk_free_rate=0.001 * (1 - 1 / factor),
        add_constraints=constraints,
    ).fit(np.eye(3))
    expected = [0.25, 0.3, 0.45] if bounded else [0.3, 0.3, 0.4]
    np.testing.assert_allclose(model.weights_, expected, atol=1e-4)


def test_custom_constraint_parameter_updates(fixed_return_distribution_prior):
    scale = cp.Parameter(nonneg=True, value=1.0)
    variables = []

    def constraints(w):
        variables.append(w)
        return cp.norm(scale * (w - [0.5, 0.5])) <= np.sqrt(2) * 0.1

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        prior_estimator=fixed_return_distribution_prior([0.001] * 2, np.diag([1, 9])),
        risk_free_rate=0.0005,
        add_constraints=constraints,
        save_problem=True,
    ).fit(np.eye(2))
    assert model.weights_[0] == pytest.approx(0.6)
    scale.value = 2.0
    model.problem_.solve(solver="CLARABEL", enforce_dpp=True)
    (w,) = variables
    assert w.value[0] / w.value.sum() == pytest.approx(0.55)


def test_affine_parameter_with_nonlinear_constraint(fixed_return_distribution_prior):
    limit = cp.Parameter(nonneg=True, value=0.5)
    variables = []

    def constraints(w):
        variables.append(w)
        # Only the affine constraint depends on the parameter.
        return [w[0] <= limit**2, cp.sum_squares(w) <= 1]

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        prior_estimator=fixed_return_distribution_prior([0.001] * 2, np.diag([1, 9])),
        risk_free_rate=0.0005,
        add_constraints=constraints,
        save_problem=True,
    ).fit(np.eye(2))
    assert model.weights_[0] == pytest.approx(0.25)
    limit.value = 0.7
    model.problem_.solve(solver="CLARABEL", ignore_dpp=True)
    (w,) = variables
    assert w.value[0] / w.value.sum() == pytest.approx(0.49)


def test_non_dpp_custom_constraint(fixed_return_distribution_prior):
    matrix = cp.Parameter((2, 2), PSD=True, value=np.eye(2))
    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        prior_estimator=fixed_return_distribution_prior([0.001] * 2, np.diag([1, 9])),
        risk_free_rate=0.0005,
        add_constraints=lambda w: cp.quad_form(w, matrix) <= 0.58,
    )
    model.fit(np.eye(2))
    assert model.weights_[0] == pytest.approx(0.7, abs=1e-5)
    matrix.value = np.eye(2) * 0.58 / 0.52
    model.fit(np.eye(2))
    assert model.weights_[0] == pytest.approx(0.6, abs=1e-5)
    with pytest.raises(ValueError, match="DPP"):
        model.set_params(save_problem=True).fit(np.eye(2))


def test_shared_auxiliary_variable(fixed_return_distribution_prior):
    turnover = cp.Variable(2, nonneg=True)

    def constraints(w):
        return [turnover >= w - 0.5, turnover >= 0.5 - w, turnover <= 0.3]

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        prior_estimator=fixed_return_distribution_prior([0.001] * 2, np.diag([1, 9])),
        risk_free_rate=0.0005,
        add_constraints=constraints,
        add_objective=lambda w: 100 * cp.sum(turnover),
    ).fit(np.eye(2))
    np.testing.assert_allclose(model.weights_, [0.5, 0.5], atol=1e-6)

    turnover = cp.Variable(2, bounds=[0, 0.3])
    with pytest.raises(ValueError, match="shared across callbacks"):
        model.fit(np.eye(2))


@pytest.mark.parametrize(
    "constraint, message",
    [
        (lambda w: cp.sum_squares(w) >= 0.5, "DCP"),
        (lambda w: w <= cp.Variable(integer=True), "continuous or Boolean"),
        (lambda w: w <= cp.Variable(boolean=True), "RiskBudgeting"),
        (lambda w: w <= cp.Variable(w.shape, boolean=[(0,)]), "fully Boolean"),
        (lambda w: cp.constraints.FiniteSet(w, [0.1, 0.2]), "FiniteSet"),
    ],
)
def test_unsupported_scaled_constraints(X_small, constraint, message):
    with pytest.raises(ValueError, match=message):
        RiskBudgeting(add_constraints=constraint).fit(X_small)


def test_add_objective_with_estimator_argument(X_medium):
    seen = {}

    def diversification_penalty(w, model):
        seen["estimator"] = model
        return 10.0 * cp.sum_squares(w)

    model = MeanRisk(add_objective=diversification_penalty).fit(X_medium)
    ref = MeanRisk().fit(X_medium)

    assert seen["estimator"] is model
    # The penalty dominates the variance objective and spreads the weights.
    assert np.sum(model.weights_**2) < np.sum(ref.weights_**2)


def test_overwrite_expected_return_matches_native_utility(X_medium):
    # Volatility drag adjustment (docstring example). Maximizing the adjusted
    # expected return mu @ w - 0.5 * w.T @ covariance @ w is equivalent to the
    # native mean-variance utility with a risk aversion of 0.5.
    def geometric_expected_return(w, model):
        dist = model.prior_estimator_.return_distribution_
        return dist.mu @ w - 0.5 * cp.quad_form(w, dist.covariance)

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        overwrite_expected_return=geometric_expected_return,
    ).fit(X_medium)

    ref = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasure.VARIANCE,
        risk_aversion=0.5,
    ).fit(X_medium)

    # The two paths use different default objective scalings, so the solutions
    # only agree up to solver tolerance.
    np.testing.assert_allclose(model.weights_, ref.weights_, atol=1e-3)


def test_custom_func_without_code_object_raises(X_small):
    model = MeanRisk(
        add_constraints=functools.partial(lambda w, scale: w >= 0, scale=1.0)
    )
    with pytest.raises(ValueError, match="Custom functions is invalid"):
        model.fit(X_small)


def test_custom_func_too_many_arguments_raises(X_small):
    model = MeanRisk(add_constraints=lambda w, estimator, extra: w >= 0)
    with pytest.raises(
        ValueError, match="Custom functions must have 1 or 2 positional arguments"
    ):
        model.fit(X_small)


def test_custom_func_internal_error_raises_type_error(X_small):
    def failing_constraint(w):
        raise RuntimeError("boom")

    model = MeanRisk(add_constraints=failing_constraint)
    with pytest.raises(TypeError, match="Error while calling add_constraint"):
        model.fit(X_small)
