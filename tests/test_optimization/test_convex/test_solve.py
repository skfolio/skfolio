"""Shared solver validation and reporting, independent of the risk formulation."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from skfolio import Portfolio, RiskMeasure
from skfolio.exceptions import ConvexOptimizationError
from skfolio.optimization import (
    DistributionallyRobustCVaR,
    MeanRisk,
    ObjectiveFunction,
    RiskBudgeting,
)
from skfolio.optimization.convex._base import (
    _measure_reported_risk,
    _solve,
    _solve_error_message,
)
from skfolio.prior import ReturnDistribution


@pytest.mark.parametrize("params_string", ["", " with parameters 0.1"])
@pytest.mark.parametrize(
    ("status", "expected", "reduced_accuracy"),
    [
        (cp.INFEASIBLE, "no solution satisfies all constraints", False),
        (cp.UNBOUNDED, "the objective can improve without limit", False),
        (cp.INFEASIBLE_INACCURATE, "reports infeasibility", True),
        (cp.UNBOUNDED_INACCURATE, "reports unboundedness", True),
        (
            cp.settings.INFEASIBLE_OR_UNBOUNDED,
            "but cannot distinguish between the two",
            False,
        ),
        (cp.SOLVER_ERROR, "Solver 'CLARABEL' failed", False),
        (cp.USER_LIMIT, "reached its iteration or time limit", False),
        (None, "Solver 'CLARABEL' failed", False),
    ],
)
def test_solve_error_message_depends_on_status(
    status, expected, reduced_accuracy, params_string
):
    message = _solve_error_message("CLARABEL", status, params_string)
    assert expected in message
    assert "Solver 'CLARABEL'" in message
    if params_string:
        assert params_string in message
    else:
        assert "with parameters" not in message
    assert ("reduced numerical accuracy" in message) == reduced_accuracy
    if reduced_accuracy:
        assert "Check solver settings and problem scaling" in message
        assert "try another solver" in message


@pytest.fixture
def solve_kwargs():
    weights = cp.Variable(2)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(weights)), [cp.sum(weights) == 1])
    return dict(
        w=weights,
        factor=cp.Constant(1),
        reporting_expressions={},
        problem=problem,
        solver="CLARABEL",
        solver_params={},
    )


@pytest.mark.parametrize("status", [cp.OPTIMAL_INACCURATE, cp.USER_LIMIT])
def test_usable_nonoptimal_solution_warns(solve_kwargs, monkeypatch, status):
    problem = solve_kwargs["problem"]
    original_solve = problem.solve

    def solve(**kwargs):
        result = original_solve(**kwargs)
        problem._status = status
        return result

    monkeypatch.setattr(problem, "solve", solve)
    with pytest.warns(UserWarning, match="Solution may be inaccurate"):
        weights, _ = _solve(**solve_kwargs)
    np.testing.assert_allclose(weights, [0.5, 0.5], atol=1e-8)


@pytest.mark.parametrize("min_return", [None, [0.0, 1e-5]])
@pytest.mark.parametrize(
    "params",
    [
        # One of the weights is -0.23.
        dict(
            risk_measure=RiskMeasure.CVAR,
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            solver_params={"max_iter": 1},
        ),
        # One of the weights is -0.38, but the scaled constraint violations are small.
        dict(
            risk_measure=RiskMeasure.EVAR,
            scale_constraints=1e-4,
            solver_params={"max_iter": 2},
        ),
    ],
)
def test_solver_limit_with_violated_constraints_is_rejected(params, min_return):
    returns = np.random.default_rng(0).normal(5e-4, 0.01, (100, 3))
    model = MeanRisk(min_return=min_return, **params)
    with pytest.raises(ConvexOptimizationError, match="iteration or time limit"):
        model.fit(returns)


@pytest.mark.parametrize("scale", [1e-2, 1e2])
@pytest.mark.parametrize("factor", [1e-2, 1e2])
@pytest.mark.parametrize("budget_error,is_usable", [(5e-4, True), (5e-2, False)])
def test_solver_limit_tolerance_applies_to_final_weights(
    monkeypatch, scale, factor, budget_error, is_usable
):
    w = cp.Variable(2)
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(w)), [cp.sum(w) * scale == factor * scale]
    )
    final_weights = np.array([0.5, 0.5 + budget_error])

    def solve(**kwargs):
        w.save_value(final_weights * factor)
        problem._status = cp.USER_LIMIT

    monkeypatch.setattr(problem, "solve", solve)
    expectation = (
        pytest.warns(UserWarning, match="Solution may be inaccurate")
        if is_usable
        else pytest.raises(ConvexOptimizationError, match="iteration or time limit")
    )
    with expectation:
        weights, _ = _solve(
            w=w,
            factor=cp.Constant(factor),
            reporting_expressions={},
            problem=problem,
            solver="CLARABEL",
            solver_params={},
            scale_constraints=scale,
        )
        np.testing.assert_allclose(weights, final_weights)


@pytest.mark.parametrize(
    "value", [None, 0.0, -1.0, 1e-14, 1e-12, np.nan, np.inf, -np.inf]
)
def test_invalid_normalization_factor_is_rejected(solve_kwargs, value):
    factor = cp.Variable()
    factor.save_value(None if value is None else np.asarray(value))
    solve_kwargs["factor"] = factor
    with pytest.raises(ConvexOptimizationError, match="invalid homogenization factor"):
        _solve(**solve_kwargs)


@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.VARIANCE, RiskMeasure.GINI_MEAN_DIFFERENCE]
)
@pytest.mark.parametrize("raise_on_failure", [True, False])
def test_ratio_with_zero_normalization_factor_is_rejected(
    risk_measure, raise_on_failure
):
    returns = np.random.default_rng(2).normal(0, 0.01, (20, 3))
    returns += np.array([0.001, 0.002, 0.004]) - returns.mean(axis=0)
    # Together with the default budget, this equality forces factor == 0.
    # A solver can return a tiny positive residual instead of exact zero.
    model = MeanRisk(
        risk_measure=risk_measure,
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        min_weights=None,
        max_weights=None,
        linear_constraints=["A + B + C == 0"],
        raise_on_failure=raise_on_failure,
        save_problem=True,
    )
    expectation = (
        pytest.raises(ConvexOptimizationError, match="invalid homogenization factor")
        if raise_on_failure
        else pytest.warns(UserWarning, match="invalid homogenization factor")
    )
    with expectation:
        model.fit(pd.DataFrame(returns, columns=["A", "B", "C"]))
    assert model.problem_values_ is None
    if not raise_on_failure:
        assert model.weights_ is None
    assert isinstance(model.problem_, cp.Problem)


@pytest.mark.parametrize("invalid_weight", [np.nan, np.inf, -np.inf])
def test_non_finite_solver_weights_are_rejected(
    solve_kwargs, monkeypatch, invalid_weight
):
    problem = solve_kwargs["problem"]

    def solve(**kwargs):
        solve_kwargs["w"].save_value(np.array([invalid_weight, 1.0]))
        problem._status = cp.OPTIMAL

    monkeypatch.setattr(problem, "solve", solve)
    with pytest.raises(ConvexOptimizationError, match="non-finite weights"):
        _solve(**solve_kwargs)


@pytest.mark.parametrize(
    "expression",
    [cp.Constant(np.nan), cp.Constant(np.inf), cp.Constant(-np.inf), cp.Variable()],
)
def test_non_finite_reported_values_are_rejected(solve_kwargs, expression):
    solve_kwargs["reporting_expressions"] = {"risk": expression}
    with pytest.raises(ConvexOptimizationError, match="non-finite 'risk'"):
        _solve(**solve_kwargs)


def test_reported_risk_rejects_unsolved_scenario_returns():
    risk = _measure_reported_risk(cp.Variable(2), np.mean)
    with pytest.raises(ConvexOptimizationError, match="solved scenario returns"):
        _ = risk.value


def test_reported_value_normalization_overflow_is_rejected(solve_kwargs):
    factor = cp.Constant(1e-11)
    solve_kwargs["factor"] = factor
    solve_kwargs["reporting_expressions"] = {"risk": cp.Constant(1e308) / factor}
    with pytest.raises(ConvexOptimizationError, match="non-finite 'risk'"):
        _solve(**solve_kwargs)


def test_quadratic_risk_normalization_overflow_is_rejected(solve_kwargs):
    factor = cp.Constant(1e-5)
    solve_kwargs["factor"] = factor
    solve_kwargs["reporting_expressions"] = {
        "risk": cp.Constant(1e300) / factor / factor
    }
    with pytest.raises(ConvexOptimizationError, match="non-finite 'risk'"):
        _solve(**solve_kwargs)


@pytest.mark.parametrize(
    "risk_measure,first_weight",
    [
        pytest.param(RiskMeasure.WORST_REALIZATION, 3.0, id="scenario-returns"),
        pytest.param(RiskMeasure.MAX_DRAWDOWN, 2.0, id="cumulative-returns"),
        pytest.param(RiskMeasure.EVAR, 2.0, id="loss-spread"),
    ],
)
def test_sweep_continues_after_risk_reporting_overflows(risk_measure, first_weight):
    model = MeanRisk(risk_measure=risk_measure, raise_on_failure=False)
    model._set_scales()
    model._set_solver_params(default=None)
    distribution = ReturnDistribution(
        mu=np.zeros(1),
        covariance=np.eye(1),
        returns=np.array([[8e307], [8e307], [-4e307]]),
    )
    w = cp.Variable(1)
    target_weight = cp.Parameter()
    factor = cp.Constant(16)
    risk = model._cvx_reported_risk(cp.Constant(0), distribution, w, factor)
    # Both scaled holdings overflow in the first scenario. In portfolio units,
    # only the first allocation overflows during reporting.
    problem = cp.Problem(cp.Minimize(0), [w[0] == target_weight * factor])
    with pytest.warns(UserWarning, match="non-finite 'risk'"):
        model._solve_problem(
            problem,
            w,
            factor,
            parameters_values=[(target_weight, [first_weight, 0.25])],
            reporting_expressions={"risk": risk},
        )
    assert np.isnan(model.weights_[0]).all()
    assert model.problem_values_[0] is None
    assert model.problem_values_[1]["risk"] == pytest.approx(1e307)
    np.testing.assert_allclose(model.weights_[1], [0.25])


def test_sweep_continues_after_risk_reporting_measure_error(monkeypatch):
    def flaky_cvar(returns, beta=0.95, sample_weight=None):
        if returns[0] > 0.02:
            raise ValueError("bracket failure")
        return float(-np.min(returns))

    monkeypatch.setattr("skfolio.measures.cvar", flaky_cvar)
    model = MeanRisk(risk_measure=RiskMeasure.CVAR, raise_on_failure=False)
    model._set_scales()
    model._set_solver_params(default=None)
    distribution = ReturnDistribution(
        mu=np.zeros(1),
        covariance=np.eye(1),
        returns=np.array([[0.05], [-0.01], [0.02]]),
    )
    w = cp.Variable(1)
    target_weight = cp.Parameter()
    factor = cp.Constant(1)
    risk = model._cvx_reported_risk(cp.Constant(0), distribution, w, factor)
    problem = cp.Problem(cp.Minimize(0), [w[0] == target_weight])
    with pytest.warns(UserWarning, match="Failed to compute reported 'risk'"):
        model._solve_problem(
            problem,
            w,
            factor,
            parameters_values=[(target_weight, [1.0, 0.2])],
            reporting_expressions={"risk": risk},
        )
    assert np.isnan(model.weights_[0]).all()
    assert model.problem_values_[0] is None
    assert model.problem_values_[1]["risk"] == pytest.approx(0.002)
    np.testing.assert_allclose(model.weights_[1], [0.2])


def test_reporting_expression_does_not_enter_problem(solve_kwargs):
    weights = solve_kwargs["w"]
    factor = cp.Constant(2)
    solve_kwargs["factor"] = factor
    solve_kwargs["reporting_expressions"] = {
        "reported": cp.norm1(weights - [0.2, 0.8]) / factor,
        "risk": cp.Constant(3),
        "factor": factor,
    }
    result, values = _solve(**solve_kwargs)
    np.testing.assert_allclose(result, [0.25, 0.25], atol=1e-8)
    np.testing.assert_allclose(values["reported"], 0.3, atol=1e-8)
    assert values["risk"] == 3
    assert values["factor"] == 2
    assert cp.norm1 not in solve_kwargs["problem"].atoms()


@pytest.fixture
def reporting_returns():
    returns = np.random.default_rng(7).normal(0, 0.01, (32, 4))
    return returns + np.linspace(0.001, 0.003, 4) - returns.mean(axis=0)


@pytest.mark.parametrize(
    "optimizer", [MeanRisk, RiskBudgeting, DistributionallyRobustCVaR]
)
@pytest.mark.parametrize("name", ["scale_objective", "scale_constraints"])
@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan])
def test_invalid_scale(reporting_returns, optimizer, name, value):
    model = optimizer(**{name: value})
    with pytest.raises(ValueError, match=name):
        model.fit(reporting_returns)


@pytest.mark.parametrize(
    "risk_measure, limits",
    [
        (RiskMeasure.VARIANCE, [0.03**2, 0.01**2]),
        (RiskMeasure.STANDARD_DEVIATION, [0.03, 0.01]),
    ],
)
def test_maximize_return_reports_covariance_risk(
    fixed_return_distribution_prior, risk_measure, limits
):
    covariance = np.diag([0.01, 0.02]) ** 2
    target = np.array([0.25, 0.75])
    # Only the second limit prevents investing the full budget in the first asset.
    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        risk_measure=risk_measure,
        prior_estimator=fixed_return_distribution_prior(
            mu=[0.002, 0.001], covariance=covariance
        ),
        target_weights=target,
        **{f"max_{risk_measure.value}": limits},
    ).fit(np.zeros((2, 2)))

    for weights, values in zip(model.weights_, model.problem_values_, strict=True):
        active = weights - target
        variance = active @ covariance @ active
        expected = (
            np.sqrt(variance)
            if risk_measure == RiskMeasure.STANDARD_DEVIATION
            else variance
        )
        assert values["risk"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("optimizer", [MeanRisk, RiskBudgeting])
@pytest.mark.parametrize(
    "risk_measure",
    [
        RiskMeasure.VARIANCE,
        RiskMeasure.SEMI_VARIANCE,
        RiskMeasure.STANDARD_DEVIATION,
        RiskMeasure.CVAR,
        RiskMeasure.GINI_MEAN_DIFFERENCE,
    ],
)
def test_reporting_uses_normalized_portfolio(
    reporting_returns, optimizer, risk_measure
):
    target = np.full(4, 0.05) if optimizer is MeanRisk else np.zeros(4)
    params = (
        dict(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            target_weights=target,
            l1_coef=0.0001,
            l2_coef=0.00005,
        )
        if optimizer is MeanRisk
        else {}
    )
    model = optimizer(
        risk_measure=risk_measure, scale_objective=3, save_problem=True, **params
    ).fit(reporting_returns)
    values = model.problem_values_
    assert all(isinstance(value, float) for value in values.values())
    portfolio = model.predict(reporting_returns)
    active_portfolio = Portfolio(X=reporting_returns, weights=model.weights_ - target)
    np.testing.assert_allclose(values["expected_return"], portfolio.mean, atol=1e-12)
    np.testing.assert_allclose(
        values["risk"],
        getattr(active_portfolio, risk_measure.value),
        rtol=1e-4,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        values["objective"], model.problem_.value / 3, atol=1e-12
    )
    if optimizer is MeanRisk:
        # Preserve the existing convention for the transformed L2 penalty.
        regularization = model.l1_coef * np.abs(model.weights_).sum()
        regularization += (
            model.l2_coef * values["factor"] * np.square(model.weights_).sum()
        )
        np.testing.assert_allclose(values["regularization"], regularization, atol=1e-12)


def test_objective_reported_without_additional_expressions(reporting_returns):
    model = DistributionallyRobustCVaR(scale_objective=3, save_problem=True).fit(
        reporting_returns
    )
    assert set(model.problem_values_) == {"objective"}
    np.testing.assert_allclose(
        model.problem_values_["objective"], model.problem_.value / 3, atol=1e-12
    )
