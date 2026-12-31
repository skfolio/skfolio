"""Projection failures must preserve solver choices and meaningful errors."""

import cvxpy as cp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from skfolio.optimization.online import ExponentiatedGradient
from skfolio.optimization.online._projection import project_convex


@pytest.mark.parametrize(
    "error",
    [
        cp.SolverError("backend failed"),
        TypeError("invalid option"),
        ValueError("invalid model"),
        cp.DCPError("not DCP"),
    ],
)
def test_solver_exception_never_retries(monkeypatch, error):
    calls = []

    def solve(problem, **kwargs):
        calls.append(kwargs)
        raise error

    monkeypatch.setattr(cp.Problem, "solve", solve)
    options = {"solver": "CLARABEL", "max_iter": 9}
    expected = RuntimeError if isinstance(error, cp.SolverError) else type(error)
    with pytest.raises(expected) as caught:
        project_convex(np.array([0.5, 0.5]), solver_params=options)
    assert calls == [{"solver": "CLARABEL", "verbose": False, "max_iter": 9}]
    assert options == {"solver": "CLARABEL", "max_iter": 9}
    if isinstance(error, cp.SolverError):
        assert caught.value.__cause__ is error
        assert "CLARABEL" in str(caught.value)
    else:
        assert caught.value is error


@pytest.mark.parametrize(
    "status", [cp.INFEASIBLE, cp.UNBOUNDED, cp.USER_LIMIT, cp.INFEASIBLE_INACCURATE]
)
def test_unsuccessful_status_rejects_available_weights(monkeypatch, status):
    def solve(problem, **kwargs):
        problem._status = status
        problem.variables()[0].save_value(np.array([0.5, 0.5]))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match=status):
        project_convex(np.array([0.5, 0.5]))


@pytest.mark.parametrize(
    "weights", [None, np.array([np.nan, 0.5]), np.array([np.inf, 0.5])]
)
def test_nonfinite_or_missing_solution_is_rejected(monkeypatch, weights):
    def solve(problem, **kwargs):
        problem._status = cp.OPTIMAL
        problem.variables()[0].save_value(weights)

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match="finite weights"):
        project_convex(np.array([0.5, 0.5]))


@pytest.mark.parametrize("status", [cp.OPTIMAL, cp.OPTIMAL_INACCURATE])
def test_usable_status_is_preserved(monkeypatch, status):
    def solve(problem, **kwargs):
        problem._status = status
        problem.variables()[0].save_value(np.array([0.4, 0.6]))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    assert_allclose(project_convex(np.array([0.5, 0.5])), [0.4, 0.6])


def test_unavailable_solver_is_not_replaced():
    with pytest.raises(RuntimeError, match="NOT_INSTALLED") as caught:
        project_convex(np.array([0.5, 0.5]), solver_params={"solver": "NOT_INSTALLED"})
    assert isinstance(caught.value.__cause__, cp.SolverError)


def test_bad_option_is_not_discarded():
    with pytest.raises(TypeError, match="unrecognized"):
        project_convex(
            np.array([0.5, 0.5]),
            solver_params={"solver": "CLARABEL", "not_a_solver_option": 1},
        )


def test_prior_failure_contract_applies_to_solver_failures():
    model = ExponentiatedGradient(add_constraints=lambda w: w[0] <= 0.6).fit([[0.1, 0]])
    model.set_params(solver="NOT_INSTALLED")
    with pytest.raises(RuntimeError, match="NOT_INSTALLED"):
        model.partial_fit([0.1, 0])
    with pytest.raises(RuntimeError, match="reset"):
        model.partial_fit([0.1, 0])
    model.set_params(solver="CLARABEL").fit([[0.1, 0]])
    assert model.weights_[0] <= 0.6 + 1e-6


@pytest.mark.xfail(
    strict=True, reason="solver status alone does not certify feasibility"
)
@pytest.mark.parametrize("status", [cp.OPTIMAL, cp.OPTIMAL_INACCURATE])
@pytest.mark.parametrize(
    "candidate",
    [
        pytest.param([0.3, 0.6], id="budget"),
        pytest.param([-0.1, 1.1], id="box"),
        pytest.param([0.4, 0.6], id="linear"),
    ],
)
def test_projection_checks_primal_constraints(monkeypatch, status, candidate):
    def solve(problem, **kwargs):
        problem._status = status
        problem.variables()[0].save_value(np.array(candidate))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match="violat"):
        project_convex([0.2, 0.8], left_inequality=[[1, 0]], right_inequality=[0.3])


@pytest.mark.xfail(
    strict=True, reason="missing or invalid auxiliary values are ignored"
)
@pytest.mark.parametrize("auxiliary", [None, np.nan, 0.9])
def test_projection_checks_custom_auxiliary_constraints(monkeypatch, auxiliary):
    slack = cp.Variable()

    def solve(problem, **kwargs):
        problem._status = cp.OPTIMAL
        problem.variables()[0].save_value(np.array([0.4, 0.6]))
        slack.save_value(auxiliary)

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match="constraint"):
        project_convex(
            [0.4, 0.6], add_constraints=lambda w: [w[0] <= slack, slack <= 0.5]
        )


@pytest.mark.xfail(
    strict=True, reason="returned anchor is not checked against custom limits"
)
def test_zero_turnover_checks_the_exact_returned_holdings(monkeypatch):
    def solve(problem, **kwargs):
        problem._status = cp.OPTIMAL_INACCURATE
        problem.variables()[0].save_value(np.array([0.4, 0.6]))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match="violat"):
        project_convex(
            [0.4, 0.6],
            max_turnover=0,
            previous_weights=[0.6, 0.4],
            add_constraints=lambda w: w[0] <= 0.5,
        )


@pytest.mark.xfail(strict=True, reason="turnover fallback drops solver and options")
def test_only_binding_turnover_uses_the_configured_solver(monkeypatch):
    from skfolio.optimization.online._projection import AutoProjector, ProjectionConfig

    calls = []

    def solve(problem, **kwargs):
        calls.append(kwargs)
        problem._status = cp.OPTIMAL
        problem.variables()[0].save_value(np.array([0.55, 0.45]))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    opts = {"solver": "SCS", "max_iters": 123}
    projector = AutoProjector(
        ProjectionConfig(
            previous_weights=[0.5, 0.5],
            max_turnover=0.1,
            solver_params=opts,
        )
    )
    assert_allclose(projector.project(np.array([0.51, 0.49])), [0.51, 0.49])
    assert not calls
    assert_allclose(projector.project(np.array([1.0, 0.0])), [0.55, 0.45])
    assert calls == [{"verbose": False, **opts}]


@pytest.mark.xfail(strict=True, reason="variance tolerance depends on covariance units")
def test_scaling_covariance_and_limit_preserves_feasible_set():
    from skfolio.optimization.online import AdaGrad

    covariance = np.diag([1e-15, 1e-12])
    limit = 1e-14
    weights = []
    for scale in [1.0, 1e6]:
        model = AdaGrad(covariance=scale * covariance, max_variance=scale * limit).fit(
            [[0.0, 0.01]]
        )
        w = model.weights_
        assert (w @ covariance @ w) / limit <= 1.001
        weights.append(w)
    assert_allclose(*weights, atol=1e-5, rtol=0)


@pytest.mark.xfail(strict=True, reason="Implicit auxiliary domains are unchecked")
def test_projection_checks_implicit_variable_domain(monkeypatch):
    slack = cp.Variable(nonneg=True)

    def solve(problem, **kwargs):
        problem._status = cp.OPTIMAL
        problem.variables()[0].save_value(np.array([0.4, 0.6]))
        slack.save_value(np.array(-0.2))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match="constraint"):
        project_convex([0.4, 0.6], add_constraints=lambda w: slack <= w[0])


@pytest.mark.xfail(strict=True, reason="Exponential-cone violations are unchecked")
@pytest.mark.parametrize("side", [0.0, 1.0])
def test_projection_checks_closed_exponential_cone_without_resolving(monkeypatch, side):
    calls = []

    def solve(problem, **kwargs):
        calls.append(problem)
        problem._status = cp.OPTIMAL
        problem.variables()[0].save_value(np.array([0.5, 0.5]))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    project_convex(
        [0.5, 0.5], add_constraints=lambda w: cp.ExpCone(w[0] - 0.5, side, side)
    )
    with pytest.raises(RuntimeError, match="violat"):
        project_convex(
            [0.5, 0.5], add_constraints=lambda w: cp.ExpCone(w[0] - 0.4, side, side)
        )
    assert len(calls) == 2


@pytest.mark.xfail(
    strict=True, reason="Discrete SCIP projection lacks MeanRisk precision"
)
def test_discrete_scip_precision_and_user_options(monkeypatch):
    import skfolio.optimization.online._discrete_constraints as discrete

    monkeypatch.setattr(discrete.cp, "installed_solvers", lambda: ["SCIP"])
    calls = []

    def solve(problem, **kwargs):
        calls.append(kwargs)
        problem._status = cp.OPTIMAL
        for variable in problem.variables():
            variable.save_value(np.array([1.0, 0.0]))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    for extra in [{}, {"numerics/feastol": 1e-9}]:
        params = {"solver": "SCIP", **extra}
        project_convex([0.9, 0.1], cardinality=1, solver_params=params)
        assert calls[-1]["numerics/feastol"] == extra.get("numerics/feastol", 1e-8)
        assert calls[-1]["limits/gap"] == 1e-8
        assert params == {"solver": "SCIP", **extra}
