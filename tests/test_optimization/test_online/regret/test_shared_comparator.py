"""Regret uses the same comparator and solver options as direct benchmarking."""

import numpy as np
import pytest

from skfolio.optimization.convex import MeanRisk, ObjectiveFunction
from skfolio.optimization.online import ExponentiatedGradient, regret
from skfolio.optimization.online._regret import (
    _log_wealth_expr,
    _solve_best_constant_weights,
    _universal_dynamic_weights,
)


def test_regret_comparator_matches_direct_fit():
    returns = np.random.default_rng(421).normal(0.001, 0.02, (20, 3))
    parameters = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
    direct = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        overwrite_expected_return=_log_wealth_expr,
        solver_params=parameters,
    ).fit(returns)
    actual = _solve_best_constant_weights(1 + returns, solver_params=parameters)
    np.testing.assert_allclose(actual, direct.weights_, atol=1e-7)


@pytest.mark.parametrize(
    "relatives",
    [
        pytest.param([[1.01, 0.99], [0.99, 1.01]], id="varying-returns"),
        pytest.param([[1.0, 1.0], [1.0, 1.0]], id="all-zero-returns"),
        pytest.param([[1.1, 1.2]], id="single-observation"),
    ],
)
def test_zero_path_forwards_options_and_solver_errors(relatives):
    relatives = np.asarray(relatives)
    with pytest.raises(ValueError, match=r"solver|Solver"):
        _universal_dynamic_weights(relatives, path_length=0, solver="NOT_A_SOLVER")
    with pytest.raises(TypeError, match=r"invalid|unrecognized"):
        _universal_dynamic_weights(
            relatives, path_length=0, solver_params={"invalid_option": 1}
        )


def test_missing_comparator_weights_raise_clear_error(monkeypatch):
    from skfolio.exceptions import ConvexOptimizationError

    def fit_without_weights(self, X):
        self.weights_ = None
        return self

    monkeypatch.setattr(MeanRisk, "fit", fit_without_weights)
    with pytest.raises(ConvexOptimizationError, match="infeasible weights"):
        _solve_best_constant_weights(np.array([[1.01, 0.99], [0.99, 1.01]]))


def test_best_constant_matches_independent_log_wealth_program():
    import cvxpy as cp

    returns = np.array([[0.2, -0.1], [-0.1, 0.2], [0.03, 0.01]])
    weights = cp.Variable(2)
    problem = cp.Problem(
        cp.Maximize(cp.sum(cp.log(1 + returns @ weights))),
        [weights >= 0, weights <= 1, cp.sum(weights) == 1],
    )
    problem.solve(solver="CLARABEL")
    actual = _solve_best_constant_weights(1 + returns)
    np.testing.assert_allclose(actual, weights.value, atol=1e-4)
    np.testing.assert_allclose(
        np.log1p(returns @ actual).sum(), problem.value, atol=1e-8
    )


@pytest.mark.parametrize("relatives", [[[0.0, 1.0]], [[-0.1, 1.0]], [[np.inf, 1.0]]])
def test_best_constant_preserves_invalid_return_rejection(relatives):
    with pytest.raises(ValueError):
        _solve_best_constant_weights(np.array(relatives))


@pytest.fixture(
    params=[
        pytest.param({}, id="static"),
        pytest.param(
            {
                "regret_type": "dynamic_universal",
                "dynamic_config": {"path_length": 0},
            },
            id="zero-path-dynamic",
        ),
    ]
)
def comparator_options(request):
    return request.param


@pytest.mark.parametrize(
    "returns,optimal_returns",
    [
        pytest.param(
            [[0.10, 0.0], [0.20, 0.0], [0.05, 0.0]],
            [0.10, 0.20, 0.05],
            id="zero-return-cash-asset",
        ),
        pytest.param(
            [[0.01, 0.02], [-0.01, 0.02], [0.0, 0.02]],
            [0.02, 0.02, 0.02],
            id="constant-best-asset",
        ),
        pytest.param(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [0.0, 0.0, 0.0],
            id="all-zero-returns",
        ),
        pytest.param([[0.10, 0.20]], [0.20], id="single-observation"),
        pytest.param(
            [[0.10, -0.05], [0.20, -0.01], [0.05, 0.01]],
            [0.10, 0.20, 0.05],
            id="varying-dominant-asset-control",
        ),
    ],
)
def test_static_and_zero_path_regret_match_known_optimum(
    returns, optimal_returns, comparator_options
):
    returns = np.asarray(returns)
    # These optima are analytic: the dominant asset, or any allocation when all
    # returns are zero.
    # Both comparator modes must recover the same log-wealth trajectory.
    online_returns = ExponentiatedGradient().fit_predict(returns).returns
    expected = np.cumsum(np.log1p(optimal_returns) - np.log1p(online_returns))

    actual = regret(ExponentiatedGradient(), returns, **comparator_options)

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    assert actual[-1] == pytest.approx(expected[-1], abs=1e-8)


def test_symmetric_comparator_matches_optimal_total_log_wealth(comparator_options):
    returns = np.array([[0.20, -0.10], [-0.10, 0.20]])
    online_returns = ExponentiatedGradient().fit_predict(returns).returns
    actual = regret(ExponentiatedGradient(), returns, **comparator_options)

    # Equal weights give 5% each period. Near that optimum, the total log-wealth
    # error is quadratic in the weight error, but the first-period error is
    # linear. Objective convergence therefore does not imply matching prefixes.
    expected_final = 2 * np.log1p(0.05) - np.log1p(online_returns).sum()
    assert actual[-1] == pytest.approx(expected_final, abs=1e-8, rel=0)


@pytest.mark.xfail(
    strict=True, reason="static regret confuses frontier portfolios with dates"
)
def test_static_regret_requires_one_portfolio_even_when_frontier_has_t_rows():
    returns = np.array([[0.2, 0.0], [0.1, 0.1], [-0.05, 0.05]])
    frontier = MeanRisk(min_return=[0.0, 0.05, 0.08])
    assert frontier.fit(returns).weights_.shape == returns.shape
    with pytest.raises(ValueError, match="single"):
        regret(ExponentiatedGradient(), returns, comparator=frontier)


@pytest.mark.xfail(
    strict=True, reason="dynamic regret accepts invalid comparator paths"
)
@pytest.mark.parametrize(
    "weights",
    [
        pytest.param([[0.4, 0.5], [0.4, 0.5]], id="budget"),
        pytest.param([[-0.1, 1.1], [-0.1, 1.1]], id="short"),
        pytest.param([[0.4, 0.6], [0.6, 0.4]], id="path-length"),
        pytest.param([[0.5, 0.5], [np.nan, 0.5]], id="nonfinite"),
    ],
)
@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_dynamic_comparator_requires_feasible_path(monkeypatch, weights, norm):
    import cvxpy as cp

    def solve(problem, **kwargs):
        problem._status = cp.OPTIMAL_INACCURATE
        problem.variables()[0].save_value(np.array(weights))

    monkeypatch.setattr(cp.Problem, "solve", solve)
    with pytest.raises(RuntimeError, match="comparator"):
        _universal_dynamic_weights(np.ones((2, 2)), path_length=0.1, norm=norm)


@pytest.mark.xfail(strict=True, reason="Regret cannot forward a tracking benchmark")
def test_regret_tracks_a_benchmark_without_changing_the_comparator():
    from skfolio.optimization import EqualWeighted

    X = np.array([[0.1, 0.0], [0.1, 0.0], [0.0, 0.1]])
    y = X @ [0.8, 0.2]
    model = ExponentiatedGradient(max_tracking_error=0.001)
    actual = regret(model, X, y=y, comparator=EqualWeighted())
    assert not hasattr(model, "weights_")
    path = model.fit_predict(X, y)
    expected = np.cumsum(np.log1p(X.mean(axis=1)) - np.log1p(path.returns))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert actual[-1] > 0.02
