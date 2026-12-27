"""Regression tests for mixed-integer ratio bounds and threshold constraints."""

import warnings
from contextlib import nullcontext
from fractions import Fraction
from itertools import product

import cvxpy as cp
import numpy as np
import pytest
from scipy.optimize import linprog

from skfolio import RiskMeasure
from skfolio.exceptions import ConvexOptimizationError
from skfolio.moments import EWCovariance, EWMu
from skfolio.optimization import MaximumDiversification, MeanRisk, ObjectiveFunction
from skfolio.optimization.convex._utils import (
    _excess_return_floor,
    _homogenization_factor_bound_from_volatility,
    _volatility_floor_from_exposures,
)
from skfolio.prior import CovarianceSqrt, EmpiricalPrior, ReturnDistribution
from skfolio.uncertainty_set import EmpiricalMuUncertaintySet


@pytest.fixture
def ratio_fit(fixed_return_distribution_prior, monkeypatch):
    bounds = []
    solve = cp.Problem.solve

    def record(problem, *args, **kwargs):
        bounds.append(float(problem.param_dict["factor_bound"].value))
        return solve(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", record)

    def fit(means, volatilities, *, scenarios=None, **params):
        prior = fixed_return_distribution_prior(means, np.diag(np.square(volatilities)))
        model = MeanRisk(
            prior_estimator=prior,
            solver=params.pop("solver", "SCIP"),
            save_problem=True,
            risk_measure=params.pop("risk_measure", RiskMeasure.STANDARD_DEVIATION),
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            **params,
        ).fit(np.eye(len(means)) if scenarios is None else scenarios)
        return model, bounds

    return fit


@pytest.mark.parametrize(
    "small_mean, volatility, factor", [(8e-7, 1e-5, 1250), (2e-7, 1e-6, 5000)]
)
def test_ratio_selects_best_asset_beyond_default_bound(
    ratio_fit, small_mean, volatility, factor
):
    model, bounds = ratio_fit(
        [small_mean, 5e-4, 4e-4], [volatility, 0.01, 0.01], cardinality=1
    )
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-7)
    assert model.problem_values_["factor"] == pytest.approx(factor)
    portfolio_volatility = np.linalg.norm(model.weights_ * [volatility, 0.01, 0.01])
    sharpe = model.problem_values_["expected_return"] / portfolio_volatility
    assert sharpe == pytest.approx(small_mean / volatility)
    assert len(bounds) == 1


@pytest.mark.parametrize("budget", [-0.5, 0.5])
def test_ratio_single_position_uses_full_budget(ratio_fit, budget):
    means = np.sign(budget) * np.array([0.003, 0.002, 0.001])
    model, _ = ratio_fit(
        means, [0.01] * 3, budget=budget, min_weights=-1, cardinality=1
    )
    np.testing.assert_allclose(model.weights_, [budget, 0, 0], atol=1e-7)


def test_ratio_accepts_numpy_scalar_parameters(ratio_fit):
    model, bounds = ratio_fit(
        [8e-7, 5e-4, -4e-4],
        [1e-5, 0.01, 0.01],
        cardinality=1,
        budget=np.float32(1),
        risk_free_rate=np.float32(0),
    )
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-7)
    assert len(bounds) == 1


def test_ratio_required_factor_2000(ratio_fit):
    model, bounds = ratio_fit(
        [0.001] * 3, [0.01, 0.02, 0.03], risk_free_rate=0.0009995, cardinality=2
    )
    np.testing.assert_allclose(model.weights_, [0.8, 0.2, 0], atol=1e-4)
    assert model.problem_values_["factor"] == pytest.approx(2000)
    assert len(bounds) == 1


@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.STANDARD_DEVIATION, RiskMeasure.VARIANCE]
)
@pytest.mark.parametrize("l2_coef", [0.0, 1e-6])
@pytest.mark.parametrize(
    "limits",
    [{}, {"max_standard_deviation": 0.02}, {"max_variance": 0.02**2}],
    ids=["no-risk-limit", "volatility-limit", "variance-limit"],
)
def test_near_risk_free_asset_preserves_cardinality(
    ratio_fit, risk_measure, l2_coef, limits
):
    model, bounds = ratio_fit(
        [0.002, 0.002, 0.002, 0.001 + 1e-12],
        [0.01, 0.01, 0.01, 0.02],
        risk_free_rate=0.001,
        cardinality=2,
        risk_measure=risk_measure,
        l2_coef=l2_coef,
        **limits,
    )
    # Any equally weighted pair of the first three assets maximizes the Sharpe ratio.
    np.testing.assert_allclose(np.sort(model.weights_[:3]), [0, 0.5, 0.5], atol=1e-5)
    assert abs(model.weights_[3]) < 1e-7
    assert len(bounds) == 1
    assert model.problem_values_["factor"] <= bounds[0] < 4
    if l2_coef:
        assert bounds[0] == pytest.approx(3.5)


@pytest.mark.parametrize(
    "risk_measure,budget,l1_coef,l2_coef",
    [
        (RiskMeasure.STANDARD_DEVIATION, 1, 0, 0),
        (RiskMeasure.VARIANCE, 0.5, 0.001, 1e-6),
    ],
)
def test_ratio_bound_with_capped_weights(
    ratio_fit, risk_measure, budget, l1_coef, l2_coef
):
    model, bounds = ratio_fit(
        [0.002, 0.002, 0.001 + 1e-12, 0.001 + 1e-12],
        [0.01, 0.01, 0.02, 0.02],
        risk_free_rate=0.001 * budget,
        risk_measure=risk_measure,
        budget=budget,
        max_weights=budget / 2,
        cardinality=2,
        l1_coef=l1_coef,
        l2_coef=l2_coef,
    )
    np.testing.assert_allclose(
        model.weights_, [budget / 2, budget / 2, 0, 0], atol=1e-7
    )
    assert len(bounds) == 1
    assert model.problem_values_["factor"] <= bounds[0] < 5


@pytest.mark.parametrize("constraints", [{"cardinality": 2}, {"threshold_long": 0.05}])
def test_ratio_rounding_does_not_open_a_third_position(ratio_fit, constraints):
    # After allocating 0.3 to the first asset, rounding the balance to 0.7
    # leaves a tiny remainder. A third position violates either constraint.
    model, bounds = ratio_fit(
        [0.002, 0.001, 0.0005],
        [0.01, 0.02, 0.03],
        risk_free_rate=0.0013 - 5e-7,
        max_weights=[0.3, 0.8, 0.8],
        **constraints,
    )
    np.testing.assert_allclose(model.weights_, [0.3, 0.7, 0], atol=1e-6)
    assert len(bounds) == 1 and bounds[0] > 1000


def test_ratio_comparison_portfolio_uses_minimum_weights_and_fees(ratio_fit):
    model, bounds = ratio_fit(
        [0.001 + 1e-12, 0.002, 0.003, 0.001 + 1e-12],
        [0.01, 0.01, 0.02, 0.02],
        risk_free_rate=0.001,
        management_fees=[0, 0, 0.002, 0],
        min_weights=[0.25, 0, 0, 0],
        max_weights=[0.75, 0.75, 0.125, 0.75],
        cardinality=2,
    )
    np.testing.assert_allclose(model.weights_, [0.25, 0.75, 0, 0], atol=1e-6)
    assert len(bounds) == 1
    assert model.problem_values_["factor"] <= bounds[0] < 5


def test_ratio_skips_comparison_portfolio_below_entry_threshold(ratio_fit):
    # The second weight misses the 50% threshold by just 0.05 bp. A portfolio
    # used to prove a bound must satisfy the threshold exactly.
    model, bounds = ratio_fit(
        [0.002, 0.0019, 0.0005],
        [0.01] * 3,
        risk_free_rate=0.001,
        max_weights=[0.500005, 0.6, 1],
        threshold_long=0.5,
        cardinality=2,
    )
    np.testing.assert_allclose(model.weights_, [0.5, 0.5, 0], atol=1e-7)
    assert bounds == [1000]


def test_other_risk_limit_excludes_volatility_comparison(ratio_fit):
    # The first asset has the highest expected return, but its scenario loss
    # rules it out even though it meets the volatility limit.
    model, bounds = ratio_fit(
        [0.002, 0.0010005, 0.0010005],
        [0.01] * 3,
        scenarios=np.tile([-0.01, 0, 0], (3, 1)),
        risk_free_rate=0.001,
        cardinality=2,
        max_standard_deviation=0.02,
        max_worst_realization=0,
    )
    (bound,) = bounds
    assert bound > 1000
    np.testing.assert_allclose(model.weights_, [0, 0.5, 0.5], atol=1e-4)


@pytest.mark.parametrize("asset, expect_warning", [(0, True), (3, False)])
def test_cvar_ratio_warns_when_factor_bound_is_loose(ratio_fit, asset, expect_warning):
    with warnings.catch_warnings(record=True) as caught:
        model, bounds = ratio_fit(
            [0.002, 0.002, 0.002, 0.001 + 1e-9],
            [0.01, 0.01, 0.01, 0.02],
            cardinality=2,
            risk_free_rate=0.001,
            risk_measure=RiskMeasure.CVAR,
            # The bound is the same for both assets. Only the first has a small factor.
            add_constraints=lambda w: [w[asset] == cp.sum(w)],
        )
    assert model.weights_[asset] == pytest.approx(1)
    assert (bounds[0] >= 100_000 * model.problem_values_["factor"]) == expect_warning
    warned = any("at least 100,000 times as large" in str(w.message) for w in caught)
    assert warned == expect_warning


def test_correlated_volatility_bound_preserves_diversifying_pair(
    fixed_return_distribution_prior,
):
    covariance = np.diag(np.square([0.01, 0.01, 0.01, 0.02]))
    covariance[0, 1] = covariance[1, 0] = -0.3 * 0.01**2
    model = MeanRisk(
        prior_estimator=fixed_return_distribution_prior(
            [0.002, 0.002, 0.002, 0.001 + 1e-12], covariance
        ),
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        risk_free_rate=0.001,
        cardinality=2,
        solver="SCIP",
        save_problem=True,
    ).fit(np.eye(4))
    np.testing.assert_allclose(model.weights_, [0.5, 0.5, 0, 0], atol=1e-5)
    assert model.problem_.param_dict["factor_bound"].value < 10


def test_decimal_entry_thresholds_allow_both_assets(fixed_return_distribution_prior):
    volatility = np.array([0.02, 0.009, 0.04])
    correlation = np.array([[1, -0.99, 0], [-0.99, 1, 0], [0, 0, 1]])
    covariance = correlation * np.outer(volatility, volatility)
    model = MeanRisk(
        prior_estimator=fixed_return_distribution_prior(
            [0.02, -0.005, -0.01], covariance
        ),
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        solver="SCIP",
        budget=0.3,
        threshold_long=[0.1, 0.2, 0.5],
        cardinality=2,
    ).fit(np.eye(3))
    np.testing.assert_allclose(model.weights_, [0.1, 0.2, 0], atol=1e-7)


def test_single_asset_excluded_by_custom_constraint_cannot_bound_factor(ratio_fit):
    model, bounds = ratio_fit(
        [0.002, 0.002, 0.0010005],
        [0.01] * 3,
        risk_free_rate=0.001,
        cardinality=2,
        add_constraints=lambda w: [w[:2] == 0],
    )
    np.testing.assert_allclose(model.weights_, [0, 0, 1], atol=1e-7)
    assert model.problem_values_["factor"] == pytest.approx(bounds[0])
    assert bounds[0] > 3000


@pytest.mark.parametrize("max_turnover", [None, 0.05])
@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.VARIANCE, RiskMeasure.STANDARD_DEVIATION]
)
def test_ratio_with_costs_can_keep_previous_weights(
    ratio_fit, max_turnover, risk_measure
):
    # Keeping the previous weights incurs no costs and requires a factor of 2,000.
    # Selling either position can push net return below the risk-free rate.
    model, bounds = ratio_fit(
        [0.001] * 3,
        [0.01, 0.02, 0.03],
        risk_free_rate=0.0009995,
        previous_weights=[0.8, 0.2, 0],
        transaction_costs=0.0001,
        cardinality=2,
        max_turnover=max_turnover,
        risk_measure=risk_measure,
    )
    np.testing.assert_allclose(model.weights_, [0.8, 0.2, 0], atol=1e-6)
    assert model.problem_values_["factor"] == pytest.approx(2000, rel=1e-5)
    assert len(bounds) == 1 and bounds[0] >= 2000


def test_ratio_with_costs_reduces_positions_to_meet_cardinality(ratio_fit):
    # Keeping all four positions maximizes return after costs, but only two
    # positions are allowed. Investing in the first two costs 1 bp in total.
    model, bounds = ratio_fit(
        [0.0012, 0.0012, 0.001100000001, 0.001100000001],
        [0.01, 0.01, 0.02, 0.02],
        previous_weights=[0.25] * 4,
        transaction_costs=0.0001,
        risk_free_rate=0.001,
        max_weights=0.5,
        cardinality=2,
    )
    np.testing.assert_allclose(model.weights_, [0.5, 0.5, 0, 0], atol=1e-6)
    assert model.problem_values_["expected_return"] == pytest.approx(0.0011)
    assert len(bounds) == 1
    assert model.problem_values_["factor"] <= bounds[0] < 1000


def test_ratio_comparison_includes_cost_of_selling_previous_asset(ratio_fit):
    # Moving from the third asset to the first two costs 1 bp on each side.
    # Ignoring the sale would put the required factor above the calculated bound.
    model, bounds = ratio_fit(
        [0.0012005, 0.0012005, 0],
        [0.01, 0.02, 0.03],
        risk_free_rate=0.001,
        previous_weights=[0, 0, 1],
        transaction_costs=0.0001,
        cardinality=2,
    )
    np.testing.assert_allclose(model.weights_, [0.8, 0.2, 0], atol=1e-5)
    assert model.problem_values_["factor"] == pytest.approx(2000, rel=1e-5)
    assert len(bounds) == 1 and bounds[0] >= 2000


def test_ratio_return_floor_includes_max_turnover(ratio_fit):
    # Turnover limits the first asset to between 40% and 60%. Its minimum
    # weight keeps the portfolio's excess return positive after costs.
    model, bounds = ratio_fit(
        [0.002, 0.0012005, 0.0012005],
        [0.01, 0.02, 0.03],
        risk_free_rate=0.001,
        previous_weights=[0.5, 0.5, 0],
        transaction_costs=0.0001,
        max_turnover=0.1,
        cardinality=2,
    )
    assert 0.4 - 1e-7 <= model.weights_[0] <= 0.6 + 1e-7
    assert model.problem_values_["factor"] <= bounds[0] < 4


@pytest.mark.parametrize(
    "previous_weights, max_turnover, expected_weights",
    [
        ([0.2, 0.3, 0.5], 0.1, [0.3, 0.3, 0.4]),
        ([0.2, 0.3, 0.5], 0.03, [0.23, 0.3, 0.47]),
        # The third asset is already invested and can absorb the rounding difference.
        ([0.24, 0.52, 0.24], 0.03, [0.27, 0.52, 0.21]),
        ([0.01, 0.49, 0.5], 0.5, [0.51, 0.49, 0]),
        ([0, 0, 1], 0.5, [0.5, 0, 0.5]),
        ([0.25, 0.25, 0.5], 0.0, [0.25, 0.25, 0.5]),
    ],
)
@pytest.mark.parametrize("transaction_costs", [0.0, 0.0001])
def test_ratio_turnover_at_the_limit(
    ratio_fit, previous_weights, max_turnover, expected_weights, transaction_costs
):
    # Even the highest return allowed by the turnover constraint requires a
    # factor above 1,000. Rounding a trade past the limit loses that portfolio.
    means = np.array([0.002, 0.001, 0.0005])
    turnover = np.abs(np.subtract(expected_weights, previous_weights)).sum()
    model, bounds = ratio_fit(
        means,
        [0.01, 0.02, 0.03],
        risk_free_rate=means @ expected_weights - transaction_costs * turnover - 5e-7,
        previous_weights=previous_weights,
        max_turnover=max_turnover,
        transaction_costs=transaction_costs,
        threshold_long=0.05,
    )
    np.testing.assert_allclose(model.weights_, expected_weights, atol=1e-6)
    assert len(bounds) == 1 and bounds[0] > 1000


@pytest.mark.parametrize("excess", [0.0, 1e-9])
@pytest.mark.filterwarnings("error:Solution may be suboptimal")
@pytest.mark.parametrize(
    "limits",
    [
        {"max_turnover": 0.5},
        {"max_standard_deviation": 0.009},
        {"max_variance": 0.009**2},
    ],
)
def test_ratio_near_break_even_after_transaction_costs(ratio_fit, limits, excess):
    # The fourth asset barely covers the risk-free rate and the cost of buying it.
    # The first two assets have the same return as the third but half its volatility.
    model, bounds = ratio_fit(
        [0.002, 0.002, 0.002, 0.0011 + excess],
        [0.01, 0.01, 0.02, 0.02],
        risk_free_rate=0.001,
        transaction_costs=0.0001,
        cardinality=2,
        **limits,
    )
    np.testing.assert_allclose(model.weights_, [0.5, 0.5, 0, 0], atol=1e-5)
    assert len(bounds) == 1
    assert model.problem_values_["factor"] <= bounds[0] < 4


def test_ratio_turnover_bounds_apply_to_mean_absolute_deviation(ratio_fit):
    # Starting from cash, max_turnover=0.5 implies a 50% upper bound per asset.
    model, bounds = ratio_fit(
        [0.002, 0.002, 0.002, 0.0011],
        [0.01, 0.01, 0.02, 0.02],
        risk_measure=RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        risk_free_rate=0.001,
        transaction_costs=0.0001,
        max_turnover=0.5,
        cardinality=2,
        solver="SCIPY",
    )
    assert np.max(model.weights_) <= 0.5 + 1e-7
    assert bounds == pytest.approx([0.001775 / 0.00045])


@pytest.mark.parametrize(
    "last_mean, risk_free_rate, transaction_costs, management_fees",
    [
        (0.0011, 0.001, 0.0001, 0.0),
        (0.0011, 0.001, 0.0, 0.0001),
        (0.0007, 0.0, 0.0001, 0.0006),
    ],
)
def test_ratio_break_even_after_costs_and_fees(
    ratio_fit, last_mean, risk_free_rate, transaction_costs, management_fees
):
    # Exact subtraction leaves a tiny positive excess return on the last asset.
    # The resulting bound exceeds 10**16 and fails in HiGHS. Only the second
    # return target rules out investing the entire budget in that asset.
    with pytest.warns(UserWarning, match="Solution may be suboptimal") as caught:
        model, bounds = ratio_fit(
            [0.002, 0.002, 0.002, last_mean],
            [0.01, 0.01, 0.02, 0.02],
            risk_measure=RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
            risk_free_rate=risk_free_rate,
            transaction_costs=transaction_costs,
            management_fees=management_fees,
            min_return=[risk_free_rate, risk_free_rate + 0.0005],
            cardinality=2,
            solver="SCIPY",
        )
    assert len(caught) == 1
    assert bounds[0] == 1000
    assert bounds[1] < 4
    for values in model.problem_values_:
        assert values["expected_return"] == pytest.approx(
            0.002 - transaction_costs - management_fees
        )


def test_ratio_reduced_bound_can_exclude_the_only_feasible_portfolio(ratio_fit):
    # Investing only in the last asset requires a factor above one billion.
    with (
        pytest.warns(UserWarning, match="Solution may be suboptimal"),
        pytest.raises(ConvexOptimizationError, match="default upper bound of 1,000"),
    ):
        ratio_fit(
            [0.002, 0.002, 0.001 + 1e-12],
            [0.01] * 3,
            risk_free_rate=0.001,
            cardinality=2,
            add_constraints=lambda w: w[:2] == 0,
            risk_measure=RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
            solver="SCIPY",
        )


def test_ratio_small_excess_return_can_require_a_large_bound(ratio_fit):
    # The third asset makes the bound loose, but reverting to 1,000 would
    # exclude the first asset, which has the best ratio.
    model, bounds = ratio_fit(
        [0.0001008, 0.0006, 0.000100001],
        [0.00001, 0.01, 0.01],
        scenarios=np.outer([1, -1], [0.00001, 0.01, 0.01]),
        risk_measure=RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        min_acceptable_return=0,
        transaction_costs=0.0001,
        cardinality=1,
        solver="SCIPY",
    )
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-6)
    assert model.problem_values_["factor"] == pytest.approx(1250)
    assert len(bounds) == 1


def test_ratio_with_costs_selects_best_asset_beyond_default_bound(ratio_fit):
    model, bounds = ratio_fit(
        [0.0001008, 0.0006, -0.0004],
        [0.00001, 0.01, 0.01],
        cardinality=1,
        transaction_costs=0.0001,
    )
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-6)
    assert bounds == pytest.approx([1250])


def test_trading_costs_respect_custom_constraints_on_asset_weights(ratio_fit):
    model, bounds = ratio_fit(
        [0.002, 0.001, 0.003],
        [0.01, 0.02, 0.03],
        cardinality=2,
        transaction_costs=0.0001,
        add_constraints=lambda w: w[1] >= 0.6,
    )
    assert bounds == pytest.approx([0.002 / 0.0009])
    assert model.weights_[1] == pytest.approx(0.6, abs=1e-5)


@pytest.mark.parametrize("objective", list(ObjectiveFunction))
def test_issuer_concentration_limits(fixed_return_distribution_prior, objective):
    # The first issuer has two securities. Expected returns decrease and risk
    # increases with the issuer index, so the same limits bind for all objectives.
    issuers = np.r_[0, np.arange(17)]
    issuer_matrix = np.eye(17)[:, issuers]
    means = np.linspace(0.002, 0.001, 17)[issuers]
    losses = np.linspace(0.001, 0.02, 17)[issuers]

    def constraints(w):
        exposures = issuer_matrix @ w
        large = cp.Variable(17, boolean=True)
        return [
            exposures <= 0.05 * (1 + large),
            cp.sum(cp.pos(exposures - 0.05 * (1 - large))) <= 0.40,
        ]

    model = MeanRisk(
        objective_function=objective,
        risk_measure=RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        prior_estimator=fixed_return_distribution_prior(means, np.eye(len(means))),
        transaction_costs=0.0001,
        max_weights=np.r_[0.06, 0.06, np.ones(16)],
        add_constraints=constraints,
        solver="SCIPY",
    ).fit(np.stack([-losses, 2 * means + losses]))

    # The four largest issuers account for 40%. Issuers at exactly 5% are exempt.
    expected = np.r_[np.full(4, 0.10), np.full(12, 0.05), 0.0]
    np.testing.assert_allclose(issuer_matrix @ model.weights_, expected, atol=1e-7)


@pytest.mark.parametrize("cardinality", [None, 2])
def test_custom_boolean_with_large_factor(ratio_fit, cardinality):
    def constraints(w):
        selected = cp.Variable(3, boolean=True)
        return [w <= selected, cp.sum(selected) <= 1]

    model, bounds = ratio_fit(
        [0.001] * 3,
        [0.01, 0.02, 0.03],
        risk_free_rate=0.0008995,
        transaction_costs=0.0001,
        cardinality=cardinality,
        add_constraints=constraints,
    )
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-6)
    assert bounds == pytest.approx([2000])
    assert len(model.problem_.parameters()) == 1


@pytest.mark.parametrize(
    "means, params",
    [
        ([0.002, 0.001], {}),
        ([0.002, 0.001], dict(budget=None, min_budget=0.8, max_budget=1.0)),
        (
            [0.002, -0.01],
            dict(
                min_weights=None,
                previous_weights=[1, 0],
                max_turnover=0.01,
                transaction_costs=0.0001,
            ),
        ),
    ],
    ids=["budget", "budget-interval", "turnover"],
)
def test_custom_boolean_with_implied_weight_bounds(ratio_fit, means, params):
    def constraints(w):
        selected = cp.Variable(2, boolean=True)
        return [w <= selected, cp.sum(selected) <= 1]

    model, bounds = ratio_fit(
        means, [0.01, 0.02], max_weights=None, add_constraints=constraints, **params
    )
    assert len(bounds) == 1
    assert model.weights_[0] >= 0.8 - 1e-6
    assert model.weights_[1] == pytest.approx(0, abs=1e-6)


@pytest.mark.filterwarnings("error:Solution may be suboptimal")
def test_custom_boolean_sweep(ratio_fit):
    calls = []

    def constraints(w):
        calls.append(w)
        selected = cp.Variable(boolean=True)
        return [w[0] <= selected, w[1] <= 1 - selected]

    model, bounds = ratio_fit(
        [0.002, 0.001, -0.001],
        [0.01, 0.02, 0.03],
        min_return=[0.0005, 0, 0.001],
        max_weights=None,
        add_constraints=constraints,
    )
    assert len(calls) == 1
    assert bounds == pytest.approx([8 / 3, 1000, 4 / 3])
    np.testing.assert_allclose(model.weights_, [[1, 0, 0]] * 3, atol=1e-5)


@pytest.mark.filterwarnings("error:Solution may be suboptimal")
@pytest.mark.parametrize("last_return", [-0.001, 0.001 + 1e-12])
def test_custom_boolean_verifies_default_bound(ratio_fit, last_return):
    model, bounds = ratio_fit(
        [0.002, 0.002, last_return],
        [0.01] * 3,
        risk_free_rate=0.001,
        add_constraints=lambda w: w <= cp.Variable(3, boolean=True),
    )
    assert bounds == [1000]
    np.testing.assert_allclose(model.weights_, [0.5, 0.5, 0], atol=1e-4)


@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.STANDARD_DEVIATION, RiskMeasure.VARIANCE]
)
def test_custom_boolean_warns_when_default_bound_excludes_best_asset(
    ratio_fit, risk_measure
):
    def constraints(w):
        selected = cp.Variable(3, boolean=True)
        return [w <= selected, cp.sum(selected) == 1]

    # The first asset has the highest Sharpe ratio but requires a factor above
    # 1,000. At this scale SCIP can underestimate the second asset's volatility.
    with pytest.warns(UserWarning, match="Solution may be suboptimal"):
        model, bounds = ratio_fit(
            [9.9e-7, 5e-4, -4e-4],
            [1.9e-7, 1e-4, 1e-4],
            risk_measure=risk_measure,
            add_constraints=constraints,
        )
    assert bounds == [1000]
    np.testing.assert_allclose(model.weights_, [0, 1, 0], atol=1e-6)


@pytest.mark.filterwarnings("error:Solution may be suboptimal")
@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.STANDARD_DEVIATION, RiskMeasure.VARIANCE]
)
@pytest.mark.parametrize(
    "params",
    [
        dict(budget=1, max_short=0.3),
        dict(budget=-0.5),
        dict(budget=None, min_budget=0.5, max_budget=1),
        dict(budget=0, risk_free_rate=0.0001),
        dict(budget=0, previous_weights=[0.5, -0.5, 0, 0]),
        dict(budget=0, min_weights=[0.2, -1, -1, -1]),
        dict(budget=0, max_weights=[1, -0.2, 1, 1]),
        dict(
            budget=0,
            previous_weights=[0.31, -0.31, 0, 0],
            max_turnover=0.25,
            transaction_costs=0,
        ),
        dict(budget=0, threshold_long=0.05, threshold_short=-0.05),
        dict(budget=0, groups=[["A", "B", "C", "D"]], linear_constraints=["B == -0.2"]),
        dict(budget=0, groups=[["A", "B", "C", "D"]], linear_constraints=["A >= 0.2"]),
        dict(budget=0, left_inequality=[[-1, 0, 0, 0]], right_inequality=[-0.2]),
    ],
)
def test_custom_boolean_with_short_sales(ratio_fit, risk_measure, params):
    def constraints(w):
        selected = cp.Variable(boolean=True)
        return [cp.abs(w[2]) <= selected, cp.abs(w[3]) <= 1 - selected]

    params = {"min_weights": -1, "transaction_costs": 0.0001, **params}
    model, bounds = ratio_fit(
        [0.002, -0.002, 0.001, -0.001],
        [0.01] * 4,
        risk_measure=risk_measure,
        add_constraints=constraints,
        **params,
    )
    assert bounds == [1000]
    assert model.weights_[1] < 0
    assert min(abs(model.weights_[2:])) < 1e-5


def test_custom_boolean_warns_without_required_exposure(ratio_fit):
    with pytest.warns(UserWarning, match="default upper bound of 1,000"):
        model, bounds = ratio_fit(
            [0.002, -0.002, 0.001],
            [0.01] * 3,
            budget=0,
            min_weights=-1,
            max_long=0.5,
            transaction_costs=0.0001,
            left_inequality=[[1, 0, 0]],
            right_inequality=[0.4],
            add_constraints=lambda w: w <= cp.Variable(3, boolean=True),
        )
    assert bounds == [1000]
    assert model.weights_.sum() == pytest.approx(0, abs=1e-7)


def test_custom_boolean_warns_only_for_unverified_targets(ratio_fit):
    with pytest.warns(UserWarning, match="Solution may be suboptimal") as caught:
        model, bounds = ratio_fit(
            [0.002, 0.001, -0.001],
            [0.01] * 3,
            scenarios=np.full((10, 3), -0.01),
            min_return=[0, 0.0005],
            risk_measure=RiskMeasure.CVAR,
            solver="SCIPY",
            add_constraints=lambda w: w <= cp.Variable(3, boolean=True),
        )
    assert len(caught) == 1
    assert bounds == pytest.approx([1000, 8 / 3])
    np.testing.assert_allclose(model.weights_, [[1, 0, 0]] * 2, atol=1e-7)


def test_custom_boolean_infeasible_under_default_bound(ratio_fit):
    with pytest.raises(ConvexOptimizationError, match="default upper bound of 1,000"):
        ratio_fit(
            [5e-7, -0.001],
            [0.01, 0.02],
            add_constraints=lambda w: w <= cp.Variable(2, boolean=True),
        )


def test_volatility_floor_allows_offsetting_factor_exposures():
    # The long and short positions cancel the entire common factor exposure.
    root = CovarianceSqrt(
        components=(np.array([[0.003], [0.013]]),), diagonal=np.full(2, 0.0001)
    )
    floor = _volatility_floor_from_exposures(root, [(np.ones(2), 1.0)], 1.6)
    assert floor == pytest.approx(0.0001 / np.sqrt(2))
    assert floor <= np.linalg.norm(root.diagonal * [1.3, -0.3])


@pytest.mark.skipif(
    np.lib.NumpyVersion(cp.__version__) < "1.7.0",
    reason="Combining variable attributes requires CVXPY 1.7 or later",
)
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "attributes",
    [{"diag": True}, {"sparsity": np.diag_indices(3)}],
    ids=["diagonal", "sparse"],
)
def test_custom_sparse_boolean(ratio_fit, attributes):
    def constraints(w):
        selected = cp.Variable((3, 3), boolean=True, **attributes)
        return [w <= cp.diag(selected), cp.sum(selected) <= 1]

    model, _ = ratio_fit([0.001] * 3, [0.01, 0.02, 0.03], add_constraints=constraints)
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-6)


def test_inconsistent_custom_boolean_is_rejected(monkeypatch, ratio_fit):
    selected = cp.Variable(3, boolean=True)
    solve = cp.Problem.solve

    def inconsistent_solution(problem, *args, **kwargs):
        result = solve(problem, *args, **kwargs)
        # The products still correspond to the solver's original selection.
        selected.value = np.zeros(3)
        return result

    monkeypatch.setattr(cp.Problem, "solve", inconsistent_solution)
    with pytest.raises(ConvexOptimizationError, match="inconsistent Boolean"):
        ratio_fit([0.001] * 3, [0.01] * 3, add_constraints=lambda w: w <= selected)


@pytest.mark.filterwarnings("error:Solution may be suboptimal")
@pytest.mark.parametrize("loss", [0.01, -0.0005])
def test_custom_boolean_with_costs_and_cvar(ratio_fit, loss):
    expectation = (
        nullcontext()
        if loss > 0
        else pytest.warns(UserWarning, match="negative objective")
    )
    with expectation:
        model, _ = ratio_fit(
            [0.002, 0.001, 0.003],
            [0.01] * 3,
            scenarios=np.tile([-0.01, -0.01, -loss], (10, 1)),
            risk_measure=RiskMeasure.CVAR,
            transaction_costs=0.0001,
            add_constraints=lambda w: w <= cp.Variable(3, boolean=True),
            solver="SCIPY",
        )
    np.testing.assert_allclose(model.weights_, [0, 0, 1], atol=1e-7)


@pytest.mark.parametrize("measure", [RiskMeasure.CVAR, RiskMeasure.WORST_REALIZATION])
def test_negative_risk_with_costs_can_favor_a_larger_factor(ratio_fit, measure):
    returns = [0.002, 0.001, 0.003]
    model, bounds = ratio_fit(
        returns,
        np.ones(3),
        scenarios=np.tile(returns, (16, 1)),
        risk_measure=measure,
        cardinality=2,
        transaction_costs=0.0001,
        l2_coef=0.0001,
    )
    # The two largest net returns give scaled weights 9.5 and 14.5.
    assert bounds == [1000]
    assert model.problem_values_["factor"] == pytest.approx(24, rel=1e-4)


def test_volatility_bound_recovers_factor_2000_with_a_low_return_asset(ratio_fit):
    model, bounds = ratio_fit(
        [0.001, 0.001, 0.001, 0.0005],
        [0.01, 0.02, 0.03, 0.04],
        risk_free_rate=0.0009995,
        cardinality=2,
    )
    np.testing.assert_allclose(model.weights_, [0.8, 0.2, 0, 0], atol=1e-4)
    # The solver applies its feasibility tolerance to the normalization row.
    excess = model.problem_values_["expected_return"] - model.risk_free_rate
    assert model.problem_values_["factor"] * excess == pytest.approx(0.001, abs=1e-8)
    assert model.problem_values_["factor"] == pytest.approx(2000, rel=1e-5)
    assert len(bounds) == 1


def test_negative_long_only_budget_reports_infeasibility(ratio_fit):
    with pytest.raises(ConvexOptimizationError, match="infeasible"):
        ratio_fit([0.001] * 3, [0.01] * 3, budget=-1, cardinality=2)


def test_nonfinite_min_return_reaches_parameter_validation(ratio_fit):
    with pytest.raises(ValueError, match="Parameter value must be real"):
        ratio_fit([0.001] * 3, [0.01] * 3, cardinality=2, min_return=np.nan)


@pytest.mark.parametrize(
    "means,max_weight,min_return",
    [
        pytest.param([0.002, 0, 0], 0.5, None, id="break-even-after-weight-limit"),
        pytest.param([0.0010005, 0.001, 0.0005], 1, 0.0010006, id="unreachable-target"),
    ],
)
def test_ratio_skips_volatility_comparison_for_unreachable_return(
    ratio_fit, monkeypatch, means, max_weight, min_return
):
    def unexpected_comparison(**kwargs):
        pytest.fail("No portfolio can meet the return requirement")

    monkeypatch.setattr(
        "skfolio.optimization.convex._mean_risk."
        "_homogenization_factor_bound_from_volatility",
        unexpected_comparison,
    )
    with pytest.raises(ConvexOptimizationError, match="infeasible"):
        ratio_fit(
            means,
            [0.01] * 3,
            risk_free_rate=0.001,
            cardinality=2,
            max_weights=max_weight,
            min_return=min_return,
        )


def test_ratio_with_offsetting_exposures_keeps_return_bound(
    fixed_return_distribution_prior, monkeypatch
):
    # Equal weights have zero volatility, so volatility gives no positive floor.
    exposures = np.array([[0.01], [-0.01]])
    monkeypatch.setattr(
        ReturnDistribution, "covariance_sqrt", CovarianceSqrt(components=(exposures,))
    )
    model = MeanRisk(
        prior_estimator=fixed_return_distribution_prior(
            [0.001, 0.001], exposures @ exposures.T
        ),
        solver="SCIP",
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        risk_free_rate=0.0009995,
        threshold_long=0.1,
        save_problem=True,
    ).fit(np.eye(2))
    assert model.problem_.param_dict["factor_bound"].value == pytest.approx(2000)
    np.testing.assert_allclose(model.weights_, [0.5, 0.5], atol=1e-5)


@pytest.mark.parametrize(
    "component,factor",
    [
        pytest.param([[1e-150, 0], [-1e20, 1e-150]], 1, id="nonfinite-direction"),
        pytest.param([[1, -1], [-1, 1]], 1, id="zero-volatility-portfolio"),
        pytest.param([[2, 0], [0, 1]], 2**1023, id="factor-bound-overflow"),
    ],
)
def test_volatility_bound_requires_a_finite_upper_bound(component, factor, monkeypatch):
    component = np.asarray(component, dtype=float)
    return_distribution = ReturnDistribution(
        mu=np.zeros(2), covariance=component @ component.T, returns=np.eye(2)
    )
    monkeypatch.setattr(
        ReturnDistribution, "covariance_sqrt", CovarianceSqrt(components=(component,))
    )
    result = _homogenization_factor_bound_from_volatility(
        return_distribution=return_distribution,
        weights=np.array([1.0, 0.0]),
        homogenization_factor=Fraction(factor),
        budget=Fraction(1),
        l2_coef=0,
    )
    assert result is None


@pytest.mark.parametrize(
    "selection, returned_weights, valid",
    [
        ({"cardinality": 2}, [0.5, 0.499995, 0.000005], True),
        ({"cardinality": 2}, [0.5, 0.49997, 0.00003], False),
        ({"cardinality": 2, "max_weights": 0.6}, [0.7, 0.3, 0], False),
        ({"cardinality": 2, "max_weights": 2}, [1.01, -0.01, 0], False),
        (
            {"groups": [["A", "A", "B"]], "group_cardinalities": {"A": 1}},
            [0.5, 0.5, 0],
            False,
        ),
        ({"threshold_long": 0.2}, [0.199995, 0.800005, 0], True),
        ({"threshold_long": 0.2}, [0.1, 0.9, 0], False),
        (
            {"min_weights": -1, "threshold_long": 0.2, "threshold_short": -0.2},
            [-0.1, 0.6, 0.5],
            False,
        ),
    ],
)
def test_ratio_checks_final_positions(
    ratio_fit, monkeypatch, selection, returned_weights, valid
):
    weight_variables = []

    def capture_weights(w):
        weight_variables.append(w)
        return []

    solve = cp.Problem.solve

    def set_solver_weights(problem, *args, **kwargs):
        result = solve(problem, *args, **kwargs)
        (w,) = weight_variables
        factor = w.value.sum()  # The portfolio has a unit budget.
        w.value = factor * np.asarray(returned_weights)
        return result

    monkeypatch.setattr(cp.Problem, "solve", set_solver_weights)
    expectation = (
        nullcontext()
        if valid
        else pytest.raises(
            ConvexOptimizationError,
            match=r"position constraints \(homogenization factor 1, upper bound 1\)",
        )
    )
    with expectation:
        model, _ = ratio_fit(
            [0.001] * 3, [0.01] * 3, add_constraints=capture_weights, **selection
        )
        np.testing.assert_allclose(model.weights_, returned_weights, atol=1e-12)


@pytest.mark.parametrize("threshold", [0.6, 0.500001, [0.4, 0.7, 0.7]])
def test_entry_threshold_allows_only_one_position(ratio_fit, threshold):
    model, bounds = ratio_fit(
        [8e-7, 5e-4, -4e-4], [1e-5, 0.01, 0.01], threshold_long=threshold, cardinality=2
    )
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-6)
    assert model.problem_values_["factor"] == pytest.approx(1250)
    assert bounds == pytest.approx([1250])


@pytest.mark.parametrize("solver", ["SCIP", "SCIPY"])
@pytest.mark.parametrize("threshold", [0.5, [0.0, 0.4, 0.7]])
def test_ratio_keeps_default_bound_when_two_positions_fit(ratio_fit, solver, threshold):
    model, bounds = ratio_fit(
        [0.002, 0.001, -0.001],
        np.ones(3),
        scenarios=np.full((4, 3), -0.01),
        risk_measure=RiskMeasure.WORST_REALIZATION,
        threshold_long=threshold,
        add_objective=lambda w: 0.01 * cp.sum(w),
        solver=solver,
    )
    assert bounds == [1000]
    np.testing.assert_allclose(model.weights_, [1, 0, 0], atol=1e-6)


@pytest.mark.filterwarnings("error::UserWarning")
def test_ratio_accounts_for_trading_costs_in_return_floor(ratio_fit):
    _, bounds = ratio_fit(
        [0.002, 0.001, 0.003],
        np.ones(3),
        cardinality=2,
        transaction_costs=0.0001,
        min_return=0.0005,
    )
    # Without previous positions each portfolio pays 1 bp to invest its budget.
    assert bounds == pytest.approx([0.002 / 0.0009])


@pytest.mark.parametrize("transaction_costs", [0.0, 0.0001])
def test_ratio_with_mean_uncertainty_uses_return_targets(ratio_fit, transaction_costs):
    _, bounds = ratio_fit(
        [0.002] * 3,
        [0.01] * 3,
        scenarios=np.vstack((np.eye(3), -np.eye(3))) * 0.0001,
        mu_uncertainty_set_estimator=EmpiricalMuUncertaintySet(),
        transaction_costs=transaction_costs,
        min_return=[0, 0.001],
        cardinality=2,
    )
    assert bounds == pytest.approx([1000, 2])


def test_inactive_threshold_allows_large_short_position(
    fixed_return_distribution_prior,
):
    prior = fixed_return_distribution_prior([1.0, 0.0], np.eye(2))
    model = MeanRisk(
        prior_estimator=prior,
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        min_weights=-2000,
        max_weights=2000,
        max_short=1500,
        threshold_long=0.1,
        threshold_short=-0.1,
        solver="SCIP",
    ).fit(np.eye(2))
    np.testing.assert_allclose(model.weights_, [1501, -1500], atol=1e-6)


def test_ratio_sweep_uses_current_target_with_custom_intercept(ratio_fit):
    calls = []

    def numerator(w):
        calls.append(w)
        return 0.0005 + 2.5e-7 * cp.sum(w)

    model, bounds = ratio_fit(
        [0.001] * 3,
        [0.01, 0.02, 0.03],
        cardinality=2,
        overwrite_expected_return=numerator,
        min_return=[4e-7, 5e-7],
    )
    np.testing.assert_allclose(bounds, [2500, 2000])
    np.testing.assert_allclose(model.weights_, [[0.8, 0.2, 0]] * 2, atol=1e-4)
    assert len(calls) == 1


@pytest.mark.filterwarnings("error:Solution may be suboptimal")
def test_ratio_sweep_can_use_both_default_and_analytical_bounds(ratio_fit):
    model, bounds = ratio_fit(
        [0.002, 0.001, -0.001],
        np.ones(3),
        cardinality=2,
        add_objective=lambda w: 0.01 * cp.norm1(w),
        min_return=[0.0, 0.001],
    )
    assert bounds == pytest.approx([1000, (0.004 / 3) / 0.001])
    assert model.problem_.param_dict["factor_bound"].value == bounds[-1]


@pytest.mark.parametrize("third_volatility", [0.008, 0.02])
def test_ratio_sweep_checks_both_risk_limits_on_comparison_portfolio(
    ratio_fit, third_volatility
):
    # The 0.8% limit excludes the first asset on its own. Whether the third
    # asset can take the full budget determines the minimum excess return.
    model, bounds = ratio_fit(
        [0.002, 0.002, 0.0010005],
        [0.01, 0.01, third_volatility],
        risk_free_rate=0.001,
        cardinality=2,
        max_standard_deviation=[0.02, 0.02, 0.008],
        max_variance=[0.02**2, 0.008**2, 0.02**2],
    )
    tight, variance_limited, volatility_limited = bounds
    assert tight < 4
    assert variance_limited == volatility_limited
    if third_volatility == 0.008:
        assert variance_limited > 1000
    else:
        # At most 40% can be allocated to the third asset.
        assert variance_limited < 3
    np.testing.assert_allclose(model.weights_, [[0.5, 0.5, 0]] * 3, atol=1e-3)


def test_default_bound_failure_preserves_next_sweep_result(ratio_fit):
    with pytest.warns(UserWarning, match="default upper bound of 1,000"):
        model, bounds = ratio_fit(
            [0.001] * 3,
            [0.01, 0.02, 0.03],
            cardinality=2,
            overwrite_expected_return=lambda w: 5e-7 * cp.sum(w),
            min_return=[0, 5e-7],
            raise_on_failure=False,
        )
    assert bounds == pytest.approx([1000, 2000])
    assert np.isnan(model.weights_[0]).all()
    assert "A feasible portfolio may require a larger value" in model.error_[0]
    np.testing.assert_allclose(model.weights_[1], [0.8, 0.2, 0], atol=1e-4)
    assert model.error_[1] is None


@pytest.mark.parametrize(
    "objective", [ObjectiveFunction.MAXIMIZE_RETURN, ObjectiveFunction.MAXIMIZE_RATIO]
)
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(
    "thresholds, cardinality", [(False, None), (True, None), (True, 2)]
)
def test_forced_position_counts_in_group(
    fixed_return_distribution_prior, objective, side, thresholds, cardinality
):
    lower, upper = [0, 0.2, 0], [1, 1, 1]
    if side < 0:
        lower, upper = [0, -0.8, 0], [2, -0.2, 2]
    opts = (
        dict(threshold_long=[0.1, 0.1, 0.1], threshold_short=[-0.1, -0.1, -0.1])
        if thresholds
        else {}
    )
    means = np.array([0.003, 0.002, 0.001])
    model = MeanRisk(
        prior_estimator=fixed_return_distribution_prior(means, np.eye(3)),
        solver="SCIP",
        objective_function=objective,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        groups=[["pair", "pair", "last"]],
        group_cardinalities={"pair": 1},
        cardinality=cardinality,
        min_weights=lower,
        max_weights=upper,
        **opts,
    ).fit(np.eye(3))
    assert abs(model.weights_[0]) < 1e-7
    assert side * model.weights_[1] >= 0.2 - 1e-7


@pytest.mark.parametrize(
    "budget,min_budget,max_budget",
    [
        (None, None, None),
        (None, -0.5, 0.75),
        (None, None, -0.5),
        (None, 0.6, None),
        (-0.25, None, None),
    ],
)
def test_box_budget_floor_matches_linear_program(budget, min_budget, max_budget):
    min_weights = np.array([-1.0, -0.5, -0.25])
    max_weights = np.array([0.75, 1.0, 1.5])
    mu = np.array([0.125, -0.25, 0.25])
    management_fees = np.array([0.0, -0.125, 0.03125])
    floor = _excess_return_floor(
        return_coefficients=mu,
        management_fees=management_fees,
        risk_free_rate=Fraction(0.125),
        liquidation_cost=Fraction(),
        min_weights=min_weights,
        max_weights=max_weights,
        budget=budget,
        min_budget=min_budget,
        max_budget=max_budget,
    )
    inequalities, limits = [], []
    if min_budget is not None:
        inequalities.append(-np.ones(3))
        limits.append(-min_budget)
    if max_budget is not None:
        inequalities.append(np.ones(3))
        limits.append(max_budget)
    reference = linprog(
        mu - management_fees,
        A_ub=inequalities or None,
        b_ub=limits or None,
        A_eq=[np.ones(3)] if budget is not None else None,
        b_eq=[budget] if budget is not None else None,
        bounds=list(zip(min_weights, max_weights, strict=True)),
    )
    assert reference.success
    assert float(floor) == pytest.approx(reference.fun - 0.125)


def test_return_floor_skips_conflicting_weight_bounds():
    floor = _excess_return_floor(
        return_coefficients=np.array([0.01, 0.02, 0.03]),
        management_fees=0.0,
        risk_free_rate=Fraction(),
        liquidation_cost=Fraction(),
        min_weights=np.array([0.3, 0.0, 0.0]),
        max_weights=np.array([0.2, 0.5, 0.5]),
        budget=1.0,
        min_budget=None,
        max_budget=None,
    )
    assert floor == 0


def test_return_floor_with_short_sales_and_a_fixed_weight():
    # With a budget of 0.5 the lowest net return occurs at [0.25, 0, 0.25].
    floor = _excess_return_floor(
        return_coefficients=np.array([0.02, 0.03, 0.04]),
        management_fees=0.0,
        risk_free_rate=Fraction(),
        liquidation_cost=Fraction(),
        min_weights=np.array([-0.25, 0, 0.25]),
        max_weights=np.array([0.25, 0.5, 0.25]),
        budget=0.5,
        min_budget=None,
        max_budget=None,
        transaction_costs=np.array([0.004, 0.002, 0.001]),
        previous_weights=np.array([0.125, 0.5, 0.5]),
    )
    costs = 0.125 * 0.004 + 0.5 * 0.002 + 0.25 * 0.001
    assert float(floor) == pytest.approx(0.25 * (0.02 + 0.04) - costs)


def test_float32_weight_bounds_preserve_budget_precision():
    budget = 0.1
    risk_free_rate = Fraction(budget - 1e-8)
    floor = _excess_return_floor(
        return_coefficients=np.ones(3),
        management_fees=0.0,
        risk_free_rate=risk_free_rate,
        liquidation_cost=Fraction(),
        min_weights=np.zeros(3, dtype=np.float32),
        max_weights=np.ones(3, dtype=np.float32),
        budget=budget,
        min_budget=None,
        max_budget=None,
    )
    # Each asset earns one, so gross portfolio return equals the budget.
    assert floor == Fraction(budget) - risk_free_rate


def test_diversification_factor_uses_volatilities(fixed_return_distribution_prior):
    model = MaximumDiversification(
        prior_estimator=fixed_return_distribution_prior(
            np.array([-0.002, 0, 0.002]), np.diag([0.01, 0.02, 0.03]) ** 2
        ),
        cardinality=2,
        management_fees=[0.001, 0.0, 0.0],
        solver="SCIP",
        save_problem=True,
    ).fit(np.eye(3))
    assert model.problem_.param_dict["factor_bound"].value == pytest.approx(
        (0.004 / 3) / 0.009
    )
    np.testing.assert_allclose(model.weights_, [0, 0.6, 0.4], atol=1e-5)


@pytest.mark.parametrize(
    "parameter,limit", [("min_weights", -np.inf), ("max_weights", np.inf)]
)
def test_ratio_requires_finite_selection_bounds(ratio_fit, parameter, limit):
    with pytest.raises(ValueError, match="finite 'max_weights' and 'min_weights'"):
        ratio_fit([0.001] * 3, [0.01, 0.02, 0.03], cardinality=2, **{parameter: limit})


@pytest.mark.parametrize("budget", [1.0, -1.0])
def test_single_asset_floor_uses_exact_excess_return(budget):
    value = 0.125
    next_value = np.nextafter(value, np.inf if budget > 0 else -np.inf)
    mu = np.array([value, next_value, value])
    expected = Fraction(budget) * (Fraction(next_value) - Fraction(value))
    assert (
        _excess_return_floor(
            return_coefficients=mu,
            management_fees=0.0,
            risk_free_rate=Fraction(budget * value),
            liquidation_cost=Fraction(),
            min_weights=-1.0,
            max_weights=1.0,
            budget=budget,
            min_budget=None,
            max_budget=None,
            cardinality=1,
        )
        == expected
    )


@pytest.mark.parametrize("ratio", [False, True])
def test_signed_intervals_match_enumerated_portfolios(
    fixed_return_distribution_prior, ratio
):
    mu = np.array([0.002, 0.001, 0.003, 0.0015])
    volatility = np.array([0.05, 0.08, 0.04, 0.06])
    lower = np.array([-0.4, -0.3, 0, 0.1])
    upper = np.array([1.0, 1.0, 0.6, 1.0])
    long_entry = np.array([0.2, 0.0, 0.7, 0.1])
    short_entry = np.array([-0.2, -0.4, 0.0, 0.0])
    objective = (
        ObjectiveFunction.MAXIMIZE_RATIO if ratio else ObjectiveFunction.MINIMIZE_RISK
    )
    model = MeanRisk(
        prior_estimator=fixed_return_distribution_prior(mu, np.diag(volatility**2)),
        objective_function=objective,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        cardinality=3,
        min_weights=lower,
        max_weights=upper,
        threshold_long=long_entry,
        threshold_short=short_entry,
        solver="SCIP",
    ).fit(np.eye(4))

    # Each choice of signs leaves an ordinary continuous portfolio problem.
    weights = cp.Variable(4)
    factor = cp.Variable(nonneg=True) if ratio else 1
    minimum, maximum = cp.Parameter(4), cp.Parameter(4)
    rows = [
        cp.sum(weights) == factor,
        weights >= minimum * factor,
        weights <= maximum * factor,
    ]
    if ratio:
        rows.append(mu @ weights == np.mean(mu))
    reference = cp.Problem(cp.Minimize(cp.norm(cp.multiply(volatility, weights))), rows)
    best = np.inf
    for states in product((-1, 0, 1), repeat=4):
        if np.count_nonzero(states) > 3:
            continue
        signs = np.array(states)
        lo = np.maximum(
            lower, np.where(signs < 0, lower, np.where(signs > 0, long_entry, 0))
        )
        hi = np.minimum(
            upper, np.where(signs > 0, upper, np.where(signs < 0, short_entry, 0))
        )
        if np.any(lo > hi) or lo.sum() > 1 or hi.sum() < 1:
            continue
        minimum.value, maximum.value = lo, hi
        best = min(best, reference.solve(solver="CLARABEL"))
    realized = (
        np.linalg.norm(volatility * model.weights_) * model.problem_values_["factor"]
    )
    assert realized == pytest.approx(best, rel=1e-5)


@pytest.mark.parametrize("transaction_costs", [0.0, 0.0001])
def test_online_diversification_updates_bound_after_learning(transaction_costs):
    rng = np.random.default_rng(42)
    batches = [rng.normal(size=(60, 4)) * scale for scale in (0.01, 0.03)]
    prior = EmpiricalPrior(mu_estimator=EWMu(), covariance_estimator=EWCovariance())
    model = MaximumDiversification(
        prior_estimator=prior,
        cardinality=2,
        solver="SCIP",
        transaction_costs=transaction_costs,
        save_problem=True,
    )
    for batch in batches:
        model.partial_fit(batch)
        distribution = model.prior_estimator_.return_distribution_
        minimum_volatility = np.sqrt(np.diag(distribution.covariance)).min()
        target = max(0.001, np.abs(distribution.mu).mean())
        assert model.problem_.param_dict["factor_bound"].value == pytest.approx(
            target / (minimum_volatility - transaction_costs)
        )
        assert np.count_nonzero(model.weights_ > 1e-7) <= 2


@pytest.mark.parametrize("cost_b", [0.0, 0.0001])
def test_return_floor_includes_fees_and_liquidation(
    nan_investable_test_data, fixed_return_distribution_prior, cost_b
):
    X, mu, covariance, mask = nan_investable_test_data
    model = MeanRisk(
        prior_estimator=fixed_return_distribution_prior(mu, covariance),
        solver="SCIP",
        save_problem=True,
        risk_measure=RiskMeasure.STANDARD_DEVIATION,
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        cardinality=2,
        management_fees={"A": -0.001, "B": 0.004},
        previous_weights={"B": 0.5, "C": 0.5},
        transaction_costs={"B": cost_b, "C": 0.002},
    ).fit(X)
    target = np.abs(mu[mask]).mean()
    # Investing in A gives the lowest net return after selling B and liquidating C.
    assert model.problem_.param_dict["factor_bound"].value == pytest.approx(
        target / (0.010 - 0.5 * cost_b)
    )
    assert model.weights_[~mask].item() == 0
