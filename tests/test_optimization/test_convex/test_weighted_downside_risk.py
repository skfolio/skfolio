from fractions import Fraction

import numpy as np
import pytest
from sklearn.base import clone

import skfolio.measures as mt
from skfolio import RiskMeasure
from skfolio.optimization import MeanRisk, ObjectiveFunction, RiskBudgeting


@pytest.fixture(params=[False, True], ids=["uniform", "nonuniform"])
def weighted_returns(request):
    rng = np.random.default_rng(42)
    returns = rng.normal(size=(50, 3)) * [0.008, 0.018, 0.04]
    returns += np.array([0.0005, 0.0015, 0.003]) - returns.mean(axis=0)
    weights = np.arange(1, 51, dtype=float) if request.param else np.ones(50)
    weights /= weights.sum()
    return returns, weights


@pytest.mark.parametrize(
    "risk_measure",
    [
        RiskMeasure.SEMI_VARIANCE,
        RiskMeasure.SEMI_DEVIATION,
        RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        RiskMeasure.FIRST_LOWER_PARTIAL_MOMENT,
    ],
)
@pytest.mark.parametrize(
    "model",
    [
        MeanRisk(),
        MeanRisk(objective_function=ObjectiveFunction.MAXIMIZE_RATIO),
        MeanRisk(objective_function=ObjectiveFunction.MAXIMIZE_UTILITY),
        RiskBudgeting(),
    ],
    ids=["minimize_risk", "maximize_ratio", "maximize_utility", "risk_budgeting"],
)
@pytest.mark.parametrize("target", [None, 0.001])
def test_weighted_downside_risk_value(
    weighted_returns, fixed_return_distribution_prior, risk_measure, model, target
):
    returns, weights = weighted_returns
    # Deliberately differ from the empirical mean to check prior-based centering.
    mu = np.array([0.001, 0.002, 0.004])
    model = clone(model).set_params(
        risk_measure=risk_measure,
        prior_estimator=fixed_return_distribution_prior(
            mu, np.cov(returns.T), sample_weight=weights
        ),
        min_acceptable_return=target,
        scale_objective=10,
        scale_constraints=100,
        solver_params={"tol_gap_abs": 1e-9, "tol_feas": 1e-9},
    )
    model.fit(returns)
    portfolio_target = mu @ model.weights_ if target is None else target
    expected = getattr(mt, risk_measure.value)(
        returns @ model.weights_,
        sample_weight=weights,
        min_acceptable_return=portfolio_target,
    )
    np.testing.assert_allclose(model.problem_values_["risk"], expected, rtol=1e-5)
    if isinstance(model, RiskBudgeting):
        degree = 2 if risk_measure == RiskMeasure.SEMI_VARIANCE else 1
        factor = model.problem_values_["factor"]
        assert factor != pytest.approx(1.0)
        assert model.problem_values_["objective"] == pytest.approx(
            expected * factor**degree, rel=2e-5, abs=1e-9
        )


@pytest.mark.parametrize(
    "risk_measure",
    [
        RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        RiskMeasure.FIRST_LOWER_PARTIAL_MOMENT,
        RiskMeasure.SEMI_VARIANCE,
        RiskMeasure.SEMI_DEVIATION,
    ],
)
@pytest.mark.parametrize("target", [np.array(0.004), None])
@pytest.mark.parametrize("active", [False, True])
def test_downside_target_with_nonunit_budget(
    weighted_returns, fixed_return_distribution_prior, risk_measure, target, active
):
    returns, probabilities = weighted_returns
    holdings = np.array([0.1, 0.2, 0.3])
    benchmark = np.array([0.25, 0.25, 0.1]) if active else None
    risk_weights = holdings - benchmark if active else holdings
    mu = np.array([0.008, 0.01, 0.012])
    if target is None:
        portfolio_target = mu @ risk_weights
    else:
        portfolio_target = target.item()
    expected = getattr(mt, risk_measure.value)(
        returns @ risk_weights,
        min_acceptable_return=portfolio_target,
        sample_weight=probabilities,
    )
    model = MeanRisk(
        risk_measure=risk_measure,
        objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
        min_acceptable_return=target,
        target_weights=benchmark,
        budget=holdings.sum(),
        min_weights=holdings,
        max_weights=holdings,
        prior_estimator=fixed_return_distribution_prior(
            mu, np.cov(returns.T), probabilities
        ),
    ).fit(returns)
    degree = 2 if risk_measure == RiskMeasure.SEMI_VARIANCE else 1
    values = model.problem_values_
    assert values["risk"] == pytest.approx(expected, abs=1e-8)
    assert values["objective"] / values["factor"] ** degree == pytest.approx(
        expected, abs=1e-8
    )

    model.set_params(
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        raise_on_failure=False,
        # Scaling helps Clarabel detect infeasibility for small semi-variance caps.
        scale_constraints=100,
        **{f"max_{risk_measure.value}": [1.1 * expected, 0.9 * expected]},
    )
    with pytest.warns(UserWarning, match="infeasible"):
        model.fit(returns)
    assert model.problem_values_[0]["risk"] == pytest.approx(expected, abs=1e-8)
    assert model.problem_values_[1] is None


@pytest.mark.parametrize("optimizer", [MeanRisk, RiskBudgeting])
@pytest.mark.parametrize(
    "target",
    [
        np.inf,
        np.nan,
        True,
        np.array(True),
        "0.001",
        1j,
        {"A": 0.01},
        [],
        [[0], [0, 1]],
        np.zeros((3, 1)),
        np.zeros(2),
        np.array([0.01, 0.02, 0.03]),
        [0, np.inf, 0],
    ],
)
def test_invalid_min_acceptable_return(optimizer, target):
    returns = np.random.default_rng(42).normal(size=(30, 3))
    model = optimizer(
        risk_measure=RiskMeasure.SEMI_DEVIATION, min_acceptable_return=target
    )
    with pytest.raises(ValueError, match="min_acceptable_return"):
        model.fit(returns)


def test_shared_shortfalls(weighted_returns, fixed_return_distribution_prior):
    returns, weights = weighted_returns
    model = MeanRisk(
        risk_measure=RiskMeasure.SEMI_DEVIATION,
        prior_estimator=fixed_return_distribution_prior(
            weights @ returns, np.cov(returns.T), sample_weight=weights
        ),
        min_acceptable_return=0.001,
        max_mean_absolute_deviation=0.01,
        max_first_lower_partial_moment=0.005,
        save_problem=True,
    ).fit(returns)

    expected = mt.semi_deviation(
        returns @ model.weights_,
        sample_weight=weights,
        min_acceptable_return=model.min_acceptable_return,
    )
    assert model.problem_values_["objective"] == pytest.approx(expected, abs=1e-8)

    # A different risk constraint binds in each optimization.
    model.set_params(
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        max_mean_absolute_deviation=[0.008, 0.016, 0.016],
        max_first_lower_partial_moment=[0.008, 0.005, 0.008],
        max_semi_deviation=[0.02, 0.02, 0.008],
    ).fit(returns)

    portfolio_returns = returns @ model.weights_.T
    measures = (
        (mt.mean_absolute_deviation, model.max_mean_absolute_deviation),
        (mt.first_lower_partial_moment, model.max_first_lower_partial_moment),
        (mt.semi_deviation, model.max_semi_deviation),
    )
    for i, (measure, limits) in enumerate(measures):
        realized = measure(
            portfolio_returns,
            sample_weight=weights,
            min_acceptable_return=model.min_acceptable_return,
        )
        assert np.all(realized <= np.asarray(limits) + 1e-8)
        assert realized[i] == pytest.approx(limits[i], abs=1e-8)

    # All three measures use the same shortfall variable and constraint.
    n = len(returns)
    assert sum(v.shape == (n,) for v in model.problem_.variables()) == 1
    assert sum(c.shape == (n,) for c in model.problem_.constraints) == 1


def test_fractional_return_target():
    returns = np.random.default_rng(42).normal(0, 0.01, (30, 2))
    model = MeanRisk(
        risk_measure=RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        min_acceptable_return=Fraction(1, 1000),
    ).fit(returns)
    expected = np.abs(returns @ model.weights_ - 0.001).mean()
    assert model.problem_values_["objective"] == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize(
    "risk_measure,limit",
    [(RiskMeasure.SEMI_VARIANCE, 0.008**2), (RiskMeasure.SEMI_DEVIATION, 0.008)],
)
def test_weighted_downside_risk_binding_limit(
    weighted_returns, fixed_return_distribution_prior, risk_measure, limit
):
    returns, weights = weighted_returns
    mu = weights @ returns
    model = MeanRisk(
        risk_measure=risk_measure,
        objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
        prior_estimator=fixed_return_distribution_prior(
            mu, np.cov(returns.T), sample_weight=weights
        ),
        scale_objective=100,
        scale_constraints=100,
        solver_params={"tol_gap_abs": 1e-9, "tol_feas": 1e-9},
        **{f"max_{risk_measure.value}": limit},
    )
    model.fit(returns)
    realized = getattr(mt, risk_measure.value)(
        returns @ model.weights_, sample_weight=weights
    )
    np.testing.assert_allclose(realized, limit, rtol=1e-5)

    if np.all(weights == weights[0]):
        model.set_params(prior_estimator=None).fit(returns)
        unweighted = getattr(mt, risk_measure.value)(returns @ model.weights_)
        np.testing.assert_allclose(unweighted, realized, rtol=1e-5)


@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.SEMI_VARIANCE, RiskMeasure.SEMI_DEVIATION]
)
@pytest.mark.parametrize("optimizer", [MeanRisk, RiskBudgeting])
def test_weighted_downside_risk_undefined_correction(
    fixed_return_distribution_prior, risk_measure, optimizer
):
    returns = np.array([[0.01, 0.02], [-0.01, -0.02]])
    model = optimizer(
        risk_measure=risk_measure,
        prior_estimator=fixed_return_distribution_prior(
            mu=returns[0],
            covariance=np.eye(2),
            sample_weight=np.array([1.0, 0.0]),
        ),
    )
    with pytest.raises(
        ValueError,
        match=r"correction 1 - sum\(sample_weight\*\*2\) "
        r"must be a positive number, got 0\.0$",
    ):
        model.fit(returns)


@pytest.mark.parametrize(
    "risk_measure", [RiskMeasure.SEMI_VARIANCE, RiskMeasure.SEMI_DEVIATION]
)
@pytest.mark.parametrize("minor_weight", [1e-18, 1e-24, 1e-30])
def test_concentrated_scenario_weights(
    fixed_return_distribution_prior, risk_measure, minor_weight
):
    returns = np.zeros((100, 2))
    returns[0] = [0.01, 0.01]
    returns[1] = [-0.02, -0.01]
    probabilities = np.zeros(100)
    probabilities[:2] = [1.0, minor_weight]
    model = MeanRisk(
        risk_measure=risk_measure,
        prior_estimator=fixed_return_distribution_prior(
            returns[0], np.eye(2), probabilities
        ),
        min_acceptable_return=0,
    ).fit(returns)
    # For two probabilities p and q, the sample correction is 2*p*q.
    p = probabilities[0] / probabilities.sum()
    expected = 0.01**2 / (2 * p)
    if risk_measure == RiskMeasure.SEMI_DEVIATION:
        expected = np.sqrt(expected)
    np.testing.assert_allclose(model.weights_, [0.0, 1.0], atol=1e-4)
    assert model.problem_values_["risk"] == pytest.approx(expected, rel=1e-5)
    assert model.problem_values_["objective"] == pytest.approx(expected, rel=1e-5)
