"""Independent finite-difference checks for retained objective kernels."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from tests.test_optimization.test_online.objective_utils import (
    AUTOGRAD_MEASURE_MAPPING,
    finite_difference_gradient,
    ref_cdar_from_returns,
    ref_edar_from_returns,
)

from skfolio.measures import (
    PerfMeasure,
    RiskMeasure,
    cvar,
    evar,
    first_lower_partial_moment,
    mean_absolute_deviation,
    semi_deviation,
    semi_variance,
)
from skfolio.optimization.online._autograd_objectives import (
    MeasureObjective,
    _analytical_log_wealth_gradient,
    _drawdowns_and_derivatives,
    _wealth_and_dwealth,
    create_mean_reversion_objective,
)


def numerical_jacobian(function, weights):
    step = 1e-6
    directions = np.eye(len(weights)) * step
    return np.stack(
        [
            (function(weights + direction) - function(weights - direction)) / (2 * step)
            for direction in directions
        ],
        axis=-1,
    )


@pytest.mark.parametrize("first_return", [0.1, -2.0, -3.0])
def test_wealth_kernel_matches_product_and_derivative(first_return):
    weights = np.array([0.5, 0.5])
    returns = np.array([[first_return, 0.0], [-0.03, 0.04], [0.02, -0.01]])

    # Includes zero and negative gross factors to exercise the direct-product
    # derivative. These are algebraic kernel cases, not supported public inputs.
    def reference(w):
        return np.cumprod(1 + returns @ w)

    wealth, derivative = _wealth_and_dwealth(returns, weights)
    assert_allclose(wealth, reference(weights), atol=1e-12)
    assert_allclose(derivative, numerical_jacobian(reference, weights), atol=1e-9)


@pytest.mark.parametrize("compounded", [False, True])
def test_drawdown_kernel_matches_independent_path_derivative(compounded):
    weights = np.array([0.4, 0.6])
    returns = np.array([[0.03, 0.05], [-0.08, -0.04], [0.2, 0.1], [-0.03, -0.07]])

    def reference(w):
        path = np.cumprod(1 + returns @ w) if compounded else np.cumsum(returns @ w)
        peak = np.maximum.accumulate(np.r_[1.0 if compounded else 0.0, path])[1:]
        return 1.0 - path / peak if compounded else peak - path

    drawdown, derivative = _drawdowns_and_derivatives(returns, weights, compounded)
    assert_allclose(drawdown, reference(weights), atol=1e-12)
    assert_allclose(derivative, numerical_jacobian(reference, weights), atol=1e-9)


@pytest.mark.parametrize("kind", ["hinge", "squared_hinge", "softplus"])
@pytest.mark.parametrize("epsilon", [0.5, 2.0])
def test_reversion_objective_matches_scalar_loss_and_derivative(kind, epsilon):
    weights = np.array([0.3, 0.7])
    phi = np.array([1.2, 0.8])
    beta = 3.0
    obj = create_mean_reversion_objective(kind, epsilon=epsilon, beta=beta)

    def reference(w):
        margin = epsilon - phi @ w
        if kind == "hinge":
            return max(0.0, margin)
        if kind == "squared_hinge":
            return max(0.0, margin) ** 2
        return np.logaddexp(0, beta * margin) / beta

    assert_allclose(obj.loss(weights, phi), reference(weights))
    assert_allclose(
        obj.grad(weights, phi), numerical_jacobian(reference, weights), atol=1e-9
    )


def test_unknown_reversion_objective_rejected():
    with pytest.raises(ValueError, match="Unknown mean-reversion objective"):
        create_mean_reversion_objective("unknown", epsilon=1.0)


@pytest.mark.parametrize("gross_return", [0.0, -0.2, np.inf, np.nan])
@pytest.mark.parametrize("use_autograd", [False, True])
def test_log_wealth_rejects_invalid_portfolio_domain(gross_return, use_autograd):
    weights = np.array([1.0, 0.0])
    returns = np.array([gross_return - 1.0, 0.0])
    objective = MeasureObjective(PerfMeasure.LOG_WEALTH, use_autograd=use_autograd)
    for function in (objective.loss, objective.grad, _analytical_log_wealth_gradient):
        with pytest.raises(ValueError, match=r"gross returns.*strictly positive"):
            function(weights, returns)


@pytest.mark.parametrize("use_autograd", [False, True])
def test_log_wealth_preserves_strictly_positive_small_gross_return(use_autograd):
    weights = np.array([1.0, 0.0])
    returns = np.array([-1.0 + 5e-14, 0.0])
    objective = MeasureObjective(PerfMeasure.LOG_WEALTH, use_autograd=use_autograd)
    gross_return = 1.0 + returns @ weights
    assert 0 < gross_return < 1e-12
    assert objective.loss(weights, returns) == pytest.approx(-np.log(gross_return))
    assert_allclose(objective.grad(weights, returns), -returns / gross_return)


@pytest.mark.parametrize(
    "measure,reference,constructor_options,measure_options",
    [
        pytest.param(
            RiskMeasure.CVAR,
            cvar,
            {"cvar_beta": 0.5},
            {"beta": 0.5},
            id="cvar-confidence",
        ),
        pytest.param(
            RiskMeasure.EVAR,
            evar,
            {"evar_beta": 0.5},
            {"beta": 0.5},
            id="evar-confidence",
        ),
        pytest.param(
            RiskMeasure.CDAR,
            ref_cdar_from_returns,
            {"cdar_beta": 0.5},
            {"beta": 0.5},
            id="cdar-confidence",
        ),
        pytest.param(
            RiskMeasure.EDAR,
            ref_edar_from_returns,
            {"edar_beta": 0.5},
            {"beta": 0.5},
            id="edar-confidence",
        ),
        pytest.param(
            RiskMeasure.SEMI_VARIANCE,
            semi_variance,
            {"min_acceptable_return": 0.1},
            {"min_acceptable_return": 0.1},
            id="semi-variance-threshold",
        ),
        pytest.param(
            RiskMeasure.SEMI_DEVIATION,
            semi_deviation,
            {"min_acceptable_return": 0.1},
            {"min_acceptable_return": 0.1},
            id="semi-deviation-threshold",
        ),
        pytest.param(
            RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
            mean_absolute_deviation,
            {"min_acceptable_return": 0.1},
            {"min_acceptable_return": 0.1},
            id="mean-absolute-deviation-threshold",
        ),
        pytest.param(
            RiskMeasure.FIRST_LOWER_PARTIAL_MOMENT,
            first_lower_partial_moment,
            {"min_acceptable_return": 0.1},
            {"min_acceptable_return": 0.1},
            id="lower-partial-moment-threshold",
        ),
    ],
)
@pytest.mark.parametrize("configure_at", ["constructor", "method-control", "override"])
@pytest.mark.parametrize("quantity", ["loss", "gradient"])
@pytest.mark.parametrize("use_autograd", [False, True])
def test_objective_configuration_matches_shared_measure(
    measure,
    reference,
    constructor_options,
    measure_options,
    configure_at,
    quantity,
    use_autograd,
):
    returns = np.array([[-0.1, -0.2], [-0.2, 0.1], [0.3, 0.01], [0.4, 0.02]])
    weights = np.array([0.5, 0.5])
    if configure_at == "override":
        initial_options = dict.fromkeys(constructor_options, 0.0)
    elif configure_at == "constructor":
        initial_options = constructor_options
    else:
        initial_options = {}
    objective = MeasureObjective(
        measure=measure, use_autograd=use_autograd, **initial_options
    )
    call_options = measure_options if configure_at != "constructor" else {}

    def reference_loss(w):
        return reference(returns @ w, **measure_options)

    if quantity == "loss":
        actual = objective.loss(weights, returns, **call_options)
        expected = reference_loss(weights)
    else:
        actual = objective.grad(weights, returns, **call_options)
        expected = finite_difference_gradient(reference_loss, weights)

    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
    for name, value in initial_options.items():
        assert getattr(objective, name) == value


@pytest.mark.parametrize(
    "measure", [RiskMeasure.CVAR, RiskMeasure.EVAR, RiskMeasure.CDAR, RiskMeasure.EDAR]
)
@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("use_autograd", [False, True])
def test_constructor_tail_confidence_endpoints_match_shared_measure(
    measure, beta, use_autograd
):
    returns = np.array([[-0.1, -0.2], [-0.2, 0.1], [0.3, 0.01], [0.4, 0.02]])
    weights = np.array([0.5, 0.5])
    objective = MeasureObjective(
        measure=measure,
        use_autograd=use_autograd,
        **{f"{measure.value}_beta": beta},
    )
    _, reference = AUTOGRAD_MEASURE_MAPPING[measure]

    def reference_loss(w):
        return reference(returns @ w, beta=beta)

    assert_allclose(
        objective.loss(weights, returns), reference_loss(weights), atol=1e-9
    )
    assert_allclose(
        objective.grad(weights, returns),
        finite_difference_gradient(reference_loss, weights),
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "measure",
    [
        RiskMeasure.SEMI_VARIANCE,
        RiskMeasure.SEMI_DEVIATION,
        RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
        RiskMeasure.FIRST_LOWER_PARTIAL_MOMENT,
    ],
)
@pytest.mark.parametrize("threshold", [None, 0.0])
@pytest.mark.parametrize("use_autograd", [False, True])
def test_zero_and_mean_targets_match_shared_measure(measure, threshold, use_autograd):
    returns = np.array([[-0.1, -0.2], [-0.2, 0.1], [0.3, 0.01], [0.4, 0.02]])
    weights = np.array([0.5, 0.5])
    objective = MeasureObjective(
        measure=measure,
        use_autograd=use_autograd,
        min_acceptable_return=threshold,
    )
    _, reference = AUTOGRAD_MEASURE_MAPPING[measure]

    def reference_loss(w):
        return reference(returns @ w, min_acceptable_return=threshold)

    assert_allclose(
        objective.loss(weights, returns), reference_loss(weights), atol=1e-9
    )
    assert_allclose(
        objective.grad(weights, returns),
        finite_difference_gradient(reference_loss, weights),
        atol=1e-9,
    )


@pytest.mark.parametrize("measure", [PerfMeasure.MEAN, RiskMeasure.SEMI_VARIANCE])
def test_risk_free_rate_does_not_change_absolute_return_measures(measure):
    returns = np.array([[-0.1, -0.2], [-0.2, 0.1], [0.3, 0.01], [0.4, 0.02]])
    weights = np.array([0.5, 0.5])
    objective = MeasureObjective(measure=measure, risk_free_rate=0.1)
    _, reference = AUTOGRAD_MEASURE_MAPPING[measure]
    sign = -1 if measure == PerfMeasure.MEAN else 1
    assert_allclose(
        objective.loss(weights, returns), sign * reference(returns @ weights)
    )


@pytest.mark.xfail(
    strict=True, reason="The analytical gradient broadcasts across assets"
)
@pytest.mark.parametrize("n_rows", [1, 2, 3])
def test_log_wealth_batch_gradient_matches_cumulative_loss(n_rows):
    returns = np.array([[0.2, 0.0], [0.0, 0.1], [0.02, -0.03]])[:n_rows]
    weights = np.array([0.4, 0.6])
    objective = MeasureObjective(PerfMeasure.LOG_WEALTH)
    expected = numerical_jacobian(lambda w: -np.log1p(returns @ w).sum(), weights)
    assert_allclose(objective.grad(weights, returns), expected, atol=1e-9)
