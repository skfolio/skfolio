from __future__ import annotations

import operator
import types

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as sco
import sklearn.utils.metadata_routing as skm
from sklearn.base import clone

import skfolio.measures as sm
import skfolio.prior._entropy_pooling as ep_module
from skfolio.distribution import Gaussian, GaussianCopula, VineCopula
from skfolio.exceptions import GroupNotFoundError, SolverError
from skfolio.moments import ShrunkCovariance, ShrunkMu
from skfolio.prior import (
    EmpiricalPrior,
    EntropyPooling,
    SyntheticData,
    TimeSeriesFactorModel,
)
from skfolio.prior._entropy_pooling import (
    _extract_prior_assets,
    _parse_correlation_view,
    _replace_prior_views,
)


# 23
@pytest.fixture(
    scope="module",
    params=["TNC", "CLARABEL"],
)
def solver(request):
    return request.param


@pytest.fixture(scope="module")
def views():
    views = [
        "AAPL>= prior(AAPL)*3.25",
        "AAPL >=3.25*prior(ABL)",
        "AAPL >= 3.5 * prior(XXL)",
        r"AAPL >=prior(A_1) * 3.5",
        r"AAPL ==prior(A B)* 3.5",
        r"AAPL <=   prior(A 2) *3.5 ",
        "AAPL >=   A3 ",
        "BA/ LN Equity ==   prior(BA/ LN Equity)",
    ]
    return views


def test_no_views(X, solver):
    model = EntropyPooling(solver=solver)
    model.fit(X)
    np.testing.assert_almost_equal(
        model.return_distribution_.sample_weight, np.ones(len(X)) / len(X)
    )
    np.testing.assert_almost_equal(model.relative_entropy_, 0.0)
    np.testing.assert_almost_equal(model.effective_number_of_scenarios_, len(X))


def test_mean_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AAPL >= 0.002",
            "AMD == 0.003",
            "BAC <= 0.0001",
            "UNH >= 0.0",
            "WMT <= 0.5",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    mean = sm.mean(np.array(X), sw)

    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.00298, 5)
    np.testing.assert_almost_equal(model.effective_number_of_scenarios_, 2256.26377, 1)
    np.testing.assert_almost_equal(mean[0], 0.002, 5)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(mean[2], 0.0001, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)
    np.testing.assert_array_almost_equal(
        mean,
        [
            2.00e-03,
            3.00e-03,
            1.00e-04,
            8.10e-04,
            5.40e-04,
            4.00e-05,
            1.01e-03,
            5.70e-04,
            3.40e-04,
            4.70e-04,
            1.28e-03,
            6.70e-04,
            1.50e-03,
            7.00e-04,
            5.90e-04,
            6.00e-04,
            1.60e-04,
            1.21e-03,
            5.80e-04,
            3.60e-04,
        ],
        4,
    )


def test_mean_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AAPL >= prior(AAPL) * 1.2",
            "AMD == prior(AMD)",
            "BAC <= prior(BAC)*0.8",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    prior_mean = np.mean(x, axis=0)
    mean = sm.mean(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.000175, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    assert mean[0] >= prior_mean[0] * 1.2
    np.testing.assert_almost_equal(mean[1], prior_mean[1], 5)
    assert mean[2] <= prior_mean[2] * 0.8
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 7)


def test_mean_views_prior_estimator(X, solver):
    model = EntropyPooling(
        prior_estimator=EmpiricalPrior(mu_estimator=ShrunkMu()),
        solver=solver,
        mean_views=[
            "AAPL >= prior(AAPL) * 1.2",
            "AMD == prior(AMD)",
            "BAC <= prior(BAC)*0.8",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    prior_mean = ShrunkMu().fit(x).mu_
    mean = sm.mean(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.000133, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 5)
    assert (mean[0] - prior_mean[0] * 1.2) >= -1e-6  # allow for numerical tolerance
    np.testing.assert_almost_equal(mean[1], prior_mean[1], 5)
    assert (mean[2] - prior_mean[2] * 0.8) <= 1e-6  # allow for numerical tolerance
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)


@pytest.mark.parametrize(
    "view", ["2 * AAPL == 0.06", "0.03 == AAPL", "2 * AAPL >= 0.06"]
)
def test_value_at_risk_view_coefficient(X, view):
    model = EntropyPooling(value_at_risk_views=[view]).fit(X)
    weights = model.return_distribution_.sample_weight
    np.testing.assert_allclose(
        weights[X["AAPL"] <= -0.03].sum(), 1 - model.value_at_risk_beta, atol=1e-5
    )


def test_value_at_risk_zero_upper_view(X, solver):
    model = EntropyPooling(solver=solver, value_at_risk_views=["AAPL <= 0"]).fit(X)
    weights = model.return_distribution_.sample_weight
    np.testing.assert_allclose(
        weights[X["AAPL"] < 0].sum(), 1 - model.value_at_risk_beta, atol=1e-5
    )


def test_value_at_risk_upper_bound_with_fixed_mean(solver):
    # The mean fixes the probability of a loss at exactly 5%, which satisfies the cap.
    X = np.zeros((20, 1))
    X[0, 0] = -0.10
    model = EntropyPooling(
        solver=solver, mean_views=["x0 == -0.005"], value_at_risk_views=["x0 <= 0"]
    ).fit(X)
    weights = model.return_distribution_.sample_weight
    np.testing.assert_allclose(weights, 1 / len(X), atol=1e-6)


@pytest.mark.parametrize("n_above, n_equal", [(1, 2), (4, 3), (8, 3), (5, 0)])
def test_value_at_risk_quantile_coverage(solver, n_above, n_equal):
    """Check both tail probabilities when the target is a loss or lies between losses.

    Parameters
    ----------
    solver : str
        Entropy pooling solver.

    n_above : int
        Number of losses strictly above the target.

    n_equal : int
        Number of losses equal to the target.
    """
    losses = np.zeros(100)
    losses[:n_above] = 0.09
    losses[n_above : n_above + n_equal] = 0.05
    model = EntropyPooling(solver=solver, value_at_risk_views=["x0 == 0.05"])
    model.fit(-losses[:, np.newaxis])

    weights = model.return_distribution_.sample_weight
    tail_probability = 1 - model.value_at_risk_beta
    assert weights[losses > 0.05].sum() <= tail_probability + 1e-5
    assert weights[losses >= 0.05].sum() >= tail_probability - 1e-5

    # A valid prior quantile needs no reweighting, even when it lies between losses.
    if n_above <= 5 <= n_above + n_equal:
        np.testing.assert_allclose(weights, 1 / len(losses), atol=1e-5)


@pytest.mark.parametrize(
    "view, loss",
    [
        ("x0 <= 0", 0.0),
        ("x0 <= 0.10", 0.0),
        ("3 * x0 <= 0.15", 0.05),
        ("3 * x0 == 0.15", 0.05),
        ("x0 == prior(x0)", 1 - 99.9 / 100),
    ],
)
def test_value_at_risk_satisfied_view(solver, view, loss):
    X = np.full((100, 1), -loss)
    X[0, 0] = -0.09
    model = EntropyPooling(solver=solver, value_at_risk_views=[view]).fit(X)
    weights = model.return_distribution_.sample_weight
    np.testing.assert_allclose(weights, 1 / len(X), atol=1e-5)
    assert sm.value_at_risk(X[:, 0], sample_weight=weights) == loss


@pytest.mark.parametrize("op", ["==", ">="])
def test_value_at_risk_view_roundoff(solver, op):
    X = np.zeros((100, 1))
    X[0, 0] = -0.09
    reference = EntropyPooling(
        solver=solver, value_at_risk_views=[f"x0 {op} 0.09"]
    ).fit(X)
    model = EntropyPooling(
        solver=solver, value_at_risk_views=[f"3 * x0 {op} 0.27"]
    ).fit(X)
    weights = model.return_distribution_.sample_weight
    np.testing.assert_allclose(weights, reference.return_distribution_.sample_weight)
    np.testing.assert_allclose(weights[0], 1 - model.value_at_risk_beta, atol=1e-5)


def test_value_at_risk_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        value_at_risk_views=[
            "AAPL == 0.03",
            "AMD == 0.06",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    value_at_risk = sm.value_at_risk(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.002375, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(value_at_risk[0], 0.03, 3)
    np.testing.assert_almost_equal(value_at_risk[1], 0.06, 3)


def test_value_at_risk_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        value_at_risk_views=[
            "AAPL >= prior(AAPL) * 1.2",
            "AMD == prior(AMD)",
            "BAC <= prior(BAC)*0.8",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    value_at_risk_prior = sm.value_at_risk(x)
    value_at_risk = sm.value_at_risk(x, sample_weight=sw)
    # Only losses strictly above AMD's prior VaR count toward the 5% cap.
    above = x[:, 1] < -value_at_risk_prior[1]
    np.testing.assert_allclose(sw[above].sum(), 1 - model.value_at_risk_beta, atol=1e-5)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.014577, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(value_at_risk[0], value_at_risk_prior[0] * 1.2, 3)
    np.testing.assert_almost_equal(value_at_risk[1], value_at_risk_prior[1], 3)
    np.testing.assert_almost_equal(value_at_risk[2], value_at_risk_prior[2] * 0.8, 3)


def test_cvar_views(X, solver):
    model = EntropyPooling(solver=solver, cvar_views=["AAPL == 0.05"])
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    cvar = sm.cvar(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.002751, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(cvar[0], 0.05, 5)


def test_cvar_prior_views(X, solver):
    model = EntropyPooling(solver=solver, cvar_views=["AAPL == prior(AAPL)*1.3"])
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    cvar_prior = sm.cvar(x)
    cvar = sm.cvar(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.006599, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(cvar[0], cvar_prior[0] * 1.3, 5)


@pytest.mark.parametrize("beta", [0.9, 0.99])
def test_value_at_risk_views_prior_beta(X, solver, beta):
    """`prior(...)` is the prior VaR at `value_at_risk_beta`."""
    model = EntropyPooling(
        solver=solver,
        value_at_risk_views=["AAPL == prior(AAPL) * 1.2"],
        value_at_risk_beta=beta,
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    # The view holds when the probability of a loss beyond the new VaR is `1 - beta`.
    value_at_risk = sm.value_at_risk(x, beta=beta)[0] * 1.2
    np.testing.assert_almost_equal(sw[x[:, 0] <= -value_at_risk].sum(), 1 - beta, 5)


@pytest.mark.parametrize("beta", [0.9, 0.99])
def test_cvar_prior_views_beta(X, solver, beta):
    """`prior(...)` is the prior CVaR at `cvar_beta`."""
    model = EntropyPooling(
        solver=solver, cvar_views=["AAPL == prior(AAPL) * 1.2"], cvar_beta=beta
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    cvar_prior = sm.cvar(x, beta=beta)
    cvar = sm.cvar(x, beta=beta, sample_weight=sw)
    np.testing.assert_almost_equal(cvar[0], cvar_prior[0] * 1.2, 4)


@pytest.mark.parametrize("measure", ["value_at_risk", "cvar", "skew", "kurtosis"])
def test_prior_views_weighted_prior(X, measure):
    """`prior(...)` uses the sample weights of the prior distribution."""
    prior_estimator = EntropyPooling(variance_views=["AAPL == 2 * prior(AAPL)"])
    prior_sw = clone(prior_estimator).fit(X).return_distribution_.sample_weight

    model = EntropyPooling(
        prior_estimator=prior_estimator,
        **{f"{measure}_views": ["AAPL == prior(AAPL)"]},
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X["AAPL"])
    measure_func = getattr(sm, measure)
    np.testing.assert_allclose(
        measure_func(x, sample_weight=sw),
        measure_func(x, sample_weight=prior_sw),
        rtol=1e-2,
    )


@pytest.mark.parametrize(
    "views",
    [
        ["AAPL == 0.05", "XOM == 0.06"],
        ["XOM == 0.06", "AAPL == 0.05"],
        ["2 * AAPL == 0.10", "XOM == 0.06"],
        ["0.05 == AAPL", "XOM == 0.06"],
    ],
)
def test_cvar_multiple_views(X, solver, views):
    model = EntropyPooling(solver=solver, cvar_views=views)
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    cvar = sm.cvar(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.013235, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(cvar[0], 0.05, 4)
    np.testing.assert_almost_equal(cvar[19], 0.06, 4)


def test_mean_var_cvar_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AAPL >= 0.002",
            "AMD == 0.003",
            "BAC <= 0.0001",
            "UNH >= 0.0",
            "WMT <= 0.5",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        value_at_risk_views=["AAPL == 0.03", "AMD == 0.06"],
        cvar_views=["AAPL == 0.05"],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    np.testing.assert_almost_equal(
        model.relative_entropy_, sw @ np.log(sw / (np.ones(len(sw)) / len(sw)))
    )
    x = np.array(X)
    mean = sm.mean(x, sample_weight=sw)
    value_at_risk = sm.value_at_risk(x, sample_weight=sw)
    cvar = sm.cvar(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.011436, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[0], 0.002, 5)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(mean[2], 0.0001, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)
    np.testing.assert_almost_equal(value_at_risk[0], 0.03, 4)
    np.testing.assert_almost_equal(value_at_risk[1], 0.06, 3)
    np.testing.assert_almost_equal(cvar[0], 0.05, 5)


def test_variance_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        variance_views=[
            "AAPL >= 0.0004",
            "AMD == 0.002",
            "BAC <= 0.0003",
            "UNH >= 0.0",
            "WMT <= 0.5",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.026435, 3)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(variance[0], 0.0004, 5)
    np.testing.assert_almost_equal(variance[1], 0.002, 5)
    np.testing.assert_almost_equal(variance[2], 0.0003, 5)
    np.testing.assert_almost_equal(
        1.5 * variance[3] - (2 * variance[4] + 3 * variance[5]), 0, 5
    )


def test_variance_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        variance_views=[
            "AAPL >= prior(AAPL)*2",
            "AMD == 0.002",
            "BAC <= 0.5 * prior(BAC)",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    variance_prior = sm.variance(x)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.116059, 3)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(variance[0], variance_prior[0] * 2, 5)
    np.testing.assert_almost_equal(variance[1], 0.002, 5)
    np.testing.assert_almost_equal(variance[2], variance_prior[2] * 0.5, 5)


def test_variance_views_prior_estimator(X, solver):
    model = EntropyPooling(
        prior_estimator=EmpiricalPrior(covariance_estimator=ShrunkCovariance()),
        solver=solver,
        variance_views=[
            "AAPL >= prior(AAPL)*2",
            "AMD == 0.002",
            "BAC <= 0.5 * prior(BAC)",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    variance_prior = ShrunkCovariance().fit(x).covariance_.diagonal()
    variance = sm.variance(x, sample_weight=sw, biased=True)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.119500, 4)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(variance[0], variance_prior[0] * 2, 5)
    np.testing.assert_almost_equal(variance[1], 0.002, 5)
    np.testing.assert_almost_equal(variance[2], variance_prior[2] * 0.5, 5)


def test_mean_variance_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AAPL >= 0.002",
            "AMD == 0.003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        variance_views=[
            "AAPL >= 0.0004",
            "AMD == 0.002",
            "BAC <= 0.0003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    mean = sm.mean(x, sample_weight=sw)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.027149, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[0], 0.002, 5)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)
    np.testing.assert_almost_equal(variance[0], 0.0004, 5)
    np.testing.assert_almost_equal(variance[1], 0.002, 5)
    np.testing.assert_almost_equal(variance[2], 0.0003, 5)
    np.testing.assert_almost_equal(
        1.5 * variance[3] - (2 * variance[4] + 3 * variance[5]), 0, 5
    )


@pytest.mark.parametrize("return_scale", [1.0, 1.0 + 1e-15])
def test_mean_cvar_variance_views(X, solver, return_scale):
    # Exercise sensitivity to rounding in the nested CVaR optimization.
    X = X * return_scale
    solver_params = None
    if solver == "TNC":
        # Relax objective convergence for this tightly constrained case while
        # retaining the original step size and all accuracy assertions below.
        solver_params = {
            "maxfun": 5000,
            "ftol": 1e-10,
            "xtol": 1e-8,
            "gtol": 1e-8,
            "stepmx": 1,
        }
    model = EntropyPooling(
        solver=solver,
        solver_params=solver_params,
        mean_views=[
            "AMD == 0.003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        variance_views=[
            "AAPL >= 0.0004",
            "AMD == 0.002",
            "BAC <= 0.0003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        cvar_views=["AAPL == 0.10"],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight

    np.testing.assert_almost_equal(model.relative_entropy_, 0.208164, 4)
    x = np.array(X)
    mean = sm.mean(x, sample_weight=sw)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    cvar = sm.cvar(x, sample_weight=sw)

    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[0], -0.002055, 5)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)
    np.testing.assert_almost_equal(variance[0], 0.00077226, 4)
    np.testing.assert_almost_equal(variance[1], 0.002, 5)
    np.testing.assert_almost_equal(variance[2], 0.0003, 5)
    np.testing.assert_almost_equal(
        1.5 * variance[3] - (2 * variance[4] + 3 * variance[5]), 0, 5
    )
    np.testing.assert_almost_equal(cvar[0], 0.10, 5)


def test_cvar_variance_views(X, solver):
    solver_params = None
    if solver == "TNC":
        # Match the objective tolerance used by test_mean_cvar_variance_views.
        solver_params = {
            "maxfun": 5000,
            "ftol": 1e-10,
            "xtol": 1e-8,
            "gtol": 1e-8,
            "stepmx": 1,
        }
    model = EntropyPooling(
        solver=solver,
        solver_params=solver_params,
        variance_views=[
            "AAPL >= 0.0005",
            "AMD == 0.003",
        ],
        cvar_views=["AAPL == 0.10"],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    np.testing.assert_almost_equal(model.relative_entropy_, 0.09407, 5)
    x = np.array(X)
    mean = sm.mean(x, sample_weight=sw)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    cvar = sm.cvar(x, sample_weight=sw)

    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)

    np.testing.assert_almost_equal(mean[0], -0.0033, 3)
    np.testing.assert_almost_equal(mean[1], -0.0021, 4)
    assert variance[0] >= 0.0005
    np.testing.assert_almost_equal(variance[1], 0.003, 4)
    np.testing.assert_almost_equal(cvar[0], 0.10, 5)
    np.testing.assert_almost_equal(cvar[1], 0.121, 3)


def test_correlation_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        correlation_views=[
            "(AAPL,AMD) == 0.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.10",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    corr = sm.correlation(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.071610, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(corr[0, 1], 0.5, 5)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 5)
    np.testing.assert_almost_equal(corr[18, 19], 0.1, 5)


def test_correlation_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        correlation_views=[
            "(AAPL,AMD) == prior(AAPL,AMD)*1.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.3 * prior(WMT, XOM)",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    corr_prior = np.corrcoef(x.T)
    corr = sm.correlation(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.075878, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(corr[0, 1], corr_prior[0, 1] * 1.5, 5)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 5)
    np.testing.assert_almost_equal(corr[18, 19], corr_prior[18, 19] * 0.3, 5)


def test_negative_correlation_views(X, solver):
    model = EntropyPooling(solver=solver, correlation_views=["(RRC, WMT) == -0.1"])
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    corr = sm.correlation(np.array(X), sw)
    np.testing.assert_almost_equal(corr[16, 18], -0.1, 5)


def test_negative_correlation_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver, correlation_views=["(AAPL, AMD) == -0.5 * prior(AAPL, AMD)"]
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    corr_prior = np.corrcoef(x.T)
    corr = sm.correlation(x, sw)
    np.testing.assert_almost_equal(corr[0, 1], -0.5 * corr_prior[0, 1], 5)


def test_correlation_views_prior_estimator(X, solver):
    model = EntropyPooling(
        solver=solver,
        prior_estimator=EmpiricalPrior(covariance_estimator=ShrunkCovariance()),
        correlation_views=[
            "(AAPL,AMD) == prior(AAPL,AMD)*1.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.3 * prior(WMT, XOM)",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    cov_prior = ShrunkCovariance().fit(x).covariance_
    diag = np.sqrt(np.diag(np.diag(cov_prior)))
    gaid = np.linalg.inv(diag)
    corr_prior = gaid @ cov_prior @ gaid
    corr = sm.correlation(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.073717, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(corr[0, 1], corr_prior[0, 1] * 1.5, 5)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 5)
    np.testing.assert_almost_equal(corr[18, 19], corr_prior[18, 19] * 0.3, 5)


def test_mean_correlation_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AMD == 0.003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        correlation_views=[
            "(AAPL,AMD) == 0.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.10",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    mean = sm.mean(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.076290976, 5)
    corr = sm.correlation(x, sw)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)
    np.testing.assert_almost_equal(corr[0, 1], 0.5, 5)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 5)
    np.testing.assert_almost_equal(corr[18, 19], 0.1, 5)


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_mean_variance_correlation_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AMD == 0.003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        variance_views=[
            "AAPL == 0.0005",
            "AMD == 0.003",
        ],
        correlation_views=[
            "(AAPL,AMD) == 0.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.10",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    mean = sm.mean(x, sw)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    corr = sm.correlation(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.185747, 3)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_allclose(
        1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, atol=1e-6, rtol=0
    )
    np.testing.assert_almost_equal(variance[0], 0.0005)
    np.testing.assert_almost_equal(variance[1], 0.003, 5)
    np.testing.assert_almost_equal(corr[0, 1], 0.5, 4)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 4)
    np.testing.assert_almost_equal(corr[18, 19], 0.1, 3)


def test_cvar_correlation_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        correlation_views=[
            "(AAPL,AMD) == 0.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.10",
        ],
        cvar_views=["AAPL == 0.10"],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    np.testing.assert_almost_equal(model.relative_entropy_, 0.220522, 4)
    x = np.array(X)
    mean = sm.mean(x, sw)
    corr = sm.correlation(x, sw)

    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)

    np.testing.assert_almost_equal(mean[0], -0.0033, 4)
    np.testing.assert_almost_equal(mean[1], -0.0021, 4)
    np.testing.assert_almost_equal(corr[0, 1], 0.5, 5)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 5)
    np.testing.assert_almost_equal(corr[18, 19], 0.1, 5)
    np.testing.assert_almost_equal(sm.cvar(returns=x[:, 0], sample_weight=sw), 0.10, 5)
    np.testing.assert_almost_equal(sm.cvar(returns=x[:, 1], sample_weight=sw), 0.109, 2)


def test_skew_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        skew_views=[
            "AAPL == -0.1",
            "BAC >= 2.0",
            "WMT <= -0.3",
            "2.5 * BBY == 1.4*CVX + 4*GE",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    skew = sm.skew(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.010719, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1)
    np.testing.assert_almost_equal(skew[0], -0.1, 4)
    np.testing.assert_almost_equal(skew[2], 2.0, 4)
    np.testing.assert_almost_equal(skew[18], -0.3, 4)
    np.testing.assert_almost_equal(2.5 * skew[3] - (1.4 * skew[4] + 4 * skew[5]), 0, 3)


def test_skew_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        skew_views=[
            "AAPL == prior(AAPL)*1.5",
            "BAC >= 2.0",
            "WMT <= prior(WMT)*0.3",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    skew_prior = sm.skew(x)
    skew = sm.skew(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.007809, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(skew[0], skew_prior[0] * 1.5, 3)
    np.testing.assert_almost_equal(skew[2], 2.0, 3)
    np.testing.assert_almost_equal(skew[18], skew_prior[18] * 0.3, 3)


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_mean_variance_correlation_skew_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AMD == 0.003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        variance_views=[
            "AAPL == 0.0005",
            "AMD == 0.003",
        ],
        correlation_views=[
            "(AAPL,AMD) == 0.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.10",
        ],
        skew_views=[
            "AAPL == -0.1",
            "BAC >= 2.0",
            "WMT <= -0.3",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    mean = sm.mean(x, sw)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    corr = sm.correlation(x, sw)
    skew = sm.skew(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.215806, 3)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 5)
    np.testing.assert_almost_equal(variance[0], 0.0005)
    np.testing.assert_almost_equal(variance[1], 0.003, 5)
    np.testing.assert_almost_equal(corr[0, 1], 0.5, 4)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 4)
    np.testing.assert_almost_equal(corr[18, 19], 0.1, 3)
    np.testing.assert_almost_equal(skew[0], -0.1, 4)
    np.testing.assert_almost_equal(skew[2], 2.0, 3)
    assert skew[18] < -0.3


def test_cvar_skew_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        skew_views=[
            "AAPL == -0.1",
            "BAC >= 2.0",
            "WMT <= -0.3",
        ],
        cvar_views=["AAPL == 0.07"],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    skew = sm.skew(x, sw)
    cvar = sm.cvar(x, sample_weight=sw)
    # np.testing.assert_almost_equal(model.relative_entropy_, 0.093231, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(skew[0], -0.1, 2)
    np.testing.assert_almost_equal(skew[2], 2.0, 2)
    np.testing.assert_almost_equal(skew[18], -0.3, 2)
    np.testing.assert_almost_equal(cvar[0], 0.07, 4)


def test_kurtosis_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        kurtosis_views=[
            "AAPL == 9.0",
            "BAC >= 25",
            "WMT <= 10",
            "2.5 * BBY == 1.4*CVX + 4*GE",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    kurtosis = sm.kurtosis(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.026512, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1)
    np.testing.assert_almost_equal(kurtosis[0], 9.0, 3)
    np.testing.assert_almost_equal(kurtosis[2], 25, 4)
    np.testing.assert_almost_equal(kurtosis[18], 10, 3)
    np.testing.assert_almost_equal(
        2.5 * kurtosis[3] - (1.4 * kurtosis[4] + 4 * kurtosis[5]), 0, 2
    )


def test_kurtosis_views_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        kurtosis_views=[
            "AAPL == prior(AAPL)*1.5",
            "BAC >= 25",
            "WMT <= prior(WMT)*0.3",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    kurtosis_prior = sm.kurtosis(x)
    kurtosis = sm.kurtosis(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.046041, 3)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 7)
    np.testing.assert_almost_equal(kurtosis[0], kurtosis_prior[0] * 1.5, 2)
    # Check the requested inequalities; allow 0.1% error at the BAC bound.
    assert kurtosis[2] >= 25.0 * (1 - 1e-3)
    assert kurtosis[18] <= kurtosis_prior[18] * 0.3 + 1.5e-2


def test_mean_variance_correlation_kurtosis_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "AMD == 0.003",
            "1.5 * BBY == 2*CVX + 3*GE",
        ],
        variance_views=[
            "AAPL == 0.0005",
            "AMD == 0.003",
        ],
        correlation_views=[
            "(AAPL,AMD) == 0.5",
            "(AMD, BAC) >= 0.6",
            "(WMT, XOM) <= 0.10",
        ],
        kurtosis_views=[
            "AAPL == 9.0",
            "BAC >= 25",
            "WMT <= 10",
        ],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    mean = sm.mean(x, sw)
    variance = sm.variance(x, sample_weight=sw, biased=True)
    corr = sm.correlation(x, sw)
    kurtosis = sm.kurtosis(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.274519, 2)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[1], 0.003, 5)
    np.testing.assert_almost_equal(1.5 * mean[3] - (2 * mean[4] + 3 * mean[5]), 0, 4)
    np.testing.assert_almost_equal(variance[0], 0.0005, 4)
    np.testing.assert_almost_equal(variance[1], 0.003, 4)
    np.testing.assert_almost_equal(corr[0, 1], 0.5, 4)
    np.testing.assert_almost_equal(corr[1, 2], 0.6, 2)
    np.testing.assert_almost_equal(corr[18, 19], 0.1, 3)
    np.testing.assert_almost_equal(kurtosis[0], 9.0, 3)
    np.testing.assert_almost_equal(kurtosis[2], 25, 2)
    np.testing.assert_almost_equal(kurtosis[18], 10, 2)


def test_cvar_kurtosis_views(X, solver):
    model = EntropyPooling(
        solver=solver,
        kurtosis_views=[
            "AAPL == 9.0",
            "BAC >= 25",
            "WMT <= 10",
        ],
        cvar_views=["AAPL == 0.05"],
    )
    model.fit(X)

    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    kurtosis = sm.kurtosis(x, sw)
    cvar = sm.cvar(x, sample_weight=sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.027908, 3)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(kurtosis[0], 9.0, 1)
    np.testing.assert_almost_equal(kurtosis[2], 25, 1)
    np.testing.assert_almost_equal(kurtosis[18], 10, 1)
    np.testing.assert_almost_equal(cvar[0], 0.05, 5)


def test_view_on_groups(X, groups_dict, solver):
    model = EntropyPooling(
        solver=solver,
        mean_views=[
            "Equity >= 0.004",
            "Europe == 0.005",
            "Bond <= 0.5 * Equity",
        ],
        groups=groups_dict,
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = np.array(X)
    mean = sm.mean(x, sw)
    np.testing.assert_almost_equal(model.relative_entropy_, 0.005711, 5)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    assert mean[:3].sum() >= 0.004
    np.testing.assert_almost_equal(mean[2:10].sum(), 0.005)
    np.testing.assert_almost_equal(mean[6:].sum(), 0.5 * mean[:3].sum())


def test_extract_prior_assets(views):
    prior_assets = _extract_prior_assets(
        views=views,
        assets=[
            "AAPL",
            "ABL",
            "XXL",
            "A_1",
            "A B",
            "A 2",
            "A3",
            "BA/ LN Equity",
            "Dummy",
        ],
    )
    assert prior_assets == {"XXL", "A_1", "ABL", "AAPL", "A 2", "A B", "BA/ LN Equity"}


def test_replace_prior_views(views):
    res = _replace_prior_views(
        views=views,
        prior_values={
            "XXL": 2,
            "A_1": 1.5,
            "ABL": 152.5515,
            "AAPL": -5,
            "A 2": 0,
            "A B": 0.8,
            "BA/ LN Equity": 50,
        },
    )

    assert res == [
        "AAPL>= -16.25",
        "AAPL >=495.792375",
        "AAPL >= 7",
        "AAPL >=5.25",
        "AAPL ==2.8000000000000003",
        "AAPL <=   0 ",
        "AAPL >=   A3 ",
        "BA/ LN Equity ==   50",
    ]


def test_replace_prior_views_error(views):
    with pytest.raises(ValueError, match="Unresolved 'prior' expression"):
        _ = _replace_prior_views(
            views=views,
            prior_values={
                "XXL": 2,
            },
        )


@pytest.mark.parametrize(
    "view,expected",
    [
        (
            "(AAPL,A_1) >= 0.8",
            {
                "assets": ("AAPL", "A_1"),
                "operator": operator.ge,
                "expression": {"constant": 0.8},
            },
        ),
        (
            "(A 2,BA/ LN Equity) < 0.3",
            {
                "assets": ("A 2", "BA/ LN Equity"),
                "operator": operator.lt,
                "expression": {"constant": 0.3},
            },
        ),
        (
            "(AAPL,A 2) == 0.5",
            {
                "assets": ("AAPL", "A 2"),
                "operator": operator.eq,
                "expression": {"constant": 0.5},
            },
        ),
        (
            "(A_1, ABL) >= prior(A 2,BA/ LN Equity) * 2.5 + 1.0",
            {
                "assets": ("A_1", "ABL"),
                "operator": operator.ge,
                "expression": {
                    "prior_assets": ("A 2", "BA/ LN Equity"),
                    "multiplier": 2.5,
                    "constant": 1.0,
                },
            },
        ),
        (
            "(AAPL, BA/ LN Equity) >= 0.5 * prior(AAPL,A 2)",
            {
                "assets": ("AAPL", "BA/ LN Equity"),
                "operator": operator.ge,
                "expression": {
                    "prior_assets": ("AAPL", "A 2"),
                    "multiplier": 0.5,
                    "constant": 0.0,
                },
            },
        ),
        (
            "(a1,a2)>=2*prior(a1,a2)",
            {
                "assets": ("a1", "a2"),
                "operator": operator.ge,
                "expression": {
                    "prior_assets": ("a1", "a2"),
                    "multiplier": 2.0,
                    "constant": 0.0,
                },
            },
        ),
        (
            "(  a1  ,   a2  )   >=   2   *  prior(  a1   , a2  ) * 4 +   5",
            {
                "assets": ("a1", "a2"),
                "operator": operator.ge,
                "expression": {
                    "prior_assets": ("a1", "a2"),
                    "multiplier": 8.0,
                    "constant": 5.0,
                },
            },
        ),
    ],
)
def test_parse_correlation_view(view, expected):
    parsed_view = _parse_correlation_view(
        view,
        assets=[
            "AAPL",
            "ABL",
            "XXL",
            "A_1",
            "A B",
            "A 2",
            "A3",
            "BA/ LN Equity",
            "a1",
            "a2",
            "Dummy",
        ],
    )
    assert parsed_view == expected


def test_parse_correlation_view_error():
    with pytest.raises(ValueError, match="Invalid correlation view format"):
        _parse_correlation_view("(AAPL,A_1) >= 0.8", assets=["AAPL"])

    with pytest.raises(ValueError, match="Could not convert constant 'a'"):
        _parse_correlation_view("(AAPL,A_1) >= a", assets=["AAPL", "A_1"])

    with pytest.raises(ValueError, match="Invalid post-multiplier 'a'"):
        _parse_correlation_view(
            "(A_1, ABL) >=  prior(A_1, ABL) * a ", assets=["A_1", "ABL"]
        )


def test_synthetic_data_prior(X, solver):
    model = EntropyPooling(
        solver=solver,
        prior_estimator=SyntheticData(
            n_samples=1000,
            distribution_estimator=VineCopula(
                log_transform=True,
                marginal_candidates=[Gaussian()],
                copula_candidates=[GaussianCopula()],
            ),
        ),
        mean_views=["AMD == 0.003"],
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    x = model.return_distribution_.returns
    mean = sm.mean(x, sw)
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(mean[1], 0.003)


def test_factor_entropy_pooling(X, factors, solver):
    X = X.iloc[-300:]
    factors = factors.loc[X.index]
    ref = TimeSeriesFactorModel()
    ref.fit(X, factors=factors)

    model = TimeSeriesFactorModel(
        factor_prior_estimator=EntropyPooling(
            solver=solver,
            mean_views=["QUAL == 0.0005"],
        ),
    )
    model.fit(X, factors=factors)

    sw = model.factor_prior_estimator_.return_distribution_.sample_weight
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(sm.mean(factors["QUAL"], sample_weight=sw), 0.0005)
    np.testing.assert_almost_equal(model.return_distribution_.sample_weight, sw)

    assert model.return_distribution_.mu.sum() > ref.return_distribution_.mu.sum()


def test_factor_synthetic_data_entropy_pooling(X, factors, solver):
    X = X.iloc[-300:]
    factors = factors.loc[X.index]
    factor_synth = SyntheticData(
        n_samples=1000,
        distribution_estimator=VineCopula(
            log_transform=True,
            marginal_candidates=[Gaussian()],
            copula_candidates=[GaussianCopula()],
        ),
    )
    factor_view = EntropyPooling(
        solver=solver,
        prior_estimator=factor_synth,
        mean_views=["QUAL == 0.0005"],
    )
    model = TimeSeriesFactorModel(factor_prior_estimator=factor_view)
    model.fit(X, factors=factors)

    sw = model.factor_prior_estimator_.return_distribution_.sample_weight
    ret = model.factor_prior_estimator_.return_distribution_.returns
    assert np.all(sw >= 0)
    assert len(sw) == 1000
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)
    np.testing.assert_almost_equal(sm.mean(ret, sample_weight=sw)[1], 0.0005)
    np.testing.assert_almost_equal(model.return_distribution_.sample_weight, sw)


def test_entropy_pooling_with_array(X, solver):
    model = EntropyPooling(solver=solver, mean_views=["x2 == 0.0005"])
    model.fit(np.array(X))
    sw = model.return_distribution_.sample_weight
    mean = sm.mean(np.array(X), sw)
    np.testing.assert_almost_equal(mean[2], 0.0005, 5)


def test_view_error(X, solver):
    model = EntropyPooling(solver=solver, mean_views="AAPL == 0.0005")
    with pytest.raises(ValueError, match="mean_views must be a list of strings"):
        model.fit(X)


def test_value_at_risk_view_error(X, solver):
    model = EntropyPooling(solver=solver, value_at_risk_views=["AAPL == 2 * AMD"])
    with pytest.raises(ValueError, match="You cannot mix multiple assets"):
        model.fit(X)

    for view in ["AAPL >= -0.5", "AAPL == -0.5", "AAPL <= -0.5"]:
        model = EntropyPooling(solver=solver, value_at_risk_views=[view])
        with pytest.raises(ValueError, match="views must be non-negative"):
            model.fit(X)

    model = EntropyPooling(solver=solver, value_at_risk_views=["AAPL >= 0.9"])
    with pytest.raises(
        ValueError, match=r"The Value-at-Risk view of 90.000% is excessively extreme"
    ):
        model.fit(X)


@pytest.mark.parametrize("view", ["(AAPL,AMD) == 1.5", "(AAPL,AMD) == -1.5"])
def test_correlation_view_error(X, solver, view):
    model = EntropyPooling(solver=solver, correlation_views=[view])
    with pytest.raises(
        ValueError, match=r"Correlation views must be between -1 and 1."
    ):
        model.fit(X)


def test_cvar_view_error(X, solver):
    model = EntropyPooling(solver=solver, cvar_views=["AAPL >= 0.05"])
    with pytest.raises(ValueError, match="CVaR view inequalities are not supported"):
        model.fit(X)

    model = EntropyPooling(solver=solver, cvar_views=["AAPL == 2 * AMD"])
    with pytest.raises(
        ValueError, match="You cannot mix multiple assets in a single CVaR view"
    ):
        model.fit(X)

    model = EntropyPooling(solver=solver, cvar_views=["AAPL == -0.05"])
    with pytest.raises(ValueError, match="CVaR view must be strictly positive"):
        model.fit(X)

    model = EntropyPooling(solver=solver, cvar_views=["AAPL == 0.05", "AAPL == 0.06"])
    with pytest.raises(ValueError, match="Only one CVaR view per asset"):
        model.fit(X)

    model = EntropyPooling(solver=solver, cvar_views=["AAPL == 0.9"])
    with pytest.raises(
        ValueError,
        match=r"The CVaR views of 90.00% is excessively extreme and cannot exceed 12.87% which is the worst realization",
    ):
        model.fit(X)


def test_prior_error(X, solver):
    model = EntropyPooling(solver=solver, mean_views=["AAPL >= prior(dummy)"])
    with pytest.raises(GroupNotFoundError, match="Wrong pattern encountered"):
        model.fit(X)

    model = EntropyPooling(solver=solver, mean_views=["AAPL >= priorr(AAPL)"])
    with pytest.raises(GroupNotFoundError, match="Wrong pattern encountered"):
        model.fit(X)


def test_single_view(X):
    model = EntropyPooling(mean_views=["AMD <= BAC"])
    model.fit(X)


def test_complex_views(X):
    X = X[["AMD", "BAC", "GE", "JNJ", "JPM", "LLY", "PG"]]
    groups = {
        "AMD": ["Technology", "Growth"],
        "BAC": ["Financials", "Value"],
        "GE": ["Industrials", "Value"],
        "JNJ": ["Healthcare", "Defensive"],
        "JPM": ["Financials", "Income"],
        "LLY": ["Healthcare", "Defensive"],
        "PG": ["Consumer", "Defensive"],
    }

    entropy_pooling = EntropyPooling(
        mean_views=[
            "JPM == -0.002",
            "PG >= LLY",
            "BAC >= prior(BAC) * 1.2",
            "Financials == 2 * Growth",
        ],
        variance_views=[
            "BAC == prior(BAC) * 4",
        ],
        correlation_views=[
            "(BAC,JPM) == 0.80",
            "(BAC,JNJ) <= prior(BAC,JNJ) * 0.5",
        ],
        skew_views=[
            "BAC == -0.05",
        ],
        cvar_views=[
            "GE == 0.07",
        ],
        cvar_beta=0.90,
        groups=groups,
    )
    entropy_pooling.fit(X)
    np.testing.assert_almost_equal(entropy_pooling.relative_entropy_, 0.674364, 4)


def test_small_prior():
    model = EntropyPooling(mean_views=["x0 == prior(x0)"])
    evil_float = 1e-5
    X = np.array([[evil_float, 0.0], [0.0, evil_float], [0.0, 1.0]])
    model.fit(X)


def test_single_asset(X, solver):
    X = X[["AAPL"]]
    model = EntropyPooling(solver=solver, mean_views=["AAPL == 0.0015"])
    model.fit(X)
    return_distribution = model.return_distribution_
    sw = return_distribution.sample_weight
    returns = X.to_numpy()[:, 0]
    mean = sw @ returns
    expected_variance = sw @ (returns - mean) ** 2 / (1 - sw @ sw)

    assert return_distribution.covariance.shape == (1, 1)
    np.testing.assert_almost_equal(return_distribution.mu, [0.0015], 5)
    np.testing.assert_almost_equal(
        return_distribution.covariance, [[expected_variance]]
    )


def test_get_metadata_routing():
    router = EntropyPooling(prior_estimator=EmpiricalPrior()).get_metadata_routing()
    assert isinstance(router, skm.MetadataRouter)


def test_add_constraint_ignores_empty_constraints():
    model = EntropyPooling()
    model._constraints = {"equality": None}
    model._add_constraint(a=np.empty((5, 0)), b=np.empty(0), name="equality")
    assert model._constraints["equality"] is None


def test_add_variance_views_without_views_is_noop():
    model = EntropyPooling()
    assert model._add_variance_views(mean=np.zeros(2)) is None


@pytest.mark.parametrize("n_views", [1, 2])
@pytest.mark.parametrize("ratio", [0.7, 1.2])
@pytest.mark.parametrize("scale", [1.0, 1e-1, 1e-2, 1e-3])
def test_cvar_views_low_volatility(X, n_views, ratio, scale):
    """CVaR views hold whatever the scale of the returns."""
    x = X.iloc[:, :n_views] * scale
    target = sm.cvar(np.asarray(x)) * ratio
    model = EntropyPooling(
        cvar_views=[
            f"{asset} == {float(view)}"
            for asset, view in zip(x.columns, target, strict=True)
        ]
    )
    model.fit(x)
    cvar = sm.cvar(
        np.asarray(x), sample_weight=model.return_distribution_.sample_weight
    )
    np.testing.assert_allclose(cvar, target, rtol=1e-3)


def test_cvar_view_value_at_risk_below_zero(X):
    """A CVaR view holds when its VaR is a gain."""
    x = np.asarray(X[["AAPL"]])
    target = sm.cvar(x, beta=0.3)[0] * 0.8
    model = EntropyPooling(cvar_views=[f"AAPL == {float(target)}"], cvar_beta=0.3)
    model.fit(X[["AAPL"]])
    sample_weight = model.return_distribution_.sample_weight
    assert sm.value_at_risk(x, beta=0.3, sample_weight=sample_weight)[0] < 0
    np.testing.assert_allclose(
        sm.cvar(x, beta=0.3, sample_weight=sample_weight)[0], target, rtol=1e-3
    )


@pytest.mark.parametrize("ratio", [0.8, 1.1, 1.5])
def test_cvar_view_with_jumps(solver, ratio):
    """A CVaR view holds when no loss lies between the usual returns and the jumps."""
    rng = np.random.default_rng(4)
    x = np.where(
        rng.random(1000) < 0.04,
        -rng.uniform(0.04, 0.06, 1000),
        rng.normal(0.0005, 0.002, 1000),
    )
    target = sm.cvar(x) * ratio
    model = EntropyPooling(solver=solver, cvar_views=[f"A == {float(target)}"])
    model.fit(pd.DataFrame({"A": x}))
    cvar = sm.cvar(x, sample_weight=model.return_distribution_.sample_weight)
    np.testing.assert_allclose(cvar, target, rtol=1e-3)


def test_cvar_root_finding_failure(X, monkeypatch):
    def failing_root_scalar(*args, **kwargs):
        return types.SimpleNamespace(converged=False, root=np.nan)

    monkeypatch.setattr(
        ep_module,
        "sco",
        types.SimpleNamespace(minimize=sco.minimize, root_scalar=failing_root_scalar),
    )
    model = EntropyPooling(cvar_views=["AAPL == 0.05"])
    with pytest.raises(RuntimeError, match="Failed to solve the CVaR view problem"):
        model.fit(X)


def test_multi_cvar_minimize_failure(X, monkeypatch):
    def failing_powell(*args, **kwargs):
        if kwargs.get("method") == "Powell":
            return sco.OptimizeResult(success=False, x=kwargs["x0"])
        return sco.minimize(*args, **kwargs)

    monkeypatch.setattr(
        ep_module,
        "sco",
        types.SimpleNamespace(minimize=failing_powell, root_scalar=sco.root_scalar),
    )
    model = EntropyPooling(cvar_views=["AAPL == 0.05", "AMD == 0.06"])
    with pytest.raises(ValueError, match="Failed to solve the multi-CVaR view problem"):
        model.fit(X)


def test_conflicting_views_dual_solver_error(X):
    model = EntropyPooling(solver="TNC", mean_views=["AAPL == 0.01", "AAPL == 0.02"])
    with pytest.raises(SolverError, match="Dual problem with Solver 'TNC' failed"):
        model.fit(X)


def test_conflicting_views_primal_solver_error(X):
    model = EntropyPooling(
        solver="CLARABEL", mean_views=["AAPL == 0.01", "AAPL == 0.02"]
    )
    with pytest.raises(
        SolverError, match="Primal problem with Solver 'CLARABEL' failed"
    ):
        model.fit(X)


def test_tnc_default_and_custom_scale_offset(X, monkeypatch):
    """TNC uses unit scale with explicit zero offset by default and guards caller scale."""
    views = ["(RRC, WMT) == -0.1"]
    captured = {}

    def spy_minimize(*args, **kwargs):
        if kwargs.get("method") == "TNC":
            captured["x0"] = kwargs["x0"]
            captured["options"] = dict(kwargs["options"])
        return sco.minimize(*args, **kwargs)

    monkeypatch.setattr(
        ep_module,
        "sco",
        types.SimpleNamespace(minimize=spy_minimize, root_scalar=sco.root_scalar),
    )

    # Default solver_params: unit scale and explicit zero offset matching x0 shape.
    EntropyPooling(solver="TNC", correlation_views=views).fit(X)
    x0 = captured["x0"]
    np.testing.assert_array_equal(captured["options"]["scale"], np.ones_like(x0))
    np.testing.assert_array_equal(captured["options"]["offset"], np.zeros_like(x0))

    # Caller supplies scale without offset: zero offset is populated on a copy.
    custom_scale = np.linspace(0.5, 1.5, x0.size)
    params_no_offset = {
        "maxfun": 5000,
        "ftol": 1e-11,
        "xtol": 1e-8,
        "gtol": 1e-8,
        "stepmx": 1,
        "scale": custom_scale,
    }
    EntropyPooling(
        solver="TNC", correlation_views=views, solver_params=params_no_offset
    ).fit(X)
    np.testing.assert_array_equal(captured["options"]["scale"], custom_scale)
    np.testing.assert_array_equal(captured["options"]["offset"], np.zeros_like(x0))
    assert "offset" not in params_no_offset

    # Caller supplies scale with offset=None: zero offset is populated on a copy.
    params_none_offset = {**params_no_offset, "offset": None}
    EntropyPooling(
        solver="TNC", correlation_views=views, solver_params=params_none_offset
    ).fit(X)
    np.testing.assert_array_equal(captured["options"]["offset"], np.zeros_like(x0))
    assert params_none_offset["offset"] is None

    # Caller supplies both scale and offset: caller offset is honored unchanged.
    custom_offset = np.full_like(x0, 0.1)
    params_custom_offset = {**params_no_offset, "offset": custom_offset}
    EntropyPooling(
        solver="TNC", correlation_views=views, solver_params=params_custom_offset
    ).fit(X)
    np.testing.assert_array_equal(captured["options"]["offset"], custom_offset)

    # Caller supplies options without scale: replacement semantics are preserved.
    # Use a mean view (no fixed_equality bounds) so this does not exercise the
    # unscaled fixed_equality path.
    params_without_scale = {
        "maxfun": 5000,
        "ftol": 1e-11,
        "xtol": 1e-8,
        "gtol": 1e-8,
        "stepmx": 1,
    }
    EntropyPooling(
        solver="TNC",
        mean_views=["AAPL == 0.001"],
        solver_params=params_without_scale,
    ).fit(X)
    assert "scale" not in captured["options"]
    assert "offset" not in captured["options"]


def test_tnc_fixed_equality_views_match_clarabel(X):
    """TNC with unit scale matches CLARABEL on correlation and variance views."""
    # This rounding-level perturbation reproduced the TNC line-search failure in #534.
    noise = np.random.default_rng(13).standard_normal(X.shape)
    perturbed = X * (1 + 1e-14 * noise)
    corr_views = ["(RRC, WMT) == -0.1"]
    tnc_corr = EntropyPooling(solver="TNC", correlation_views=corr_views).fit(perturbed)
    clarabel_corr = EntropyPooling(solver="CLARABEL", correlation_views=corr_views).fit(
        perturbed
    )
    corr = sm.correlation(
        perturbed.to_numpy(), tnc_corr.return_distribution_.sample_weight
    )
    rrc, wmt = X.columns.get_indexer(["RRC", "WMT"])
    np.testing.assert_almost_equal(corr[rrc, wmt], -0.1, 5)
    np.testing.assert_allclose(
        tnc_corr.relative_entropy_, clarabel_corr.relative_entropy_, rtol=0, atol=5e-6
    )

    # Variance views with fixed mean equality constraints.
    x = X.to_numpy()
    var_views = ["AAPL == prior(AAPL) * 2", "AMD <= prior(AMD) * 0.8"]
    tnc_var = EntropyPooling(solver="TNC", variance_views=var_views).fit(X)
    clarabel_var = EntropyPooling(solver="CLARABEL", variance_views=var_views).fit(X)
    prior_var = sm.variance(x)
    post_var = sm.variance(
        x, sample_weight=tnc_var.return_distribution_.sample_weight, biased=True
    )
    np.testing.assert_almost_equal(post_var[0], prior_var[0] * 2, 6)
    assert post_var[1] <= prior_var[1] * 0.8 + 1e-6
    np.testing.assert_allclose(
        tnc_var.relative_entropy_, clarabel_var.relative_entropy_, rtol=0, atol=5e-6
    )


def test_parse_correlation_view_prior_expression_errors():
    assets = ["AAPL", "AMD"]
    with pytest.raises(ValueError, match="Invalid prior expression format"):
        _parse_correlation_view("(AAPL, AMD) == prior(AAPL, XXX)", assets=assets)

    with pytest.raises(ValueError, match="Invalid pre-multiplier 'a'"):
        _parse_correlation_view("(AAPL, AMD) == a * prior(AAPL, AMD)", assets=assets)

    with pytest.raises(ValueError, match="Invalid constant 'b'"):
        _parse_correlation_view("(AAPL, AMD) == prior(AAPL, AMD) + b", assets=assets)
