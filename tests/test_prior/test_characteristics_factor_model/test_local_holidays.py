"""Tests for CharacteristicsFactorModel when a whole country is closed on a date.

On a local holiday, the assets of one country have no return while the other
countries trade. With a zero-sum constraint on the country family, the expected
factor returns on that date are the solution of the constrained least squares
problem where the closed country has a zero return and the cap-weighted sum of the
other country returns is zero. All other dates are unaffected.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import null_space
from sklearn.linear_model import HuberRegressor, LinearRegression

from skfolio.alpha import FixedWeightedAlpha
from skfolio.containers import FieldCategorical
from skfolio.descriptor import Passthrough
from skfolio.factor_exposure import (
    FixedWeightedFactor,
    GlobalFactor,
    OneHotCategoricalFactors,
)
from skfolio.linear_model import CSLinearRegressorWrapper
from skfolio.prior import CharacteristicsFactorModel

from .conftest import make_panel, passthrough_factor

N_OBS = 120
HOLIDAY = 60
COUNTRIES = np.array(["DE", "JP", "SG", "US"])
INDUSTRIES = np.array(["banks", "energy", "ports"])


def _make_panel(closed=(), dates=HOLIDAY):
    """Build a four-country panel without returns for the `closed` countries."""
    rng = np.random.default_rng(0)
    first_country = np.repeat(np.arange(4), [12, 10, 4, 14])
    n_assets = first_country.size
    size = (N_OBS, n_assets)
    country = np.tile(first_country, (N_OBS, 1))
    # On the holiday, the regression still uses the previous country of this US asset
    country[HOLIDAY:, -1] = 2
    # Assets in DE and US are banks or energy, assets in JP and SG are banks or ports
    industry = np.arange(n_assets) % 2 * np.where(np.isin(first_country, [1, 2]), 2, 1)

    market_cap = np.exp(
        rng.normal(size=n_assets) + rng.normal(scale=0.02, size=size).cumsum(axis=0)
    )
    returns = (
        rng.normal(scale=0.01, size=(N_OBS, 1))
        + rng.normal(scale=0.01, size=(N_OBS, 4))[:, first_country]
        + rng.normal(scale=0.02, size=size)
    )
    returns[dates, np.isin(COUNTRIES[first_country], closed)] = np.nan
    beta = rng.uniform(0.5, 1.5, size=size)
    score = rng.normal(size=size)

    panel, _ = make_panel(
        returns,
        market_cap=market_cap,
        extra_fields={
            "country": FieldCategorical(country, COUNTRIES),
            "industry": FieldCategorical(np.tile(industry, (N_OBS, 1)), INDUSTRIES),
            "beta": beta,
            "score": score,
            "small_score": 1e-8 * score,
        },
    )
    return panel


def _make_model(market=None, style=None, industry=False, dropped=None, **params):
    """Build a model with market, constrained country and style factors."""
    factors = [
        ("market", market or GlobalFactor()),
        ("country", OneHotCategoricalFactors("country", family="country")),
        ("style", style or passthrough_factor("score")),
    ]
    constrained_families = [("country", dropped)]
    if industry:
        factors.append(
            ("industry", OneHotCategoricalFactors("industry", family="industry"))
        )
        constrained_families.append(("industry", None))
    return CharacteristicsFactorModel(
        factors=factors,
        constrained_families=constrained_families,
        min_regression_assets=4,
        **params,
    )


def _constrained_fit(
    factor_model, exposures, y, weights, market_cap, closed, regressor=None
):
    """Fit the full-basis coefficients in the null space of the constraints."""
    is_closed = np.isin(factor_model.factor_names, closed)
    constraints = [*np.eye(is_closed.size)[is_closed]]
    for family in ("country", "industry"):
        in_family = factor_model.factor_families == family
        if in_family.any():
            constraints.append(
                np.where(in_family & ~is_closed, market_cap @ exposures, 0.0)
            )
    free = null_space(constraints)

    used = weights > 0
    regressor = regressor or LinearRegression(fit_intercept=False)
    regressor.fit(exposures[used] @ free, y[used], sample_weight=weights[used])
    return free @ regressor.coef_


def _solve_holiday(factor_model, panel, closed, regressor=None):
    """Return the position of the holiday and its expected factor returns."""
    t = np.flatnonzero(factor_model.observations == HOLIDAY)[0]
    expected = _constrained_fit(
        factor_model,
        exposures=factor_model.exposures[t - 1],
        y=panel["returns"][HOLIDAY],
        weights=factor_model.regression_weights[t],
        market_cap=panel["market_cap"][HOLIDAY - 1],
        closed=closed,
        regressor=regressor,
    )
    return t, expected


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"market": passthrough_factor("beta", family="market")},
        {"inv_idio_variance_weight_shrinkage": 0.5},
    ],
    ids=["global_factor", "beta_factor", "inverse_variance_weights"],
)
@pytest.mark.parametrize(
    "closed", [["SG"], ["US"], ["JP", "US"], ["DE", "JP", "US"]], ids="-".join
)
def test_closed_countries_have_zero_factor_return(closed, params):
    panel = _make_panel(closed)

    model = _make_model(dropped="US", **params).fit(None, characteristics=panel)

    fm = model.factor_model_
    t, expected = _solve_holiday(fm, panel, closed)
    np.testing.assert_allclose(fm.factor_returns[t], expected, atol=1e-14)
    np.testing.assert_array_equal(
        model.cs_regressor_.n_valid_assets_, np.sum(fm.regression_weights > 0, axis=1)
    )


def test_holiday_that_empties_two_constrained_families():
    # Closing JP and SG also leaves the industry "ports" without assets
    panel = _make_panel(["JP", "SG"])

    model = _make_model(industry=True).fit(None, characteristics=panel)

    fm = model.factor_model_
    t, expected = _solve_holiday(fm, panel, ["JP", "SG", "ports"])
    np.testing.assert_allclose(fm.factor_returns[t], expected, atol=1e-14)


@pytest.mark.parametrize("closed", ["SG", "US"])
def test_robust_regressor_on_a_holiday(closed):
    panel = _make_panel([closed])
    regressor = HuberRegressor(fit_intercept=False, alpha=0, tol=1e-10, max_iter=1000)

    model = _make_model(dropped="US", cs_regressor=CSLinearRegressorWrapper(regressor))
    model.fit(None, characteristics=panel)

    fm = model.factor_model_
    t, expected = _solve_holiday(fm, panel, [closed], regressor)
    np.testing.assert_allclose(fm.factor_returns[t], expected, atol=1e-6)


def test_country_without_regression_weight_has_zero_factor_return():
    # The SG assets trade for the first time on the holiday. They have no variance
    # estimate yet, so the second pass gives them a zero weight.
    panel = _make_panel(["SG"], dates=slice(HOLIDAY))

    model = _make_model(dropped="US", inv_idio_variance_weight_shrinkage=1)
    model.fit(None, characteristics=panel)

    fm = model.factor_model_
    t, expected = _solve_holiday(fm, panel, ["SG"])
    np.testing.assert_allclose(fm.factor_returns[t], expected, atol=1e-14)


@pytest.mark.parametrize("closed", ["SG", "US"])
def test_holiday_only_changes_factor_returns_on_that_date(closed):
    # This market factor is standardized with the benchmark weights, so its exposures
    # would show a change in the weights
    params = {
        "market": FixedWeightedFactor(
            descriptors=[("beta", Passthrough("beta"))], family="market"
        ),
        "dropped": "US",
    }
    expected = _make_model(**params).fit(None, characteristics=_make_panel())

    model = _make_model(**params).fit(None, characteristics=_make_panel([closed]))

    fm, expected_fm = model.factor_model_, expected.factor_model_
    np.testing.assert_allclose(fm.exposures, expected_fm.exposures, atol=1e-14)
    other_dates = fm.observations != HOLIDAY
    np.testing.assert_allclose(
        fm.factor_returns[other_dates],
        expected_fm.factor_returns[other_dates],
        atol=1e-14,
    )


def test_exposure_scale_does_not_matter_on_a_holiday():
    panel = _make_panel(["SG"])
    expected = _make_model(dropped="US").fit(None, characteristics=panel)

    model = _make_model(dropped="US", style=passthrough_factor("small_score"))
    model.fit(None, characteristics=panel)

    factor_returns = model.factor_model_.factor_returns.copy()
    factor_returns[:, -1] *= 1e-8
    np.testing.assert_allclose(
        factor_returns, expected.factor_model_.factor_returns, atol=1e-14
    )


def test_alpha_projection_on_a_holiday():
    panel = _make_panel(["US"], dates=-1)
    model = _make_model(
        dropped="US",
        alpha_estimator=FixedWeightedAlpha(
            descriptors=[("beta", Passthrough("beta"))], forecast_scale=1e-3
        ),
        spanned_alpha_shrinkage=0,
    )

    model.fit(None, characteristics=panel)

    fm = model.factor_model_
    alpha = model.alpha_estimator_.alpha_
    expected = _constrained_fit(
        fm,
        exposures=fm.exposures[-1],
        y=alpha,
        weights=fm.regression_weights[-1],
        market_cap=panel["market_cap"][-1],
        closed=["US"],
    )
    np.testing.assert_allclose(fm.factor_mu, expected, atol=1e-14)
    np.testing.assert_allclose(
        fm.idio_mu, alpha - fm.exposures[-1] @ expected, atol=1e-14
    )


@pytest.mark.parametrize("closed", ["SG", "US"])
@pytest.mark.parametrize("split", [HOLIDAY, HOLIDAY + 1])
def test_partial_fit_with_a_holiday_at_the_batch_boundary(split, closed):
    panel = _make_panel([closed])
    expected = _make_model(dropped="US").fit(None, characteristics=panel)

    model = _make_model(dropped="US")
    model.partial_fit(None, characteristics=panel[:split])
    model.partial_fit(None, characteristics=panel[split:])

    np.testing.assert_allclose(
        model.factor_model_.factor_returns,
        expected.factor_model_.factor_returns,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        model.return_distribution_.covariance,
        expected.return_distribution_.covariance,
        atol=1e-14,
    )
