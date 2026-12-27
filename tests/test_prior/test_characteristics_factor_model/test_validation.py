"""Validation and error-handling tests for CharacteristicsFactorModel internals.

Tests in this file verify input validation, name resolution, and error
messages -- they do *not* rely on statistical recovery from a DGP.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from skfolio._constants import (
    _BENCHMARK_WEIGHTS,
    _EXPOSURES,
    _IDIO_RETURNS,
    _IDIO_VARIANCES,
    _REGRESSION_WEIGHTS,
)
from skfolio.containers import Graph, GraphSeries
from skfolio.descriptor import EWMarketBeta
from skfolio.distance import CovarianceDistance, GraphDistance
from skfolio.exceptions import DuplicateGroupsError
from skfolio.factor_exposure import (
    BaseFactorExposure,
    DerivedFactor,
    FixedWeightedFactor,
)
from skfolio.linear_model import CSLinearRegression
from skfolio.moments import BlockDiagonalEWCovariance, EWCovariance
from skfolio.moments.variance import BaseVariance, EWVariance, RegimeAdjustedEWVariance
from skfolio.optimization import HierarchicalRiskParity
from skfolio.prior import CharacteristicsFactorModel, EmpiricalPrior, ReturnDistribution
from skfolio.prior._characteristics_factor_model import (
    _cap_weights_from_mask,
    _neutralize_exposures,
    _validate_covariance_readiness,
)
from skfolio.utils._factor_tools import _resolve_factor_name

from .conftest import make_panel, passthrough_factor


@pytest.mark.parametrize("initially_identifiable", [False, True])
def test_unidentifiable_beta_factor_diagnostics(initially_identifiable):
    returns = np.full((120, 5), 0.01)
    if initially_identifiable:
        returns[:20] = np.random.default_rng(18).normal(0, 0.01, (20, 5))
    panel, X = make_panel(returns)
    factor = FixedWeightedFactor(
        descriptors=[("beta", EWMarketBeta(half_life=0.5, min_periods=3))],
        outlier_transformer="passthrough",
        scoring_transformer="passthrough",
    )
    model = CharacteristicsFactorModel(
        factors=[("market_beta", factor)], min_regression_assets=3
    )
    with pytest.raises(ValueError) as error:
        model.fit(X, characteristics=panel)
    message = str(error.value)
    assert "market_beta" in message
    if initially_identifiable:
        assert "after warmup have fewer than" in message
        assert "top NaN-exposure factors" in message
    else:
        assert "Factors with no finite exposures" in message


@pytest.mark.parametrize(
    "columns",
    [
        [1, 2, 3, 4],
        ["A", "B", "C", 4],
        ["A", "B", "C", None],
        pd.Index(["A", "B", "C", pd.NA], dtype="string"),
    ],
)
def test_invalid_investment_asset_names(columns):
    panel, X = make_panel(np.random.default_rng(3).normal(size=(40, 4)))
    X.columns = columns
    model = CharacteristicsFactorModel(factors=[])
    with pytest.raises((TypeError, ValueError), match="string"):
        model.fit(X, characteristics=panel)


def test_empty_investment_universe():
    panel, X = make_panel(np.random.default_rng(3).normal(size=(40, 4)))
    model = CharacteristicsFactorModel(factors=[])
    with pytest.raises(ValueError):
        model.fit(X.iloc[:, :0], characteristics=panel)


@pytest.mark.parametrize("with_X", [False, True])
def test_coverage_and_investment_names(with_X):
    names = np.array(["101", "102", "103", "104"])
    panel, X = make_panel(
        np.random.default_rng(3).normal(size=(40, 4)), asset_names=names
    )
    X = X.iloc[:, [2, 0]]
    X.columns = pd.Index(X.columns, dtype="string")
    original_columns = X.columns
    model = CharacteristicsFactorModel(factors=[])
    model._validate_data(
        X=X if with_X else None,
        characteristics=panel,
        currency_excess_returns=None,
        first_call=True,
    )
    np.testing.assert_array_equal(model.asset_names_, names)
    np.testing.assert_array_equal(
        model.feature_names_in_, names[[2, 0]] if with_X else names
    )
    assert X.columns is original_columns
    if with_X:
        np.testing.assert_array_equal(model._investment_idx_in_coverage, [2, 0])
        with pytest.raises(ValueError, match="same order"):
            model._validate_data(
                X=X.iloc[:, ::-1],
                characteristics=panel,
                currency_excess_returns=None,
                first_call=False,
            )
        with pytest.warns(UserWarning, match="does not have valid feature names"):
            model._validate_data(
                X=X.set_axis([0, 1], axis=1),
                characteristics=panel,
                currency_excess_returns=None,
                first_call=False,
            )
        np.testing.assert_array_equal(model.feature_names_in_, names[[2, 0]])
    else:
        assert model._investment_idx_in_coverage is None


def test_panel_observation_counts_and_duplicate_targets():
    panel, X = make_panel(np.random.default_rng(3).normal(size=(40, 4)))
    model = CharacteristicsFactorModel(factors=[], exposure_lag=0)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        model.fit(X[:20], characteristics=panel)
    with pytest.raises(ValueError, match="unique"):
        model.fit(X.iloc[:, [0, 0]], characteristics=panel)


@pytest.mark.parametrize("graph_distance", [False, True])
def test_panel_grid_search_routing(graph_distance):
    rng = np.random.default_rng(18)
    beta = np.broadcast_to(np.linspace(0.5, 1.5, 8), (120, 8)).copy()
    returns = beta * rng.normal(0, 0.01, (120, 1)) + rng.normal(0, 0.01, beta.shape)
    panel, X = make_panel(returns, extra_fields={"beta": beta})
    prior = CharacteristicsFactorModel(
        factors=[("beta", passthrough_factor("beta", family="market"))],
        benchmark_mcap_power=0,
        regression_mcap_power=0,
        min_regression_assets=4,
        factor_prior_estimator=EmpiricalPrior(),
        idio_variance_estimator=EWVariance(min_observations=10),
    )
    distance = None
    if graph_distance:
        graph = Graph(np.eye(8), nodes=panel.asset_names)
        graphs = GraphSeries([graph] * len(panel), observations=panel.observations)
        distance = GraphDistance()
    with config_context(enable_metadata_routing=True):
        model = HierarchicalRiskParity(
            prior_estimator=prior, distance_estimator=distance
        )
        search = GridSearchCV(
            model, {}, cv=TimeSeriesSplit(2), refit=False, error_score="raise"
        )
        metadata = {"characteristics": panel}
        if graph_distance:
            metadata["graphs"] = graphs
            with pytest.raises(ValueError, match="same number of observations"):
                model.fit(X, characteristics=panel, graphs=graphs[:20])
        search.fit(X, **metadata)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()


class WeightedEmpiricalPrior(EmpiricalPrior):
    """Empirical prior that exposes deterministic sample weights for tests."""

    def fit(self, X, y=None, **fit_params):
        super().fit(X, y, **fit_params)
        dist = self.return_distribution_
        sample_weight = np.arange(1, dist.returns.shape[0] + 1, dtype=float)
        sample_weight /= sample_weight.sum()
        self.return_distribution_ = ReturnDistribution(
            mu=dist.mu,
            covariance=dist.covariance,
            returns=dist.returns,
            sample_weight=sample_weight,
        )
        return self


@pytest.mark.parametrize("method", ["fit", "partial_fit"])
@pytest.mark.parametrize("alias", [True, "external_mask"])
@pytest.mark.parametrize(
    "name,estimator,key",
    [
        ("idio_variance_estimator", EWVariance, "active_mask"),
        ("idio_variance_estimator", RegimeAdjustedEWVariance, "estimation_mask"),
        ("idio_corr_estimator", EWCovariance, "active_mask"),
    ],
)
def test_external_mask_cannot_override_panel(method, alias, name, estimator, key):
    returns, exposures = _make_beta_data(n_obs=120, n_assets=40)
    panel, X = make_panel(returns, extra_fields={"beta": exposures})
    with config_context(enable_metadata_routing=True):
        child = estimator().set_fit_request(**{key: alias})
        child.set_partial_fit_request(**{key: alias})
        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta"))],
            idio_corr_threshold=None,
            **{name: child},
        )
        if method == "partial_fit":
            model.partial_fit(X.iloc[:60], characteristics=panel[:60])
        metadata = {key if alias is True else alias: getattr(panel, key)[60:]}
        with pytest.raises(ValueError, match=rf"Conflicting parameters.*{key}"):
            getattr(model, method)(X.iloc[60:], characteristics=panel[60:], **metadata)


def test_residual_request_opt_out_preserves_panel_activity():
    returns, exposures = _make_beta_data(n_obs=30)
    active = np.ones(returns.shape, dtype=bool)
    active[-3:, -1] = False
    returns[~active] = np.nan
    exposures[~active] = np.nan
    panel, X = make_panel(
        returns,
        extra_fields={"beta": exposures},
        market_cap=np.where(active, 1.0, np.nan),
        active_mask=active,
    )
    with config_context(enable_metadata_routing=True):
        prior = _make_beta_model(
            idio_variance_estimator=EWVariance(
                half_life=2, min_observations=1
            ).set_partial_fit_request(active_mask=False),
            idio_corr_estimator=BlockDiagonalEWCovariance(
                half_life=2, min_observations=1, corr_threshold=0.1
            )
            .set_fit_request(active_mask=False)
            .set_partial_fit_request(active_mask=False),
        )
        model = HierarchicalRiskParity(
            prior_estimator=prior,
            distance_estimator=CovarianceDistance(
                EWCovariance(half_life=2, min_observations=1)
            ),
            distance_from_prior=False,
        ).fit(X, characteristics=panel, active_mask=active)
    assert model.weights_[-1] == 0
    assert np.isnan(model.prior_estimator_.idio_variance_estimator_.variance_[-1])
    assert np.isnan(model.prior_estimator_.idio_corr_estimator_.covariance_[-1]).all()
    assert np.isnan(
        model.distance_estimator_.covariance_estimator_.covariance_[-1]
    ).all()


class TestParameterValidation:
    """Validation tests for estimator parameters."""

    @pytest.mark.parametrize("max_history", [0, -1, 1.5])
    def test_invalid_max_history_raises(self, max_history):
        returns = np.ones((5, 4)) * 0.01
        exposures = np.ones_like(returns)
        panel, X = make_panel(returns, extra_fields={"beta": exposures})

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            max_history=max_history,
        )

        with pytest.raises(ValueError, match="max_history must be a positive integer"):
            model.fit(X, characteristics=panel)

    @pytest.mark.parametrize(
        ("param", "value", "match"),
        [
            ("benchmark_mcap_power", -1, "benchmark_mcap_power"),
            ("benchmark_mcap_power", True, "benchmark_mcap_power"),
            ("regression_mcap_power", np.nan, "regression_mcap_power"),
            ("regression_mcap_power", "0", "regression_mcap_power"),
            (
                "inv_idio_variance_weight_shrinkage",
                1.5,
                "finite number between 0 and 1",
            ),
            (
                "inv_idio_variance_weight_shrinkage",
                True,
                "finite number between 0 and 1",
            ),
            ("inv_idio_variance_max_weight_ratio", 0, "positive number"),
            ("spanned_alpha_shrinkage", -0.1, "finite number between 0 and 1"),
            ("orthogonal_alpha_confidence", 1.1, "finite number between 0 and 1"),
            ("idio_corr_threshold", 1.1, "finite number between 0 and 1"),
        ],
    )
    def test_invalid_numeric_parameters_raise(self, param, value, match):
        returns = np.ones((5, 4)) * 0.01
        exposures = np.ones_like(returns)
        panel, X = make_panel(returns, extra_fields={"beta": exposures})
        kwargs = {param: value}

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            **kwargs,
        )

        with pytest.raises(ValueError, match=match):
            model.fit(X, characteristics=panel)

    @pytest.mark.parametrize(
        ("param", "value"),
        [
            ("exposure_lag", True),
            ("max_history", True),
            ("min_regression_assets", True),
        ],
    )
    def test_boolean_integer_parameters_raise(self, param, value):
        returns = np.ones((5, 4)) * 0.01
        exposures = np.ones_like(returns)
        panel, X = make_panel(returns, extra_fields={"beta": exposures})

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            **{param: value},
        )

        with pytest.raises(ValueError, match="positive integer"):
            model.fit(X, characteristics=panel)

    def test_missing_derived_factor_source_raises_value_error(self):
        returns = np.ones((5, 4)) * 0.01
        panel, X = make_panel(returns)

        model = CharacteristicsFactorModel(
            factors=[
                (
                    "derived",
                    DerivedFactor(
                        source="missing",
                        func=lambda x: x,
                        family="style",
                    ),
                )
            ],
        )

        with pytest.raises(ValueError, match="must be a defined factor"):
            model.fit(X, characteristics=panel)

    def test_factor_name_family_collision_requires_singleton(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        market = rng.normal(size=(n_obs, n_assets))
        beta = rng.normal(size=(n_obs, n_assets))
        panel, X = make_panel(
            returns,
            extra_fields={
                "market": market,
                "beta": beta,
            },
        )

        model = CharacteristicsFactorModel(
            factors=[
                ("market", passthrough_factor("market", family="style")),
                ("beta", passthrough_factor("beta", family="market")),
            ],
        )

        with pytest.raises(DuplicateGroupsError, match="family contains"):
            model.fit(X, characteristics=panel)

    def test_self_named_singleton_factor_family_allowed(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        market = rng.normal(size=(n_obs, n_assets))
        beta = rng.normal(size=(n_obs, n_assets))
        panel, X = make_panel(
            returns,
            extra_fields={
                "market": market,
                "beta": beta,
            },
        )

        model = CharacteristicsFactorModel(
            factors=[
                ("market", passthrough_factor("market", family="market")),
                ("beta", passthrough_factor("beta", family="style")),
            ],
            factor_prior_estimator=EmpiricalPrior(
                covariance_estimator=EWCovariance(half_life=2, min_observations=1)
            ),
            idio_variance_estimator=EWVariance(half_life=2, min_observations=1),
            benchmark_mcap_power=0,
            regression_mcap_power=0,
            min_regression_assets=n_assets,
        )

        model.fit(X, characteristics=panel)

        factor_model = model.factor_model_
        assert factor_model.factor_names[0] == "market"
        assert factor_model.factor_families[0] == "market"


class TestMaskValidation:
    """Validation tests for mask semantics."""

    def test_trailing_unused_exposure_nan_does_not_fail_regression_coverage(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        exposures = rng.normal(size=(n_obs, n_assets))
        exposures[-1, :2] = np.nan
        panel, X = make_panel(returns, extra_fields={"beta": exposures})

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            factor_prior_estimator=EmpiricalPrior(),
            idio_variance_estimator=EWVariance(half_life=2, min_observations=1),
            exposure_lag=1,
            benchmark_mcap_power=0,
            regression_mcap_power=0,
            min_regression_assets=n_assets,
        )

        model.fit(X, characteristics=panel)
        assert model.factor_model_.regression_weights.shape == (n_obs - 1, n_assets)

    def test_factor_covariance_warmup_raises_clear_error(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        exposures = rng.normal(size=(n_obs, n_assets))
        panel, X = make_panel(returns, extra_fields={"beta": exposures})

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            factor_prior_estimator=EmpiricalPrior(
                covariance_estimator=EWCovariance(
                    half_life=20,
                    min_observations=50,
                )
            ),
            idio_variance_estimator=EWVariance(half_life=2, min_observations=1),
            exposure_lag=1,
            benchmark_mcap_power=0,
            regression_mcap_power=0,
            min_regression_assets=n_assets,
        )

        with pytest.raises(ValueError, match="finite factor covariance"):
            model.fit(X, characteristics=panel)

    def test_market_cap_required_for_active_assets(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        exposures = rng.normal(size=(n_obs, n_assets))
        market_cap = np.ones((n_obs, n_assets))
        market_cap[:, 0] = np.nan
        panel, X = make_panel(
            returns,
            extra_fields={"beta": exposures},
            market_cap=market_cap,
        )

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            factor_prior_estimator=EmpiricalPrior(),
            idio_variance_estimator=EWVariance(half_life=2, min_observations=1),
            exposure_lag=1,
            benchmark_mcap_power=1,
            regression_mcap_power=1,
            min_regression_assets=n_assets - 1,
        )

        with pytest.raises(ValueError, match='Field "market_cap" contains NaN/inf'):
            model.fit(X, characteristics=panel)

    @pytest.mark.parametrize(
        "reserved_field",
        [
            _BENCHMARK_WEIGHTS,
            _EXPOSURES,
            _IDIO_RETURNS,
            _IDIO_VARIANCES,
            _REGRESSION_WEIGHTS,
        ],
    )
    def test_reserved_field_collision_raises(self, reserved_field):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        exposures = rng.normal(size=(n_obs, n_assets))
        panel, X = make_panel(
            returns,
            extra_fields={
                "beta": exposures,
                reserved_field: np.ones_like(returns),
            },
        )

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            benchmark_mcap_power=0,
            regression_mcap_power=0,
            min_regression_assets=n_assets,
        )

        with pytest.raises(ValueError, match=rf"Reserved fields.*{reserved_field}"):
            model.fit(X, characteristics=panel)

    def test_max_history_truncates_and_normalizes_sample_weight(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 12, 5
        returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
        exposures = rng.normal(size=(n_obs, n_assets))
        panel, X = make_panel(returns, extra_fields={"beta": exposures})

        model = CharacteristicsFactorModel(
            factors=[("beta", passthrough_factor("beta", family="market"))],
            factor_prior_estimator=WeightedEmpiricalPrior(),
            idio_variance_estimator=EWVariance(half_life=2, min_observations=1),
            exposure_lag=1,
            benchmark_mcap_power=0,
            regression_mcap_power=0,
            min_regression_assets=n_assets,
            max_history=5,
        )

        model.fit(X, characteristics=panel)

        assert model.return_distribution_.returns.shape[0] == 5
        expected_weight = np.arange(n_obs - 5, n_obs, dtype=float)
        expected_weight /= expected_weight.sum()
        np.testing.assert_allclose(
            model.return_distribution_.sample_weight,
            expected_weight,
        )


class TestResolveNameUnit:
    """Unit tests for the `_resolve_factor_name` helper."""

    FACTOR_TO_IDX: ClassVar[dict[str, int]] = {
        "mkt": 0,
        "size": 1,
        "momentum": 2,
        "ind_A": 3,
        "ind_B": 4,
    }
    FAMILY_TO_IDX: ClassVar[dict[str, list[int]]] = {
        "market": [0],
        "style": [1, 2],
        "industry": [3, 4],
    }

    def test_resolve_single_factor(self):
        result = _resolve_factor_name("size", self.FACTOR_TO_IDX, self.FAMILY_TO_IDX)
        assert result == {1}

    def test_resolve_family(self):
        result = _resolve_factor_name("style", self.FACTOR_TO_IDX, self.FAMILY_TO_IDX)
        assert result == {1, 2}

    def test_resolve_family_industry(self):
        result = _resolve_factor_name(
            "industry", self.FACTOR_TO_IDX, self.FAMILY_TO_IDX
        )
        assert result == {3, 4}

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match=r"'unknown'.*neither a factor name"):
            _resolve_factor_name("unknown", self.FACTOR_TO_IDX, self.FAMILY_TO_IDX)

    def test_factor_name_preferred_over_family(self):
        """If a name is both a factor and a family, factor takes priority."""
        fti = {**self.FACTOR_TO_IDX, "industry": 5}
        result = _resolve_factor_name("industry", fti, self.FAMILY_TO_IDX)
        assert result == {5}


class TestNeutralizeExposureValidation:
    """Unit tests for `_neutralize_exposures` validation logic.

    Uses a minimal synthetic DGP with 5 factors across 3 families
    (market, style, industry) to exercise resolution and overlap checks.
    """

    N_OBS = 10
    N_ASSETS = 8
    FACTOR_NAMES = np.array(["mkt", "size", "momentum", "ind_A", "ind_B"])
    FACTOR_FAMILIES = np.array(["market", "style", "style", "industry", "industry"])

    @staticmethod
    def _make_exposures(rng, n_obs, n_assets, n_factors):
        return rng.standard_normal((n_obs, n_assets, n_factors))

    @staticmethod
    def _make_weights(n_obs, n_assets):
        w = np.ones((n_obs, n_assets))
        return w / w.sum(axis=1, keepdims=True)

    @staticmethod
    def _regressor():
        return CSLinearRegression(fit_intercept=False)

    def test_family_key_neutralizes_all_members(self):
        """Key `'style'` must neutralize both size and momentum."""
        rng = np.random.default_rng(42)
        exp = self._make_exposures(rng, self.N_OBS, self.N_ASSETS, 5)
        wt = self._make_weights(self.N_OBS, self.N_ASSETS)
        exp_before = exp[:, :, [1, 2]].copy()

        _neutralize_exposures(
            cs_regressor=self._regressor(),
            neutralize_against={"style": ["industry"]},
            exposures=exp,
            benchmark_weights=wt,
            factor_names=self.FACTOR_NAMES,
            factor_families=self.FACTOR_FAMILIES,
        )

        for i, name in [(1, "size"), (2, "momentum")]:
            changed = not np.allclose(exp[:, :, i], exp_before[:, :, i - 1])
            assert changed, f"{name} exposure should have been modified"

    def test_single_factor_key_still_works(self):
        """Key `'momentum'` must neutralize only momentum."""
        rng = np.random.default_rng(42)
        exp = self._make_exposures(rng, self.N_OBS, self.N_ASSETS, 5)
        wt = self._make_weights(self.N_OBS, self.N_ASSETS)
        size_before = exp[:, :, 1].copy()

        _neutralize_exposures(
            cs_regressor=self._regressor(),
            neutralize_against={"momentum": ["industry"]},
            exposures=exp,
            benchmark_weights=wt,
            factor_names=self.FACTOR_NAMES,
            factor_families=self.FACTOR_FAMILIES,
        )

        np.testing.assert_array_equal(
            exp[:, :, 1], size_before, err_msg="size must not change"
        )

    def test_positive_weight_missing_exposures_are_excluded(self):
        """Positive benchmark weights with missing exposures are excluded."""
        rng = np.random.default_rng(42)
        exp = self._make_exposures(rng, self.N_OBS, self.N_ASSETS, 5)
        wt = self._make_weights(self.N_OBS, self.N_ASSETS)

        exp[2, 0, 1] = np.nan
        exp[3, 1, 3] = np.nan

        _neutralize_exposures(
            cs_regressor=self._regressor(),
            neutralize_against={"size": ["industry"]},
            exposures=exp,
            benchmark_weights=wt,
            factor_names=self.FACTOR_NAMES,
            factor_families=self.FACTOR_FAMILIES,
        )

        assert np.isnan(exp[2, 0, 1])
        assert np.isnan(exp[3, 1, 1])
        valid_size = np.ones((self.N_OBS, self.N_ASSETS), dtype=bool)
        valid_size[2, 0] = False
        valid_size[3, 1] = False
        assert np.all(np.isfinite(exp[:, :, 1][valid_size]))

    @pytest.mark.parametrize(
        "neutralize_against,match",
        [
            pytest.param(
                {"momentum": ["momentum"]},
                "overlap",
                id="overlap_self_neutralization_raises",
            ),
            pytest.param(
                {"style": ["style"]},
                "overlap",
                id="overlap_family_self_neutralization_raises",
            ),
            pytest.param(
                {"style": ["momentum"]}, "overlap", id="overlap_family_vs_member_raises"
            ),
            pytest.param(
                {"style": ["style", "industry"]},
                "overlap",
                id="overlap_mixed_family_and_factor_raises",
            ),
            pytest.param(
                {"nonexistent": ["industry"]}, "'nonexistent'", id="unknown_key_raises"
            ),
            pytest.param(
                {"style": ["nonexistent"]}, "'nonexistent'", id="unknown_target_raises"
            ),
        ],
    )
    def test_invalid_neutralization(self, neutralize_against, match):
        rng = np.random.default_rng(42)
        exp = self._make_exposures(rng, self.N_OBS, self.N_ASSETS, 5)
        wt = self._make_weights(self.N_OBS, self.N_ASSETS)
        with pytest.raises(ValueError, match=match):
            _neutralize_exposures(
                cs_regressor=self._regressor(),
                neutralize_against=neutralize_against,
                exposures=exp,
                benchmark_weights=wt,
                factor_names=self.FACTOR_NAMES,
                factor_families=self.FACTOR_FAMILIES,
            )

    def test_family_key_orthogonality(self):
        """After `{'style': ['industry']}`, the correlation between each
        style and industry exposure must be substantially reduced."""
        rng = np.random.default_rng(42)
        n_obs, n_assets = 100, 50
        exp = self._make_exposures(rng, n_obs, n_assets, 5)
        wt = np.ones((n_obs, n_assets)) / n_assets

        max_corr_before = 0.0
        for si in [1, 2]:
            for ii in [3, 4]:
                c = np.abs(np.corrcoef(exp[0, :, si], exp[0, :, ii])[0, 1])
                max_corr_before = max(max_corr_before, c)

        _neutralize_exposures(
            cs_regressor=self._regressor(),
            neutralize_against={"style": ["industry"]},
            exposures=exp,
            benchmark_weights=wt,
            factor_names=self.FACTOR_NAMES,
            factor_families=self.FACTOR_FAMILIES,
        )

        for t in range(n_obs):
            for si in [1, 2]:
                for ii in [3, 4]:
                    corr = np.abs(np.corrcoef(exp[t, :, si], exp[t, :, ii])[0, 1])
                    assert corr < 0.15, (
                        f"t={t}, style={si}, industry={ii}: corr={corr:.3f}"
                    )


class _FitOnlyVariance(BaseVariance):
    """Variance estimator without incremental learning support."""

    def fit(self, X, y=None, **fit_params):
        self.variance_ = np.nanvar(np.asarray(X, dtype=float), axis=0)
        return self


class _FlatFactor(BaseFactorExposure, stateless=True):
    """Factor exposure estimator returning an invalid 1-D exposure array."""

    def __init__(self) -> None:
        super().__init__(family="style")

    def fit_transform(self, X, y=None, **fit_params):
        return np.ones(X.n_observations)


class _FamilylessFactor(BaseFactorExposure, stateless=True):
    """Factor exposure estimator whose family is not a string."""

    def __init__(self) -> None:
        super().__init__(family=None)

    def fit_transform(self, X, y=None, **fit_params):
        return np.ones((X.n_observations, X.n_assets))


def _make_beta_model(**overrides) -> CharacteristicsFactorModel:
    params = dict(
        factors=[("beta", passthrough_factor("beta", family="market"))],
        factor_prior_estimator=EmpiricalPrior(),
        idio_variance_estimator=EWVariance(half_life=2, min_observations=1),
        exposure_lag=1,
        benchmark_mcap_power=0,
        regression_mcap_power=0,
        min_regression_assets=2,
    )
    params.update(overrides)
    return CharacteristicsFactorModel(**params)


def _make_beta_data(n_obs=12, n_assets=5, seed=42):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.01, size=(n_obs, n_assets))
    exposures = rng.normal(size=(n_obs, n_assets))
    return returns, exposures


class TestEstimatorApi:
    def test_named_factors_exposes_factor_estimators(self):
        beta = passthrough_factor("beta", family="market")
        model = _make_beta_model(factors=[("beta", beta)])

        named = model.named_factors

        assert list(named.keys()) == ["beta"]
        assert named.beta is beta

    def test_set_params_replaces_factor_estimator_and_regular_params(self):
        model = _make_beta_model()
        new_beta = passthrough_factor("beta", family="style")

        result = model.set_params(beta=new_beta, exposure_lag=2)

        assert result is model
        assert model.factors[0][1] is new_beta
        assert model.exposure_lag == 2

    def test_get_history_requires_initialized_history(self):
        model = _make_beta_model()
        model._history = None
        with pytest.raises(AttributeError, match="History has not been initialized"):
            model._get_history()


class TestFactorsValidation:
    @pytest.mark.parametrize("factors", [[], None])
    def test_empty_factors_raise(self, factors):
        model = _make_beta_model(factors=factors)
        with pytest.raises(ValueError, match="Invalid 'factors' attribute"):
            model._validate_factors()

    def test_factor_without_string_family_raises(self):
        returns, _ = _make_beta_data()
        panel, X = make_panel(returns)
        model = _make_beta_model(factors=[("flat", _FamilylessFactor())])

        with pytest.raises(
            ValueError, match="Factor 'flat' is missing the required 'family'"
        ):
            model.fit(X, characteristics=panel)

    def test_factor_returning_invalid_dimension_raises(self):
        returns, _ = _make_beta_data()
        panel, X = make_panel(returns)
        model = _make_beta_model(factors=[("flat", _FlatFactor())])

        with pytest.raises(
            ValueError,
            match="Factor estimator 'flat' returned exposure with 1 dimensions",
        ):
            model.fit(X, characteristics=panel)


class TestSubEstimatorValidation:
    def test_cs_regressor_with_intercept_raises(self):
        returns, exposures = _make_beta_data()
        panel, X = make_panel(returns, extra_fields={"beta": exposures})
        model = _make_beta_model(cs_regressor=CSLinearRegression(fit_intercept=True))

        with pytest.raises(
            ValueError, match=r"`cs_regressor\.fit_intercept` must be set to `False`"
        ):
            model.fit(X, characteristics=panel)

    def test_idio_variance_estimator_without_partial_fit_raises(self):
        returns, exposures = _make_beta_data()
        panel, X = make_panel(returns, extra_fields={"beta": exposures})
        model = _make_beta_model(idio_variance_estimator=_FitOnlyVariance())

        with pytest.raises(
            TypeError, match=r"_FitOnlyVariance\) does not implement `partial_fit`"
        ):
            model.fit(X, characteristics=panel)


class TestDataValidation:
    def test_observation_with_all_non_finite_estimation_returns_raises(self):
        returns, exposures = _make_beta_data()
        returns[3] = np.nan
        panel, X = make_panel(returns, extra_fields={"beta": exposures})
        model = _make_beta_model()

        with pytest.raises(
            ValueError,
            match=r"Found 1 observation\(s\) where all returns in the estimation "
            r"universe are non-finite .*: \[3\]",
        ):
            model.fit(X, characteristics=panel)

    def test_insufficient_regression_coverage_reports_diagnostics(self):
        n_obs, n_assets = 14, 5
        returns, exposures = _make_beta_data(n_obs=n_obs, n_assets=n_assets)
        exposures[:, 0] = np.nan  # asset_0 never has a usable exposure
        returns[:, 1] = np.nan  # asset_1 never has a usable return
        panel, X = make_panel(returns, extra_fields={"beta": exposures})
        model = _make_beta_model(min_regression_assets=n_assets + 1)

        with pytest.raises(
            ValueError,
            match="fewer than min_regression_assets=6 regression-eligible assets",
        ) as exc_info:
            model.fit(X, characteristics=panel)

        message = str(exc_info.value)
        assert (
            f"{n_obs - 1} observation(s) after warmup have fewer than "
            f"min_regression_assets={n_assets + 1} regression-eligible assets"
        ) in message
        assert "Minimum eligible assets observed: 3" in message
        assert f"({n_obs - 1 - 10} more omitted)" in message
        assert "5 estimation-universe assets, 1.0 with NaN returns" in message
        assert "top NaN-exposure factors by avg count: [beta (1.0)]" in message


class TestModuleHelpers:
    def test_cap_weights_from_mask_requires_market_cap_for_nonzero_power(self):
        mask = np.array([[True, False]])
        np.testing.assert_array_equal(
            _cap_weights_from_mask(power=0, market_cap=None, weight_mask=mask),
            [[1.0, 0.0]],
        )
        with pytest.raises(
            ValueError, match="market_cap must be provided when power != 0"
        ):
            _cap_weights_from_mask(power=0.5, market_cap=None, weight_mask=mask)

    def test_validate_covariance_readiness_requires_finite_idio_variance(self):
        with pytest.raises(
            ValueError, match="finite idiosyncratic covariance for the current"
        ):
            _validate_covariance_readiness(
                factor_covariance=np.eye(2),
                latest_idio_variances=np.array([np.nan, np.nan]),
            )
        # A single finite idio variance is enough for the model to proceed.
        _validate_covariance_readiness(
            factor_covariance=np.eye(2),
            latest_idio_variances=np.array([np.nan, 0.01]),
        )
