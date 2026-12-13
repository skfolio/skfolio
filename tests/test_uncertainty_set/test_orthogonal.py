from dataclasses import dataclass, replace

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest
import scipy.stats as scipy_stats
from sklearn.linear_model import Lasso

from skfolio import RiskMeasure
from skfolio.containers import AssetPanel
from skfolio.descriptor import Passthrough
from skfolio.factor_exposure import FixedWeightedFactor
from skfolio.moments import EWCovariance, EWMu, EWVariance
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.optimization.convex._mean_risk import _ratio_normalization_target
from skfolio.prior import (
    CharacteristicsFactorModel,
    EmpiricalPrior,
    FactorModel,
    LoadingMatrixRegression,
    ReturnDistribution,
    TimeSeriesFactorModel,
)
from skfolio.uncertainty_set import CompactCovarianceUncertaintySet, UncertaintySet
from skfolio.uncertainty_set._orthogonal import (
    OrthogonalCovarianceUncertaintySet,
    OrthogonalMuUncertaintySet,
)
from skfolio.utils.stats import CSWeighting


@dataclass(frozen=True)
class FactorCase:
    X: np.ndarray
    return_distribution: ReturnDistribution
    loading: np.ndarray
    idio_variance: np.ndarray
    regression_weights: np.ndarray | None


@pytest.fixture
def make_factor_case():
    def _make_factor_case(
        *,
        n_assets: int = 8,
        n_factors: int = 3,
        n_obs: int = 120,
        seed: int = 0,
        with_regression_weights: bool = False,
    ) -> FactorCase:
        rng = np.random.default_rng(seed)
        loading = rng.standard_normal((n_assets, n_factors))
        factor_covariance = np.eye(n_factors) * 0.01
        factor_mu = np.zeros(n_factors)
        idio_variance = rng.uniform(0.001, 0.01, size=n_assets)

        factor_returns = rng.multivariate_normal(
            factor_mu, factor_covariance, size=n_obs
        )
        idio_returns = rng.standard_normal((n_obs, n_assets)) * np.sqrt(idio_variance)
        returns = factor_returns @ loading.T + idio_returns
        covariance = loading @ factor_covariance @ loading.T + np.diag(idio_variance)
        mu = rng.standard_normal(n_assets) * 0.001

        regression_weights = None
        if with_regression_weights:
            regression_weights = rng.uniform(0.5, 5.0, size=(n_obs, n_assets))

        factor_model = FactorModel(
            observations=np.arange(n_obs),
            asset_names=np.array([f"asset_{i}" for i in range(n_assets)]),
            factor_names=np.array([f"factor_{i}" for i in range(n_factors)]),
            factor_families=None,
            loading_matrix=loading,
            exposures=None,
            factor_covariance=factor_covariance,
            factor_mu=factor_mu,
            factor_returns=factor_returns,
            idio_covariance=idio_variance,
            idio_mu=None,
            idio_returns=idio_returns,
            idio_variances=np.tile(idio_variance, (n_obs, 1)),
            regression_weights=regression_weights,
        )
        return_distribution = ReturnDistribution(
            mu=mu,
            covariance=covariance,
            returns=returns,
            factor_model=factor_model,
        )
        return FactorCase(
            X=returns,
            return_distribution=return_distribution,
            loading=loading,
            idio_variance=idio_variance,
            regression_weights=regression_weights,
        )

    return _make_factor_case


@pytest.fixture(scope="module")
def factor_data_small(X, factors):
    X = X.iloc[-252:]
    return X, factors.loc[X.index]


def _fit_mu_uncertainty(
    factor_case: FactorCase, **kwargs
) -> OrthogonalMuUncertaintySet:
    model = OrthogonalMuUncertaintySet(**kwargs)
    model.fit(factor_case.X, return_distribution=factor_case.return_distribution)
    return model


def _fit_covariance_uncertainty(
    factor_case: FactorCase, **kwargs
) -> OrthogonalCovarianceUncertaintySet:
    model = OrthogonalCovarianceUncertaintySet(**kwargs)
    model.fit(factor_case.X, return_distribution=factor_case.return_distribution)
    return model


def _make_characteristics_case(
    *,
    n_obs: int = 24,
    n_assets: int = 8,
    seed: int = 123,
) -> tuple[pd.DataFrame, AssetPanel]:
    """Build returns and characteristics for an online factor-model prior."""
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 1.5, size=n_assets)
    factor_returns = rng.normal(0.0, 0.01, size=n_obs)
    idio_vol = rng.uniform(0.005, 0.02, size=n_assets)
    returns = beta[None, :] * factor_returns[:, None]
    returns += rng.normal(size=(n_obs, n_assets)) * idio_vol

    asset_names = np.array([f"asset_{i}" for i in range(n_assets)])
    X = pd.DataFrame(returns, columns=asset_names)
    characteristics = AssetPanel(
        fields={
            "returns": returns,
            "market_cap": np.ones((n_obs, n_assets)),
            "beta": np.broadcast_to(beta, (n_obs, n_assets)).copy(),
        },
        observations=np.arange(n_obs),
        asset_names=asset_names,
    )
    return X, characteristics


def _make_characteristics_factor_model() -> CharacteristicsFactorModel:
    """Build a minimal characteristics factor model with online support."""
    return CharacteristicsFactorModel(
        factors=[
            (
                "beta",
                FixedWeightedFactor(
                    descriptors=[("beta", Passthrough("beta"))],
                    family="market",
                    outlier_transformer="passthrough",
                    scoring_transformer="passthrough",
                ),
            )
        ],
        exposure_lag=1,
        factor_prior_estimator=EmpiricalPrior(
            mu_estimator=EWMu(half_life=5, min_observations=1),
            covariance_estimator=EWCovariance(half_life=5, min_observations=2),
        ),
        idio_variance_estimator=EWVariance(half_life=5, min_observations=1),
        benchmark_mcap_power=0,
        regression_mcap_power=0,
        min_regression_assets=6,
    )


def _cs_weighting_metric(
    factor_case: FactorCase, cs_weighting: CSWeighting
) -> np.ndarray:
    n_assets = factor_case.loading.shape[0]
    if cs_weighting == CSWeighting.REGRESSION:
        return np.diag(factor_case.regression_weights[-1])
    if cs_weighting == CSWeighting.INVERSE_IDIO_VARIANCE:
        return np.diag(1.0 / factor_case.idio_variance)
    if cs_weighting == CSWeighting.IDENTITY:
        return np.eye(n_assets)
    raise ValueError("Unsupported weighting for this test.")


def _factor_aligned_portfolio(
    factor_case: FactorCase, cs_weighting: CSWeighting
) -> np.ndarray:
    if cs_weighting == CSWeighting.REGRESSION:
        weights = factor_case.regression_weights[-1]
    elif cs_weighting == CSWeighting.INVERSE_IDIO_VARIANCE:
        weights = 1.0 / factor_case.idio_variance
    elif cs_weighting == CSWeighting.IDENTITY:
        weights = np.ones_like(factor_case.idio_variance)
    else:
        raise ValueError("Unsupported weighting for this test.")

    portfolio = np.diag(weights) @ factor_case.loading[:, 0]
    return portfolio / np.linalg.norm(portfolio)


def _compact_inflation_residual(
    uncertainty_set: CompactCovarianceUncertaintySet, weights: np.ndarray
) -> np.ndarray:
    exposure = uncertainty_set.metric_sqrt * weights
    if uncertainty_set.basis.shape[1] == 0:
        return exposure
    return exposure - uncertainty_set.basis @ (uncertainty_set.basis.T @ exposure)


class TestOrthogonalMuUncertaintySet:
    def test_fit_returns_norm_ball_uncertainty_set(self, make_factor_case):
        factor_case = make_factor_case(n_assets=10, n_factors=3, seed=1)

        model = _fit_mu_uncertainty(factor_case)
        uncertainty_set = model.uncertainty_set_

        assert isinstance(uncertainty_set, UncertaintySet)
        assert uncertainty_set.radius > 0
        assert uncertainty_set.norm == 2
        assert uncertainty_set.geometry.shape == (10, 7)

    @pytest.mark.parametrize(
        "cs_weighting",
        [
            CSWeighting.INVERSE_IDIO_VARIANCE,
            CSWeighting.REGRESSION,
            CSWeighting.IDENTITY,
        ],
    )
    def test_geometry_is_orthogonal_to_factor_span(
        self, make_factor_case, cs_weighting
    ):
        factor_case = make_factor_case(
            with_regression_weights=cs_weighting == CSWeighting.REGRESSION,
            seed=2,
        )

        model = _fit_mu_uncertainty(factor_case, cs_weighting=cs_weighting)
        metric = _cs_weighting_metric(factor_case, cs_weighting)

        cross = model.uncertainty_set_.geometry.T @ metric @ factor_case.loading
        np.testing.assert_allclose(cross, 0.0, atol=1e-10)

    @pytest.mark.parametrize(
        "cs_weighting",
        [
            CSWeighting.INVERSE_IDIO_VARIANCE,
            CSWeighting.REGRESSION,
            CSWeighting.IDENTITY,
        ],
    )
    def test_factor_aligned_portfolio_has_zero_mu_penalty(
        self, make_factor_case, cs_weighting
    ):
        factor_case = make_factor_case(
            with_regression_weights=cs_weighting == CSWeighting.REGRESSION,
            seed=3,
        )

        model = _fit_mu_uncertainty(factor_case, cs_weighting=cs_weighting)
        weights = _factor_aligned_portfolio(factor_case, cs_weighting)
        penalty = np.linalg.norm(model.uncertainty_set_.geometry.T @ weights)

        np.testing.assert_allclose(penalty, 0.0, atol=1e-10)

    def test_uncertainty_shape_idio_variance_changes_geometry(self, make_factor_case):
        factor_case = make_factor_case(seed=4)

        identity = _fit_mu_uncertainty(
            factor_case,
            uncertainty_shape="identity",
        )
        idio_variance = _fit_mu_uncertainty(
            factor_case,
            uncertainty_shape="idio_variance",
        )

        assert not np.allclose(
            identity.uncertainty_set_.geometry,
            idio_variance.uncertainty_set_.geometry,
        )

    def test_regression_weighting_changes_geometry(self, make_factor_case):
        factor_case = make_factor_case(with_regression_weights=True, seed=5)

        inverse_idio = _fit_mu_uncertainty(
            factor_case,
            cs_weighting=CSWeighting.INVERSE_IDIO_VARIANCE,
        )
        regression = _fit_mu_uncertainty(
            factor_case,
            cs_weighting=CSWeighting.REGRESSION,
        )

        assert not np.allclose(
            inverse_idio.uncertainty_set_.geometry,
            regression.uncertainty_set_.geometry,
        )

    def test_full_rank_factor_model_has_zero_radius(self, make_factor_case):
        factor_case = make_factor_case(n_assets=5, n_factors=5, seed=6)

        model = _fit_mu_uncertainty(factor_case)

        assert model.uncertainty_set_.radius == 0.0
        assert model.uncertainty_set_.geometry.shape == (5, 1)

    def test_radius_increases_with_confidence_level(self, make_factor_case):
        factor_case = make_factor_case(seed=7)

        low = _fit_mu_uncertainty(factor_case, confidence_level=0.5)
        high = _fit_mu_uncertainty(factor_case, confidence_level=0.99)

        assert high.uncertainty_set_.radius > low.uncertainty_set_.radius

    def test_radius_matches_chi_square_quantile(self, make_factor_case):
        confidence_level = 0.9
        factor_case = make_factor_case(n_assets=11, n_factors=4, seed=18)

        model = _fit_mu_uncertainty(factor_case, confidence_level=confidence_level)
        rank = model.uncertainty_set_.geometry.shape[1]
        assert rank > 0

        expected = np.sqrt(scipy_stats.chi2.ppf(q=confidence_level, df=rank))
        np.testing.assert_allclose(
            model.uncertainty_set_.radius, expected, rtol=1e-12, atol=1e-12
        )

    def test_partial_fit_matches_fit(self, make_factor_case):
        factor_case = make_factor_case(seed=19)
        fit_model = OrthogonalMuUncertaintySet(
            confidence_level=0.9,
            uncertainty_shape="idio_variance",
        )
        partial_fit_model = OrthogonalMuUncertaintySet(
            confidence_level=0.9,
            uncertainty_shape="idio_variance",
        )

        fit_model.fit(
            factor_case.X,
            return_distribution=factor_case.return_distribution,
        )
        partial_fit_model.partial_fit(
            factor_case.X,
            return_distribution=factor_case.return_distribution,
        )

        np.testing.assert_allclose(
            partial_fit_model.uncertainty_set_.radius,
            fit_model.uncertainty_set_.radius,
        )
        np.testing.assert_allclose(
            partial_fit_model.uncertainty_set_.geometry,
            fit_model.uncertainty_set_.geometry,
        )
        assert (
            partial_fit_model.uncertainty_set_.norm == fit_model.uncertainty_set_.norm
        )

    def test_invalid_uncertainty_shape_raises(self, make_factor_case):
        factor_case = make_factor_case(seed=8)
        model = OrthogonalMuUncertaintySet(uncertainty_shape="bogus")

        with pytest.raises(ValueError, match="uncertainty_shape"):
            model.fit(
                factor_case.X, return_distribution=factor_case.return_distribution
            )

    def test_invalid_cs_weighting_raises(self, make_factor_case):
        factor_case = make_factor_case(seed=9)
        model = OrthogonalMuUncertaintySet(cs_weighting="inverse_idio_variance")

        with pytest.raises(TypeError, match="CSWeighting"):
            model.fit(
                factor_case.X, return_distribution=factor_case.return_distribution
            )

    def test_no_return_distribution_raises(self):
        model = OrthogonalMuUncertaintySet()

        with pytest.raises(ValueError, match="requires `return_distribution`"):
            model.fit(np.zeros((5, 3)))

    def test_no_factor_model_raises(self):
        returns = np.zeros((5, 3))
        return_distribution = ReturnDistribution(
            mu=np.zeros(3),
            covariance=np.eye(3),
            returns=returns,
        )
        model = OrthogonalMuUncertaintySet()

        with pytest.raises(ValueError, match="requires a factor model"):
            model.fit(returns, return_distribution=return_distribution)


class TestOrthogonalCovarianceUncertaintySet:
    def test_fit_returns_compact_covariance_inflation(self, make_factor_case):
        factor_case = make_factor_case(n_assets=9, n_factors=3, seed=10)

        model = _fit_covariance_uncertainty(factor_case, radius=2.0)
        uncertainty_set = model.uncertainty_set_

        assert isinstance(uncertainty_set, CompactCovarianceUncertaintySet)
        assert uncertainty_set.radius == 2.0
        assert uncertainty_set.metric_sqrt.shape == (9,)
        assert uncertainty_set.basis.shape == (9, 3)

    def test_radius_scales_compact_penalty(self, make_factor_case):
        factor_case = make_factor_case(seed=11)
        weights = np.ones(factor_case.loading.shape[0])

        small = _fit_covariance_uncertainty(factor_case, radius=1.0).uncertainty_set_
        large = _fit_covariance_uncertainty(factor_case, radius=3.0).uncertainty_set_
        small_penalty = small.radius * np.sum(
            _compact_inflation_residual(small, weights) ** 2
        )
        large_penalty = large.radius * np.sum(
            _compact_inflation_residual(large, weights) ** 2
        )

        np.testing.assert_allclose(large_penalty, 3.0 * small_penalty)

    @pytest.mark.parametrize(
        "cs_weighting",
        [
            CSWeighting.INVERSE_IDIO_VARIANCE,
            CSWeighting.REGRESSION,
            CSWeighting.IDENTITY,
        ],
    )
    def test_factor_aligned_portfolio_has_zero_compact_penalty(
        self, make_factor_case, cs_weighting
    ):
        factor_case = make_factor_case(
            with_regression_weights=cs_weighting == CSWeighting.REGRESSION,
            seed=12,
        )

        model = _fit_covariance_uncertainty(factor_case, cs_weighting=cs_weighting)
        weights = _factor_aligned_portfolio(factor_case, cs_weighting)
        residual = _compact_inflation_residual(model.uncertainty_set_, weights)

        np.testing.assert_allclose(residual, 0.0, atol=1e-10)

    def test_residual_portfolio_has_positive_compact_penalty(self, make_factor_case):
        factor_case = make_factor_case(seed=13)

        model = _fit_covariance_uncertainty(factor_case)
        weights = np.eye(factor_case.loading.shape[0])[0]
        residual = _compact_inflation_residual(model.uncertainty_set_, weights)

        assert np.sum(residual**2) > 1e-8

    def test_regression_weighting_changes_compact_inflation(self, make_factor_case):
        factor_case = make_factor_case(with_regression_weights=True, seed=14)

        inverse_idio = _fit_covariance_uncertainty(
            factor_case,
            cs_weighting=CSWeighting.INVERSE_IDIO_VARIANCE,
        )
        regression = _fit_covariance_uncertainty(
            factor_case,
            cs_weighting=CSWeighting.REGRESSION,
        )

        assert not np.allclose(
            inverse_idio.uncertainty_set_.metric_sqrt,
            regression.uncertainty_set_.metric_sqrt,
        )

    def test_missing_regression_weights_raise(self, make_factor_case):
        factor_case = make_factor_case(seed=15)
        model = OrthogonalCovarianceUncertaintySet(cs_weighting=CSWeighting.REGRESSION)

        with pytest.raises(ValueError, match="regression_weights"):
            model.fit(
                factor_case.X, return_distribution=factor_case.return_distribution
            )

    def test_partial_fit_matches_fit(self, make_factor_case):
        factor_case = make_factor_case(seed=20)
        fit_model = OrthogonalCovarianceUncertaintySet(
            radius=0.7,
            cs_weighting=CSWeighting.IDENTITY,
        )
        partial_fit_model = OrthogonalCovarianceUncertaintySet(
            radius=0.7,
            cs_weighting=CSWeighting.IDENTITY,
        )

        fit_model.fit(
            factor_case.X,
            return_distribution=factor_case.return_distribution,
        )
        partial_fit_model.partial_fit(
            factor_case.X,
            return_distribution=factor_case.return_distribution,
        )

        np.testing.assert_allclose(
            partial_fit_model.uncertainty_set_.radius,
            fit_model.uncertainty_set_.radius,
        )
        np.testing.assert_allclose(
            partial_fit_model.uncertainty_set_.metric_sqrt,
            fit_model.uncertainty_set_.metric_sqrt,
        )
        np.testing.assert_allclose(
            partial_fit_model.uncertainty_set_.basis,
            fit_model.uncertainty_set_.basis,
        )

    def test_invalid_radius_raises(self):
        model = OrthogonalCovarianceUncertaintySet(radius=-1.0)

        with pytest.raises(ValueError, match="radius"):
            model.fit(np.zeros((5, 3)), return_distribution=None)

    def test_invalid_cs_weighting_raises(self, make_factor_case):
        factor_case = make_factor_case(seed=16)
        model = OrthogonalCovarianceUncertaintySet(cs_weighting="inverse_idio_variance")

        with pytest.raises(TypeError, match="CSWeighting"):
            model.fit(
                factor_case.X, return_distribution=factor_case.return_distribution
            )

    def test_no_return_distribution_raises(self):
        model = OrthogonalCovarianceUncertaintySet()

        with pytest.raises(ValueError, match="requires `return_distribution`"):
            model.fit(np.zeros((5, 3)))

    def test_no_factor_model_raises(self):
        returns = np.zeros((5, 3))
        return_distribution = ReturnDistribution(
            mu=np.zeros(3),
            covariance=np.eye(3),
            returns=returns,
        )
        model = OrthogonalCovarianceUncertaintySet()

        with pytest.raises(ValueError, match="requires a factor model"):
            model.fit(returns, return_distribution=return_distribution)


class TestMeanRiskIntegration:
    def test_mu_uncertainty_with_factor_model(self, factor_data_small):
        X, factors = factor_data_small
        model = MeanRisk(
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=TimeSeriesFactorModel(),
            mu_uncertainty_set_estimator=OrthogonalMuUncertaintySet(),
        )

        model.fit(X, factors=factors)

        assert model.weights_.shape == (X.shape[1],)
        assert np.isfinite(model.weights_).all()
        np.testing.assert_almost_equal(np.sum(model.weights_), 1.0)

    def test_maximize_return_orthogonal_mu_changes_weights(self, make_factor_case):
        factor_case = make_factor_case(n_assets=10, n_factors=3, n_obs=200, seed=101)
        n_obs, n_assets = factor_case.X.shape
        n_factors = factor_case.return_distribution.factor_model.factor_returns.shape[1]
        idx = pd.RangeIndex(n_obs)
        X = pd.DataFrame(
            factor_case.X,
            index=idx,
            columns=[f"asset_{i}" for i in range(n_assets)],
        )
        factors = pd.DataFrame(
            factor_case.return_distribution.factor_model.factor_returns,
            index=idx,
            columns=[f"factor_{i}" for i in range(n_factors)],
        )

        common = dict(
            objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=TimeSeriesFactorModel(),
        )
        baseline = MeanRisk(**common)
        baseline.fit(X, factors=factors)

        robust = MeanRisk(
            **common,
            mu_uncertainty_set_estimator=OrthogonalMuUncertaintySet(
                confidence_level=0.99,
            ),
        )
        robust.fit(X, factors=factors)

        assert robust.mu_uncertainty_set_estimator_ is not None
        u = robust.mu_uncertainty_set_estimator_.uncertainty_set_
        assert isinstance(u, UncertaintySet)
        assert u.radius > 0
        assert "mu_uncertainty_set" in robust.problem_values_
        assert np.isfinite(robust.problem_values_["mu_uncertainty_set"])
        assert robust.problem_values_["mu_uncertainty_set"] >= 0.0

        assert not np.allclose(baseline.weights_, robust.weights_, atol=1e-4)

    @pytest.mark.parametrize(
        "objective",
        [
            ObjectiveFunction.MINIMIZE_RISK,
            ObjectiveFunction.MAXIMIZE_RETURN,
            ObjectiveFunction.MAXIMIZE_RATIO,
        ],
    )
    def test_covariance_uncertainty_with_factor_model(
        self, factor_data_small, objective
    ):
        X, factors = factor_data_small
        model = MeanRisk(
            objective_function=objective,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=TimeSeriesFactorModel(),
            covariance_uncertainty_set_estimator=OrthogonalCovarianceUncertaintySet(
                radius=0.5
            ),
        )

        model.fit(X, factors=factors)

        assert model.weights_.shape == (X.shape[1],)
        assert np.isfinite(model.weights_).all()
        np.testing.assert_almost_equal(np.sum(model.weights_), 1.0)

        covariance = model.prior_estimator_.return_distribution_.covariance
        compact = model.covariance_uncertainty_set_estimator_.uncertainty_set_
        residual = _compact_inflation_residual(compact, model.weights_)
        variance = model.weights_ @ covariance @ model.weights_
        variance += compact.radius * (residual @ residual)
        assert model.problem_values_["risk"] == pytest.approx(variance, rel=1e-10)

    def test_covariance_uncertainty_rejects_standard_deviation(self, factor_data_small):
        X, factors = factor_data_small
        model = MeanRisk(
            risk_measure=RiskMeasure.STANDARD_DEVIATION,
            prior_estimator=TimeSeriesFactorModel(),
            covariance_uncertainty_set_estimator=OrthogonalCovarianceUncertaintySet(),
        )

        with pytest.raises(ValueError, match=r"risk_measure=RiskMeasure\.VARIANCE"):
            model.fit(X, factors=factors)

    def test_zero_radius_matches_nominal_variance(self, factor_data_small):
        X, factors = factor_data_small
        common_params = dict(
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=TimeSeriesFactorModel(),
        )
        nominal_model = MeanRisk(**common_params)
        robust_model = MeanRisk(
            **common_params,
            covariance_uncertainty_set_estimator=OrthogonalCovarianceUncertaintySet(
                radius=0.0
            ),
        )

        nominal_model.fit(X, factors=factors)
        robust_model.fit(X, factors=factors)

        np.testing.assert_allclose(
            robust_model.weights_, nominal_model.weights_, rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(
            robust_model.problem_values_["risk"],
            nominal_model.problem_values_["risk"],
            rtol=1e-7,
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "factor,radius,empty_basis,risk_measure",
        [
            pytest.param(
                2.0, 0.5, False, RiskMeasure.VARIANCE, id="shared-variance-cone"
            ),
            pytest.param(
                2.0, 0.5, True, RiskMeasure.VARIANCE, id="empty-basis-variance"
            ),
            pytest.param(
                0.5,
                0.5,
                True,
                RiskMeasure.STANDARD_DEVIATION,
                id="empty-basis-nominal-objective",
            ),
            pytest.param(2.0, 0.0, False, RiskMeasure.VARIANCE, id="zero-radius"),
        ],
    )
    def test_ratio_compact_variance_limit_in_portfolio_units(
        self, factor_data_small, factor, radius, empty_basis, risk_measure
    ):
        X, factors = factor_data_small
        # Shrinking all loadings to zero leaves the entire exposure in the residual.
        prior = TimeSeriesFactorModel(
            loading_matrix_estimator=LoadingMatrixRegression(linear_regressor=Lasso())
            if empty_basis
            else None
        )
        distribution = prior.fit(X, factors=factors).return_distribution_
        uncertainty = OrthogonalCovarianceUncertaintySet(radius=radius)
        compact = uncertainty.fit(X, return_distribution=distribution).uncertainty_set_
        assert (compact.basis.shape[1] == 0) == empty_basis

        n_assets = X.shape[1]
        weights = np.arange(1, n_assets + 1, dtype=float)
        weights /= weights.sum()
        target = np.full(n_assets, 1 / n_assets)
        active = weights - target
        residual = _compact_inflation_residual(compact, active)
        nominal_variance = active @ distribution.covariance @ active
        variance = nominal_variance + radius * (residual @ residual)

        # Fixed holdings and excess return pin the ratio factor on either side of one.
        mu = distribution.mu
        model = MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            risk_measure=risk_measure,
            prior_estimator=prior,
            covariance_uncertainty_set_estimator=uncertainty,
            target_weights=target,
            min_weights=weights,
            max_weights=weights,
            risk_free_rate=mu @ weights - _ratio_normalization_target(mu) / factor,
            max_variance=[1.1 * variance, 0.9 * variance],
            raise_on_failure=False,
            save_problem=True,
        )
        with pytest.warns(UserWarning, match="infeasible"):
            model.fit(X, factors=factors)
        np.testing.assert_allclose(model.weights_[0], weights, atol=1e-7)
        assert model.problem_values_[0]["factor"] == pytest.approx(factor)
        if risk_measure == RiskMeasure.VARIANCE:
            assert model.problem_values_[0]["risk"] == pytest.approx(variance, abs=1e-9)
            assert sum(isinstance(c, cp.SOC) for c in model.problem_.constraints) == 1
        else:
            assert model.problem_values_[0]["risk"] == pytest.approx(
                np.sqrt(nominal_variance), abs=1e-9
            )
            # Only the variance limit includes the covariance uncertainty penalty.
            assert sum(isinstance(c, cp.SOC) for c in model.problem_.constraints) == 2
        assert model.problem_values_[1] is None

    def test_mu_and_covariance_uncertainty_together(self, factor_data_small):
        X, factors = factor_data_small
        model = MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=TimeSeriesFactorModel(),
            mu_uncertainty_set_estimator=OrthogonalMuUncertaintySet(
                confidence_level=0.9
            ),
            covariance_uncertainty_set_estimator=OrthogonalCovarianceUncertaintySet(
                radius=1.0
            ),
        )

        model.fit(X, factors=factors)

        assert model.weights_.shape == (X.shape[1],)
        assert np.isfinite(model.weights_).all()
        np.testing.assert_almost_equal(np.sum(model.weights_), 1.0)

    @pytest.mark.parametrize(
        "uncertainty_params",
        [
            {"mu_uncertainty_set_estimator": OrthogonalMuUncertaintySet()},
            {
                "covariance_uncertainty_set_estimator": (
                    OrthogonalCovarianceUncertaintySet(radius=0.5)
                )
            },
        ],
    )
    def test_partial_fit_with_characteristics_factor_model(self, uncertainty_params):
        X, characteristics = _make_characteristics_case()
        model = MeanRisk(
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=_make_characteristics_factor_model(),
            **uncertainty_params,
        )

        split = len(X) // 2
        model.partial_fit(X.iloc[:split], characteristics=characteristics[:split])
        model.partial_fit(X.iloc[split:], characteristics=characteristics[split:])

        assert model.weights_.shape == (X.shape[1],)
        assert np.isfinite(model.weights_).all()
        np.testing.assert_almost_equal(np.sum(model.weights_), 1.0)

        if model.mu_uncertainty_set_estimator_ is not None:
            uncertainty_set = model.mu_uncertainty_set_estimator_.uncertainty_set_
            assert isinstance(uncertainty_set, UncertaintySet)
        else:
            uncertainty_set = (
                model.covariance_uncertainty_set_estimator_.uncertainty_set_
            )
            assert isinstance(uncertainty_set, CompactCovarianceUncertaintySet)


class TestOrthogonalWeightValidation:
    """Cross-sectional weights resolved from the factor model are validated."""

    @pytest.mark.parametrize(
        "estimator_class",
        [OrthogonalMuUncertaintySet, OrthogonalCovarianceUncertaintySet],
    )
    def test_inconsistent_idio_covariance_length_raises(
        self, make_factor_case, estimator_class
    ):
        factor_case = make_factor_case(seed=21)
        factor_model = factor_case.return_distribution.factor_model
        n_assets = factor_model.loading_matrix.shape[0]
        bad_factor_model = replace(
            factor_model, idio_covariance=np.full(n_assets + 1, 0.01)
        )
        return_distribution = replace(
            factor_case.return_distribution, factor_model=bad_factor_model
        )
        model = estimator_class(cs_weighting=CSWeighting.INVERSE_IDIO_VARIANCE)

        with pytest.raises(ValueError, match="produced invalid weights"):
            model.fit(factor_case.X, return_distribution=return_distribution)

    @pytest.mark.parametrize(
        "estimator_class",
        [OrthogonalMuUncertaintySet, OrthogonalCovarianceUncertaintySet],
    )
    def test_zero_regression_weight_raises(self, make_factor_case, estimator_class):
        factor_case = make_factor_case(seed=22, with_regression_weights=True)
        factor_model = factor_case.return_distribution.factor_model
        regression_weights = factor_case.regression_weights.copy()
        regression_weights[-1, 0] = 0.0
        bad_factor_model = replace(factor_model, regression_weights=regression_weights)
        return_distribution = replace(
            factor_case.return_distribution, factor_model=bad_factor_model
        )
        model = estimator_class(cs_weighting=CSWeighting.REGRESSION)

        with pytest.raises(
            ValueError, match="Cross-sectional weights must be finite and positive"
        ):
            model.fit(factor_case.X, return_distribution=return_distribution)

    def test_idio_variance_shape_accepts_full_idio_covariance(self, make_factor_case):
        factor_case = make_factor_case(seed=23)
        factor_model = factor_case.return_distribution.factor_model
        full_factor_model = replace(
            factor_model, idio_covariance=np.diag(factor_case.idio_variance)
        )
        return_distribution = replace(
            factor_case.return_distribution, factor_model=full_factor_model
        )

        model_diag = OrthogonalMuUncertaintySet(uncertainty_shape="idio_variance")
        model_diag.fit(
            factor_case.X, return_distribution=factor_case.return_distribution
        )
        model_full = OrthogonalMuUncertaintySet(uncertainty_shape="idio_variance")
        model_full.fit(factor_case.X, return_distribution=return_distribution)

        np.testing.assert_allclose(
            model_full.uncertainty_set_.geometry, model_diag.uncertainty_set_.geometry
        )

    @pytest.mark.parametrize("confidence_level", [True, 1.5, 0.0, "0.9"])
    def test_invalid_confidence_level_raises(self, make_factor_case, confidence_level):
        factor_case = make_factor_case(seed=24)
        model = OrthogonalMuUncertaintySet(confidence_level=confidence_level)

        with pytest.raises(
            ValueError, match=r"`confidence_level` must be a float in \(0, 1\)"
        ):
            model.fit(
                factor_case.X, return_distribution=factor_case.return_distribution
            )
