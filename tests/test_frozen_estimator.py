import numpy as np
import pytest
from sklearn import clone, config_context
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from skfolio.cluster import HierarchicalClustering
from skfolio.distance import CovarianceDistance
from skfolio.linear_model import CSLinearRegressorWrapper
from skfolio.model_selection import (
    WalkForward,
    cross_val_predict,
    online_predict,
    online_score,
)
from skfolio.moments import EWCovariance, EWMu, ImpliedCovariance
from skfolio.optimization import (
    BenchmarkTracker,
    EqualWeighted,
    InverseVolatility,
    MeanRisk,
    NestedClustersOptimization,
    StackingOptimization,
)
from skfolio.prior import EmpiricalPrior, LoadingMatrixRegression, TimeSeriesFactorModel
from skfolio.seriation import HierarchicalSeriation


def test_frozen_prior_type_and_fitted_state(random_data):
    with pytest.raises(TypeError, match="EWCovariance"):
        MeanRisk(prior_estimator=FrozenEstimator(EWCovariance())).fit(random_data)
    prior = EmpiricalPrior()
    frozen = FrozenEstimator(FrozenEstimator(prior))
    with pytest.raises(NotFittedError):
        MeanRisk(prior_estimator=frozen).fit(random_data)
    prior.fit(random_data)
    assert MeanRisk(prior_estimator=frozen).fit(random_data).prior_estimator_ is frozen


def test_shared_online_covariance(random_data):
    history, batch = np.split(random_data, [80])
    mask = np.ones_like(batch, dtype=bool)
    mask[-1, 0] = False
    with config_context(enable_metadata_routing=True):
        cov = EWCovariance().set_partial_fit_request(active_mask=True).fit(history)
        reference = clone(cov).fit(history)
        prior = EmpiricalPrior(
            mu_estimator=EWMu(), covariance_estimator=FrozenEstimator(cov)
        )
        distance = CovarianceDistance(covariance_estimator=prior.covariance_estimator)
        prior.fit(history)
        distance.fit(history)
        np.testing.assert_allclose(cov.covariance_, reference.covariance_)
        assert prior.covariance_estimator_ is distance.covariance_estimator_
        prior.partial_fit(batch, active_mask=mask)
        reference.partial_fit(batch, active_mask=mask)
        distance.fit(batch)
    np.testing.assert_allclose(cov.covariance_, reference.covariance_)
    assert np.isnan(distance.distance_[0, 1])


def test_mixed_frozen_stacking(random_data):
    history, X = np.split(random_data, [25])
    fixed = FrozenEstimator(InverseVolatility().fit(history))
    model = StackingOptimization(
        estimators=[("fixed", fixed), ("equal", EqualWeighted())],
        final_estimator=EqualWeighted(),
        cv=3,
    ).fit(X)
    assert model.named_estimators_["fixed"] is fixed
    np.testing.assert_allclose(model.weights_, (fixed.weights_ + 0.5) / 2)
    with pytest.raises(ValueError, match="frozen"):
        cross_val_predict(fixed, X, cv=3, portfolio_params={"weight_drift": True})


def test_frozen_inner_optimizer_rejected(random_data):
    fixed = FrozenEstimator(EqualWeighted().fit(random_data))
    with pytest.raises(TypeError, match="frozen EqualWeighted"):
        NestedClustersOptimization(inner_estimator=fixed).fit(random_data)


@pytest.mark.parametrize("evaluate", [online_predict, online_score])
@pytest.mark.parametrize("transaction_costs", [0.0, 0.001])
def test_online_evaluation_preserves_frozen_optimizer(
    random_data, evaluate, transaction_costs
):
    history, X = np.split(random_data, [40])
    optimizer = MeanRisk(
        transaction_costs=transaction_costs,
        prior_estimator=EmpiricalPrior(
            mu_estimator=EWMu(), covariance_estimator=EWCovariance()
        ),
    ).fit(history)
    distribution = optimizer.prior_estimator_.return_distribution_
    with pytest.raises(TypeError, match="cannot evaluate a frozen estimator"):
        evaluate(FrozenEstimator(optimizer), X, warmup_size=20, test_size=10)
    assert optimizer.prior_estimator_.return_distribution_ is distribution


def test_online_score_preserves_frozen_covariance(random_data):
    history, X = np.split(random_data, [40])
    estimator = EWCovariance(min_observations=5).fit(history)
    covariance = estimator.covariance_.copy()
    with pytest.raises(TypeError, match="cannot evaluate a frozen estimator"):
        online_score(FrozenEstimator(estimator), X, warmup_size=20, test_size=10)
    np.testing.assert_array_equal(estimator.covariance_, covariance)


def test_sequential_cv_with_frozen_optimizer(random_data):
    history, X = np.split(random_data, [40])
    cv = WalkForward(train_size=20, test_size=10)
    fixed = FrozenEstimator(EqualWeighted().fit(history))
    result = cross_val_predict(fixed, X, cv=cv)
    np.testing.assert_allclose(np.asarray(result), X[20:] @ fixed.weights_)
    optimizer = MeanRisk(transaction_costs=0.001).fit(history)
    for estimator in (
        FrozenEstimator(optimizer),
        make_pipeline(FrozenEstimator(optimizer)),
    ):
        with pytest.raises(ValueError, match=r"previous_weights.*frozen optimizer"):
            cross_val_predict(estimator, X, cv=cv)


def test_frozen_regressor_cannot_supply_each_assets_coefficients(random_data):
    factors = random_data
    loadings = np.array([[1.0, 2.0], [-1.0, 0.5]])
    returns = factors @ loadings.T
    regressor = LinearRegression().fit(factors, returns[:, 0])
    model = LoadingMatrixRegression(linear_regressor=regressor).fit(returns, factors)
    np.testing.assert_allclose(model.loading_matrix_, loadings)
    frozen = FrozenEstimator(regressor)
    with pytest.raises(TypeError, match="frozen LinearRegression"):
        LoadingMatrixRegression(linear_regressor=frozen).fit(returns, factors)
    with pytest.raises(TypeError, match="frozen LinearRegression"):
        ImpliedCovariance(linear_regressor=frozen).fit(
            returns, implied_vol=0.1 + factors
        )


def test_frozen_regressor_cannot_supply_each_dates_coefficients(random_data):
    exposures = random_data.reshape(2, 50, 2)
    coefficients = np.array([[1.0, 2.0], [-1.0, 0.5]])
    returns = (exposures * coefficients[:, None, :]).sum(axis=2)
    regressor = LinearRegression().fit(exposures[0], returns[0])
    model = CSLinearRegressorWrapper(regressor).fit(exposures, returns)
    np.testing.assert_allclose(model.coef_, coefficients)
    with pytest.raises(TypeError, match="frozen regressor"):
        CSLinearRegressorWrapper(FrozenEstimator(regressor)).fit(exposures, returns)


def test_frozen_optimizer_pipeline(random_data):
    history, X = np.split(random_data, [25])
    optimizer = InverseVolatility().fit(history)
    for estimator in (
        FrozenEstimator(make_pipeline(optimizer)),
        make_pipeline(FrozenEstimator(optimizer)),
    ):
        prediction = cross_val_predict(estimator, X, cv=3)
        np.testing.assert_allclose(np.asarray(prediction), X @ optimizer.weights_)
        with pytest.raises(ValueError, match=r"entry_rebalancing_params.*frozen"):
            cross_val_predict(
                estimator, X, entry_rebalancing_params={"previous_weights": None}
            )


def test_frozen_time_series_factor_prior():
    rng = np.random.default_rng(42)
    factors = rng.normal(size=(50, 2))
    X = rng.normal(size=(50, 5))
    factor_prior = FrozenEstimator(EmpiricalPrior().fit(factors))
    model = TimeSeriesFactorModel(factor_prior_estimator=factor_prior).fit(
        X, factors=factors
    )
    assert model.factor_prior_estimator_ is factor_prior


def test_frozen_benchmark_relative_prior(random_data):
    benchmark = random_data @ [0.25, 0.75] + np.random.default_rng(42).normal(
        0, 0.01, len(random_data)
    )
    prior = EmpiricalPrior().fit(random_data - benchmark[:, None])
    model = BenchmarkTracker(prior_estimator=FrozenEstimator(prior))
    reference = BenchmarkTracker().fit(random_data, benchmark)
    np.testing.assert_allclose(
        model.fit(random_data, benchmark).weights_, reference.weights_
    )


def test_frozen_hierarchical_clustering():
    X = np.random.default_rng(42).normal(size=(50, 5))
    distance = CovarianceDistance().fit(X).distance_
    clustering = FrozenEstimator(HierarchicalClustering().fit(distance))
    seriation = HierarchicalSeriation(hierarchical_clustering_estimator=clustering)
    assert seriation.fit(distance).hierarchical_clustering_estimator_ is clustering
