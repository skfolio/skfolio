from __future__ import annotations

import numpy as np
import pytest
import sklearn as sk
import sklearn.utils.metadata_routing as skm
from sklearn.exceptions import UnsetMetadataPassedError

from skfolio import RiskMeasure
from skfolio.distribution import Gaussian, GaussianCopula, VineCopula
from skfolio.moments import EmpiricalCovariance, ImpliedCovariance
from skfolio.optimization import MeanRisk
from skfolio.prior import (
    BasePrior,
    EmpiricalPrior,
    EntropyPooling,
    OpinionPooling,
    ReturnDistribution,
    SyntheticData,
    TimeSeriesFactorModel,
)


def test_validate_estimators_empty(X):
    model = OpinionPooling(estimators=[])
    with pytest.raises(ValueError, match="Invalid 'estimators' attribute"):
        model.fit(X)


def test_validate_opinion_probabilities_defaults(X):
    model1 = EntropyPooling()
    model2 = EntropyPooling()
    model = OpinionPooling(estimators=[("expert_1", model1), ("expert_2", model2)])
    # internal opinion_probabilities_ set after fit
    model.fit(X)
    assert np.allclose(model.opinion_probabilities_, [0.5, 0.5])


@pytest.mark.parametrize(
    "probs,match",
    [
        ([1.0, 1.0], "must sum to at most 1"),
        ([0.6, 0.400011], "must sum to at most 1"),
        ([-0.1, 0.1], "must be between 0 and 1"),
        ([np.nan, 0.5], "must be between 0 and 1"),
        ([np.inf, 0.0], "must be between 0 and 1"),
        ([0.6], "does not match number of estimators"),
    ],
)
def test_validate_opinion_probabilities_errors(X, probs, match):
    model1 = EntropyPooling()
    model2 = EntropyPooling()
    with pytest.raises(ValueError, match=match):
        model = OpinionPooling(
            estimators=[("expert_1", model1), ("expert_2", model2)],
            opinion_probabilities=probs,
        )
        model.fit(X)


@pytest.mark.parametrize(
    "probs",
    [[0.33, 0.56, 0.11], [0.5, 0.3, 0.2 - 1e-7], np.array([1, 0, 0])],
)
def test_opinion_probabilities_close_to_one(X, probs):
    # The first sum is one ulp above one and the second is 1e-7 below one.
    model = OpinionPooling(
        estimators=[
            ("expert_1", EntropyPooling(mean_views=["AAPL >= 0.04"])),
            ("expert_2", EntropyPooling(mean_views=["AAPL <= -0.01"])),
            ("expert_3", EntropyPooling(mean_views=["BAC <= 0.00"])),
        ],
        opinion_probabilities=probs,
        divergence_penalty=1.0,
    )
    model.fit(X)
    assert model.opinion_probabilities_.shape == (3,)
    np.testing.assert_almost_equal(model.opinion_probabilities_.sum(), 1.0)


def test_opinion_probabilities_not_modified(X):
    probs = np.array([0.5, 0.5])
    model = OpinionPooling(
        estimators=[
            ("expert_1", EntropyPooling(mean_views=["AAPL >= 0.04"])),
            ("expert_2", EntropyPooling(mean_views=["AAPL <= -0.01"])),
        ],
        opinion_probabilities=probs,
        divergence_penalty=1.0,
    )
    model.fit(X)
    np.testing.assert_array_equal(probs, [0.5, 0.5])


def test_prior_error(X):
    model1 = EntropyPooling(prior_estimator=EmpiricalPrior())
    model2 = EntropyPooling()
    with pytest.raises(
        ValueError, match="Cannot set `prior_estimator` on individual estimators"
    ):
        model = OpinionPooling(
            estimators=[("expert_1", model1), ("expert_2", model2)],
        )
        model.fit(X)


@pytest.mark.parametrize("is_linear_pooling", [True, False])
@pytest.mark.parametrize("divergence_penalty", [0.0, 1.0, 10, 100])
@pytest.mark.parametrize("prior_estimator", [None, EmpiricalPrior()])
def test_no_views(X, is_linear_pooling, divergence_penalty, prior_estimator):
    model1 = EntropyPooling()
    model2 = EntropyPooling()

    model = OpinionPooling(
        estimators=[("expert_1", model1), ("expert_2", model2)],
        opinion_probabilities=[0.5, 0.2],
        is_linear_pooling=is_linear_pooling,
        divergence_penalty=divergence_penalty,
        prior_estimator=prior_estimator,
    )
    model.fit(X)
    np.testing.assert_almost_equal(
        model.return_distribution_.sample_weight, np.ones(len(X)) / len(X)
    )


@pytest.mark.parametrize("is_linear_pooling", [True, False])
@pytest.mark.parametrize(
    "divergence_penalty,opinion_probabilities,expected",
    [
        (0.0, [0.5, 0.2, 0.05], [0.5, 0.2, 0.05, 0.25]),
        (1.0, [0.5, 0.2, 0.05], [0.51924177, 0.17172076, 0.05138454, 0.25765294]),
        (10.0, [0.5, 0.2, 0.05], [0.61990552, 0.03700985, 0.05584107, 0.28724355]),
        (1000, [0.5, 0.2, 0.05], [9.9974916e-01, 0.0, 2.90e-06, 2.4793569e-04]),
        (0.0, [0.5, 0.2, 0.3], [0.5, 0.2, 0.3]),
        (1.0, [0.5, 0.2, 0.3], [0.5190896, 0.1721879, 0.3087225]),
    ],
)
def test_opinion_probabilities(
    X, is_linear_pooling, divergence_penalty, opinion_probabilities, expected
):
    model1 = EntropyPooling(mean_views=["AAPL >= 0.04"])
    model2 = EntropyPooling(mean_views=["AAPL <= -0.01"])
    model3 = EntropyPooling(mean_views=["BAC <= 0.00"])

    model = OpinionPooling(
        estimators=[("expert_1", model1), ("expert_2", model2), ("expert_3", model3)],
        opinion_probabilities=opinion_probabilities,
        is_linear_pooling=is_linear_pooling,
        divergence_penalty=divergence_penalty,
    )
    model.fit(X)
    np.testing.assert_almost_equal(model.opinion_probabilities_.sum(), 1.0)
    np.testing.assert_almost_equal(model.opinion_probabilities_, expected)


@pytest.mark.parametrize(
    "is_linear_pooling,expected",
    [
        (True, [0.00017604, 0.00020895, 0.00016989, 0.00021431, 0.00016671]),
        (False, [1.46e-06, 3.42e-06, 4.08e-06, 0.000276901, 2.40e-06]),
    ],
)
def test_is_linear_pooling(X, is_linear_pooling, expected):
    model1 = EntropyPooling(mean_views=["AAPL >= 0.04"])
    model2 = EntropyPooling(mean_views=["AAPL <= -0.01"])
    model3 = EntropyPooling(solver="CLARABEL", variance_views=["BAC <= 0.000001"])

    model = OpinionPooling(
        estimators=[("expert_1", model1), ("expert_2", model2), ("expert_3", model3)],
        opinion_probabilities=[0.5, 0.2, 0.3],
        is_linear_pooling=is_linear_pooling,
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight

    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(sw.sum(), 1.0)

    np.testing.assert_almost_equal(sw[:5], expected, 5)


def test_factor_model(X, factors):
    view_1 = EntropyPooling(mean_views=["QUAL >= 0.04"])
    view_2 = EntropyPooling(mean_views=["QUAL <= -0.01"])

    opinion = OpinionPooling(
        estimators=[("expert_1", view_1), ("expert_2", view_2)],
        opinion_probabilities=[0.5, 0.2],
    )
    model = TimeSeriesFactorModel(factor_prior_estimator=opinion)

    model.fit(X, factors=factors)

    sw = model.return_distribution_.sample_weight
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)


def test_factor_synthetic_data(X, factors):
    factor_synth = SyntheticData(
        n_samples=10_000,
        distribution_estimator=VineCopula(
            log_transform=True,
            marginal_candidates=[Gaussian()],
            copula_candidates=[GaussianCopula()],
        ),
    )
    view_1 = EntropyPooling(mean_views=["QUAL >= 0.004"])
    view_2 = EntropyPooling(mean_views=["QUAL <= -0.001"])

    opinion = OpinionPooling(
        estimators=[("expert_1", view_1), ("expert_2", view_2)],
        opinion_probabilities=[0.5, 0.2],
        prior_estimator=factor_synth,
    )

    model = TimeSeriesFactorModel(factor_prior_estimator=opinion)
    model.fit(X, factors=factors)

    sw = model.return_distribution_.sample_weight
    assert np.all(sw >= 0)
    np.testing.assert_almost_equal(np.sum(sw), 1, 8)


class _FixedSampleWeightPrior(BasePrior):
    def __init__(self, sample_weight=None):
        self.sample_weight = sample_weight

    def fit(self, X, y=None):
        arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        sw = np.asarray(self.sample_weight, dtype=float)
        mu = np.average(arr, axis=0, weights=sw)
        cov = np.cov(arr, rowvar=False, aweights=sw)
        self.return_distribution_ = ReturnDistribution(
            mu=mu, covariance=cov, returns=arr, sample_weight=sw
        )
        return self


@pytest.mark.parametrize(
    "opinion_probabilities,divergence_penalty",
    [
        ([1.0, 0.0], 0.0),
        ([1.0, 0.0], 0.5),
        ([0.7, 0.3], 5000.0),
        ([0.7, 0.3], 20_000.0),
    ],
)
def test_logarithmic_pooling_zero_opinion_probability_with_zero_sample_weights(
    X, opinion_probabilities, divergence_penalty
):
    n_obs = len(X)
    sw_active = np.arange(n_obs, dtype=float)
    sw_active /= sw_active.sum()
    sw_inactive = np.zeros(n_obs)
    sw_inactive[: n_obs // 2] = 1.0 / (n_obs // 2)

    model = OpinionPooling(
        estimators=[
            ("active", _FixedSampleWeightPrior(sw_active)),
            ("inactive", _FixedSampleWeightPrior(sw_inactive)),
        ],
        opinion_probabilities=opinion_probabilities,
        is_linear_pooling=False,
        divergence_penalty=divergence_penalty,
    )
    model.fit(X)
    sw = model.return_distribution_.sample_weight
    assert np.all(np.isfinite(sw))
    np.testing.assert_allclose(model.opinion_probabilities_, [1.0, 0.0])
    assert model.opinion_probabilities_[1] == 0.0
    assert sw[0] == 0.0
    np.testing.assert_allclose(sw, sw_active)


def test_optimization(X):
    views_1 = EntropyPooling(mean_views=["AAPL >= 0.004"])
    views_2 = EntropyPooling(mean_views=["AAPL <= -0.001"])

    opinion = OpinionPooling(
        estimators=[("expert_1", views_1), ("expert_2", views_2)],
        opinion_probabilities=[0.5, 0.2],
    )

    model = MeanRisk(prior_estimator=opinion, risk_measure=RiskMeasure.CVAR)
    model.fit(X)
    np.testing.assert_almost_equal(
        model.weights_,
        [
            0.0021,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0165,
            0.11468,
            0.0,
            0.15727,
            0.00624,
            0.10974,
            0.0,
            0.0,
            0.15651,
            0.20453,
            0.01889,
            0.0,
            0.19845,
            0.01509,
        ],
        5,
    )


def test_named_estimators_and_params():
    model1 = EntropyPooling()
    model2 = EntropyPooling()
    model = OpinionPooling(estimators=[("expert_1", model1), ("expert_2", model2)])

    named = model.named_estimators
    assert named["expert_1"] is model1
    assert named["expert_2"] is model2

    assert model.set_params(expert_1__mean_views=["AAPL == 0.01"]) is model
    assert model.get_params()["expert_1__mean_views"] == ["AAPL == 0.01"]
    assert model1.mean_views == ["AAPL == 0.01"]


@pytest.mark.parametrize("is_linear_pooling", [True, False])
def test_single_asset(X, is_linear_pooling):
    X = X[["AAPL"]]
    model = OpinionPooling(
        estimators=[
            ("expert_1", EntropyPooling(mean_views=["AAPL == 0.002"])),
            ("expert_2", EntropyPooling(mean_views=["AAPL == 0.0005"])),
        ],
        is_linear_pooling=is_linear_pooling,
    )
    model.fit(X)
    return_distribution = model.return_distribution_
    sw = return_distribution.sample_weight
    returns = X.to_numpy()[:, 0]
    mean = sw @ returns
    expected_variance = sw @ (returns - mean) ** 2 / (1 - sw @ sw)

    assert return_distribution.covariance.shape == (1, 1)
    np.testing.assert_almost_equal(return_distribution.mu, [mean])
    np.testing.assert_almost_equal(
        return_distribution.covariance, [[expected_variance]]
    )


def test_get_metadata_routing():
    model = OpinionPooling(
        estimators=[("expert_1", EntropyPooling()), ("expert_2", EntropyPooling())],
        prior_estimator=EmpiricalPrior(),
    )
    router = model.get_metadata_routing()
    assert isinstance(router, skm.MetadataRouter)
    assert "prior_estimator" in dict(router)
    assert isinstance(
        OpinionPooling(estimators=None).get_metadata_routing(), skm.MetadataRouter
    )


def test_metadata_routing_to_prior_estimator(X_medium, factors_medium):
    with sk.config_context(enable_metadata_routing=True):
        with pytest.raises(UnsetMetadataPassedError):
            OpinionPooling(
                estimators=[("expert_1", EntropyPooling())],
                prior_estimator=EmpiricalPrior(
                    covariance_estimator=ImpliedCovariance()
                ),
            ).fit(X_medium, implied_vol=X_medium)

        factor_op = OpinionPooling(
            estimators=[
                ("expert_1", EntropyPooling(mean_views=["AAPL >= 0.002"])),
                ("expert_2", EntropyPooling()),
            ],
            prior_estimator=TimeSeriesFactorModel(),
        )
        factor_op.fit(X_medium, factors=factors_medium)
        expected_tsfm = TimeSeriesFactorModel().fit(X_medium, factors=factors_medium)
        assert factor_op.prior_estimator_.return_distribution_.factor_model is not None
        np.testing.assert_allclose(
            factor_op.prior_estimator_.return_distribution_.covariance,
            expected_tsfm.return_distribution_.covariance,
        )

        mean_risk = MeanRisk(prior_estimator=factor_op)
        mean_risk.fit(X_medium, factors=factors_medium)
        assert np.isfinite(mean_risk.weights_).all()

        sw = np.linspace(1.0, 2.0, len(X_medium))
        weighted_prior = EmpiricalPrior(
            covariance_estimator=EmpiricalCovariance().set_fit_request(
                sample_weight=True
            )
        )
        weighted_op = OpinionPooling(
            estimators=[
                ("expert_1", EntropyPooling(mean_views=["AAPL >= 0.002"])),
                ("expert_2", EntropyPooling()),
            ],
            prior_estimator=weighted_prior,
        )
        weighted_op.fit(X_medium, sample_weight=sw)
        expected_prior = sk.clone(weighted_prior).fit(X_medium, sample_weight=sw)
        np.testing.assert_allclose(
            weighted_op.prior_estimator_.return_distribution_.covariance,
            expected_prior.return_distribution_.covariance,
        )


def test_estimator_without_sample_weight_raises(X):
    model = OpinionPooling(
        estimators=[("expert_1", EmpiricalPrior()), ("expert_2", EntropyPooling())]
    )
    with pytest.raises(
        ValueError,
        match=r"Estimator `EmpiricalPrior` did not produce a "
        r"`return_distribution_\.sample_weight`",
    ):
        model.fit(X)


def test_negative_divergence_penalty_raises(X):
    model = OpinionPooling(
        estimators=[("expert_1", EntropyPooling()), ("expert_2", EntropyPooling())],
        divergence_penalty=-1.0,
    )
    with pytest.raises(ValueError, match="`divergence_penalty` cannot be negative"):
        model.fit(X)


@pytest.mark.parametrize("is_linear_pooling", [True, False])
@pytest.mark.parametrize("divergence_penalty", [0.0, 1.0])
@pytest.mark.parametrize("opinion_probabilities", [None, [0.4], [0.0]])
def test_weighted_prior_is_kept_without_views(
    X, is_linear_pooling, divergence_penalty, opinion_probabilities
):
    # An opinion without views, and any leftover mass, must return the prior
    # distribution and not a uniform distribution over the prior scenarios.
    prior = EntropyPooling(mean_views=["AMD == 0.005"])
    model = OpinionPooling(
        estimators=[("expert_1", EntropyPooling())],
        opinion_probabilities=opinion_probabilities,
        prior_estimator=prior,
        is_linear_pooling=is_linear_pooling,
        divergence_penalty=divergence_penalty,
    )
    model.fit(X)
    prior_sample_weight = sk.clone(prior).fit(X).return_distribution_.sample_weight
    np.testing.assert_allclose(
        model.return_distribution_.sample_weight, prior_sample_weight, atol=1e-12
    )
    amd = X.columns.get_loc("AMD")
    np.testing.assert_allclose(model.return_distribution_.mu[amd], 0.005, atol=1e-6)


def test_views_are_applied_to_weighted_prior(X):
    # A single opinion with probability one must equal the same views applied
    # directly on top of the common prior.
    prior = EntropyPooling(mean_views=["AMD == 0.005"])
    expert = EntropyPooling(mean_views=["JNJ == 0.001"])
    model = OpinionPooling(estimators=[("expert_1", expert)], prior_estimator=prior)
    model.fit(X)

    expected = EntropyPooling(prior_estimator=prior, mean_views=["JNJ == 0.001"]).fit(X)
    np.testing.assert_allclose(
        model.return_distribution_.sample_weight,
        expected.return_distribution_.sample_weight,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        model.return_distribution_.mu, expected.return_distribution_.mu, atol=1e-10
    )
    assert expected.relative_entropy_ < 1e-2
    # The relative entropy of the expert is measured against the prior
    assert model.estimators_[0].relative_entropy_ == pytest.approx(
        expected.relative_entropy_
    )


def test_concentrated_weighted_prior(X):
    # Prior with a dominant scenario (extreme view): its largest probability is
    # more than 50 times the uniform one.
    prior = EntropyPooling(mean_views=["AMD == 0.03"])
    prior_sample_weight = sk.clone(prior).fit(X).return_distribution_.sample_weight
    assert prior_sample_weight.max() > 50 / len(X)
    for is_linear_pooling in [True, False]:
        model = OpinionPooling(
            estimators=[
                ("expert_1", EntropyPooling(mean_views=["JNJ >= prior(JNJ)"])),
                ("expert_2", EntropyPooling()),
            ],
            opinion_probabilities=[0.3, 0.3],
            prior_estimator=prior,
            is_linear_pooling=is_linear_pooling,
        )
        model.fit(X)
        sample_weight = model.return_distribution_.sample_weight
        assert np.all(np.isfinite(sample_weight))
        assert sample_weight.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(sample_weight, prior_sample_weight, atol=1e-6)
