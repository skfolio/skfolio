from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context

from skfolio.moments import (
    ImpliedCovariance,
)
from skfolio.optimization.naive import EqualWeighted, InverseVolatility, Random
from skfolio.prior import EmpiricalPrior, TimeSeriesFactorModel


class TestInverseVolatility:
    def test_fit(self, X, factors):
        model = InverseVolatility()
        model.fit(X)
        assert model.n_features_in_ == X.shape[1]
        np.testing.assert_array_equal(model.feature_names_in_, X.columns)
        np.testing.assert_almost_equal(sum(model.weights_), 1)
        w = 1 / np.std(np.asarray(X), axis=0)
        w /= sum(w)
        np.testing.assert_almost_equal(model.weights_, w)

        model = InverseVolatility(prior_estimator=TimeSeriesFactorModel())
        model.fit(X, factors=factors)

    def test_metadata_routing(self, X, implied_vol):
        with config_context(enable_metadata_routing=True):
            model = InverseVolatility(
                prior_estimator=EmpiricalPrior(
                    covariance_estimator=ImpliedCovariance().set_fit_request(
                        implied_vol=True
                    )
                )
            )

            with pytest.raises(ValueError, match="`implied_vol` cannot be None"):
                model.fit(X)

            model.fit(X, implied_vol=implied_vol)

        assert model.prior_estimator_.covariance_estimator_.r2_scores_.shape == (20,)

    @pytest.mark.parametrize(
        "mu, covariance, investable_mask",
        [
            # Unavailable variance: the whole covariance row is NaN.
            (
                [0.01, 0.02, np.nan, 0.03],
                [
                    [0.10, 0.01, np.nan, 0.02],
                    [0.01, 0.08, np.nan, 0.01],
                    [np.nan, np.nan, np.nan, np.nan],
                    [0.02, 0.01, np.nan, 0.12],
                ],
                [True, True, False, True],
            ),
            # Unavailable expected return with a finite variance.
            (
                [0.01, 0.02, np.nan, 0.03],
                [
                    [0.10, 0.01, 0.00, 0.02],
                    [0.01, 0.08, 0.00, 0.01],
                    [0.00, 0.00, 0.05, 0.00],
                    [0.02, 0.01, 0.00, 0.12],
                ],
                [True, True, False, True],
            ),
            # Single investable asset.
            (
                [np.nan, 0.02, np.nan, np.nan],
                [
                    [np.nan, np.nan, np.nan, np.nan],
                    [np.nan, 0.08, np.nan, np.nan],
                    [np.nan, np.nan, np.nan, np.nan],
                    [np.nan, np.nan, np.nan, np.nan],
                ],
                [False, True, False, False],
            ),
        ],
    )
    def test_non_investable_assets(
        self, fixed_return_distribution_prior, mu, covariance, investable_mask
    ):
        X = pd.DataFrame(
            [
                [0.01, 0.02, np.nan, 0.03],
                [0.02, 0.01, np.nan, 0.01],
                [0.00, 0.03, 0.01, 0.02],
                [0.01, 0.01, 0.02, 0.04],
            ],
            columns=["A", "B", "C", "D"],
        )
        investable_mask = np.array(investable_mask)
        model = InverseVolatility(
            prior_estimator=fixed_return_distribution_prior(
                mu=mu, covariance=covariance
            )
        )
        model.fit(X)

        np.testing.assert_array_equal(model.investable_mask_, investable_mask)
        w = 1 / np.sqrt(np.diag(np.asarray(covariance))[investable_mask])
        expected = np.zeros(X.shape[1])
        expected[investable_mask] = w / w.sum()
        np.testing.assert_allclose(model.weights_, expected)

        portfolio = model.predict(X)
        np.testing.assert_allclose(
            portfolio.returns,
            X.to_numpy()[:, investable_mask] @ expected[investable_mask],
        )


class TestEqualWeighted:
    def test_fit(self, X):
        model = EqualWeighted()
        model.fit(X)
        weights = model.weights_
        np.testing.assert_almost_equal(sum(weights), 1)
        w = 1 / X.shape[1]
        np.testing.assert_almost_equal(weights, w)


class TestRandom:
    def test_fit(self, X):
        model = Random()
        weights = model.fit(X).weights_
        np.testing.assert_almost_equal(sum(weights), 1)
