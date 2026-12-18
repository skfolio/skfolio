from __future__ import annotations

import numpy as np
import pytest
import scipy.stats as st
from sklearn import config_context

from skfolio.moments import ImpliedCovariance
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.prior import EmpiricalPrior
from skfolio.uncertainty_set import (
    EmpiricalCovarianceUncertaintySet,
    EmpiricalMuUncertaintySet,
    UncertaintySetShape,
)


class TestEmpiricalMuUncertaintySet:
    def test_fit(self, X):
        model = EmpiricalMuUncertaintySet()
        model.fit(X)
        w = np.array(
            [
                0.77788332,
                0.85449662,
                0.79007352,
                0.03013433,
                0.16967223,
                0.80579971,
                0.25336184,
                0.11030346,
                0.11823236,
                0.94095405,
                0.22376926,
                0.86762532,
                0.98096903,
                0.30642242,
                0.94903522,
                0.49107811,
                0.64132217,
                0.67429886,
                0.01153626,
                0.98177423,
            ]
        )
        c1 = model.uncertainty_set_.radius * np.linalg.norm(
            model.uncertainty_set_.geometry @ w, 2
        )
        np.testing.assert_almost_equal(c1, 0.007086160726324358)

        np.testing.assert_almost_equal(model.uncertainty_set_.radius, 5.604501123581913)
        np.testing.assert_almost_equal(
            (model.uncertainty_set_.geometry @ model.uncertainty_set_.geometry.T)[
                :10, :10
            ],
            np.array(
                [
                    [
                        1.48851935e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        6.15255522e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        1.73617772e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        2.71863454e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        1.59398354e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        2.13290775e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        1.03923694e-07,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        5.78584708e-08,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        1.33088061e-07,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        5.92709773e-08,
                    ],
                ]
            ),
        )

        model = EmpiricalMuUncertaintySet(diagonal=False)
        model.fit(X)

    def test_metadata_routing(self, X, implied_vol):
        with config_context(enable_metadata_routing=True):
            model = EmpiricalMuUncertaintySet(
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

    def test_n_eff(self, X):
        ref = EmpiricalMuUncertaintySet()
        ref.fit(X)
        assert ref.n_eff_ == len(X)

        model = EmpiricalMuUncertaintySet(n_eff=10)
        model.fit(X)
        assert model.n_eff_ == 10

        assert not np.allclose(
            ref.uncertainty_set_.geometry, model.uncertainty_set_.geometry
        )

    @pytest.mark.parametrize(
        ("shape", "expected_norm", "expected_dual_norm"),
        [
            (UncertaintySetShape.ELLIPSOIDAL, 2.0, 2.0),
            (UncertaintySetShape.BOX, np.inf, 1.0),
            (UncertaintySetShape.DIAMOND, 1.0, np.inf),
        ],
    )
    @pytest.mark.parametrize("diagonal", [True, False])
    def test_shapes_and_mean_risk_integration(
        self, X, shape, expected_norm, expected_dual_norm, diagonal
    ):
        n_assets = X.shape[1]
        beta = 0.95
        model = EmpiricalMuUncertaintySet(
            confidence_level=beta, diagonal=diagonal, shape=shape
        ).fit(X)
        u = model.uncertainty_set_

        assert u.norm == expected_norm
        assert u.dual_norm == expected_dual_norm
        assert u.geometry.shape == (n_assets, n_assets)

        if shape is UncertaintySetShape.ELLIPSOIDAL:
            expected_radius = np.sqrt(st.chi2.ppf(beta, df=n_assets))
        elif shape is UncertaintySetShape.BOX:
            expected_radius = st.norm.ppf((1.0 + beta ** (1.0 / n_assets)) / 2.0)
        else:
            mean_l1 = n_assets * np.sqrt(2.0 / np.pi)
            var_l1 = n_assets * (1.0 - 2.0 / np.pi)
            expected_radius = st.gamma.ppf(
                beta, a=(mean_l1**2) / var_l1, scale=var_l1 / mean_l1
            )
        np.testing.assert_allclose(u.radius, expected_radius, rtol=1e-12)

        opt = MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
            mu_uncertainty_set_estimator=EmpiricalMuUncertaintySet(
                confidence_level=beta, diagonal=diagonal, shape=shape
            ),
        ).fit(X)
        assert np.all(np.isfinite(opt.weights_))
        np.testing.assert_allclose(np.sum(opt.weights_), 1.0, atol=1e-5)

        w = opt.weights_
        expected_penalty = u.radius * np.linalg.norm(
            u.geometry.T @ w, ord=expected_dual_norm
        )
        assert expected_penalty > 0

    def test_single_asset_shapes_agree(self, X):
        X_single = X.iloc[:, :1]
        ellip = EmpiricalMuUncertaintySet(shape=UncertaintySetShape.ELLIPSOIDAL).fit(
            X_single
        )
        box = EmpiricalMuUncertaintySet(shape=UncertaintySetShape.BOX).fit(X_single)
        diamond = EmpiricalMuUncertaintySet(shape=UncertaintySetShape.DIAMOND).fit(
            X_single
        )

        np.testing.assert_allclose(
            box.uncertainty_set_.radius, ellip.uncertainty_set_.radius, rtol=1e-12
        )
        np.testing.assert_allclose(
            diamond.uncertainty_set_.radius, ellip.uncertainty_set_.radius, rtol=1e-12
        )
        np.testing.assert_array_equal(
            box.uncertainty_set_.geometry, ellip.uncertainty_set_.geometry
        )
        np.testing.assert_array_equal(
            diamond.uncertainty_set_.geometry, ellip.uncertainty_set_.geometry
        )

    def test_invalid_shape_and_confidence_level(self, X):
        with pytest.raises(TypeError, match="`shape` must be an `UncertaintySetShape`"):
            EmpiricalMuUncertaintySet(shape="box").fit(X)  # type: ignore[arg-type]

        for bad_level in [0.0, 1.0, -0.5, 1.5, True]:
            with pytest.raises(
                ValueError, match="`confidence_level` must be a float in \\(0, 1\\)"
            ):
                EmpiricalMuUncertaintySet(confidence_level=bad_level).fit(X)


class TestEmpiricalCovarianceUncertaintySet:
    def test_fit(self, X):
        model = EmpiricalCovarianceUncertaintySet()
        model.fit(X)
        np.testing.assert_almost_equal(model.uncertainty_set_.radius, 21.15732657569969)
        np.testing.assert_almost_equal(
            (model.uncertainty_set_.geometry @ model.uncertainty_set_.geometry.T)[
                :10, :10
            ],
            np.array(
                [
                    [
                        1.00282123e-10,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        2.07250009e-10,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        5.84834814e-11,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        9.15777287e-11,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        5.36936429e-11,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        7.18474089e-11,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        3.50068966e-11,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        1.94897375e-11,
                        0.00000000e00,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        4.48309701e-11,
                        0.00000000e00,
                    ],
                    [
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        0.00000000e00,
                        1.99655430e-11,
                    ],
                ]
            ),
            9,
        )

        model = EmpiricalCovarianceUncertaintySet(diagonal=False)
        model.fit(X)

    def test_metadata_routing(self, X, implied_vol):
        with config_context(enable_metadata_routing=True):
            model = EmpiricalCovarianceUncertaintySet(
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

    def test_n_eff(self, X):
        ref = EmpiricalCovarianceUncertaintySet()
        ref.fit(X)
        assert ref.n_eff_ == len(X)

        model = EmpiricalCovarianceUncertaintySet(n_eff=10)
        model.fit(X)
        assert model.n_eff_ == 10

        assert not np.allclose(
            ref.uncertainty_set_.geometry, model.uncertainty_set_.geometry
        )
