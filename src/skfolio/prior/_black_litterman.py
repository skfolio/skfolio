"""Black & Litterman estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# Riskfolio-Lib, Copyright (c) 2020-2023, Dany Cajas, Licensed under BSD 3 clause.
# PyPortfolioOpt, Copyright (c) 2018 Robert Andrew Martin, Licensed under MIT Licence.

from __future__ import annotations

from typing import Any

import numpy as np
import sklearn.utils.metadata_routing as skm
import sklearn.utils.validation as skv

import skfolio.typing as skt
from skfolio.moments import EquilibriumMu
from skfolio.prior._base import BasePrior
from skfolio.prior._empirical import EmpiricalPrior
from skfolio.prior._model import ReturnDistribution
from skfolio.typing import ArrayLike, FloatArray, StrArray
from skfolio.utils.equations import equations_to_matrix
from skfolio.utils.tools import check_estimator, input_to_array

# Zero confidence implies infinite view uncertainty: alpha = 1 / confidence - 1.
# Approximating zero confidence with 1e-16 keeps the uncertainty finite
# while giving the view negligible influence on the posterior.
_ZERO_CONFIDENCE_EPSILON = 1e-16


class BlackLitterman(BasePrior):
    r"""Black & Litterman estimator.

    The Black & Litterman model [1]_ takes a Bayesian approach by using a prior estimate
    of the expected asset returns and covariance matrix, which are updated using the
    analyst views to get a posterior estimate.

    Parameters
    ----------
    views : array-like of floats of shape (n_views,)
        The analyst views about the expected asset returns.
        The views must match the following patterns:

            * Absolute view: "asset_i = a"
            * Relative view: "asset_i - asset_j = b"

        With "asset_i" and "asset_j" the assets names and "a" and "b" the analyst views
        about the expected asset returns expressed in the same frequency as the
        returns `X`.

        For example:

            * "SPX = 0.00015" --> the SPX will have a daily expected return of 0.015%
            * "SX5E - TLT = 0.00039" --> the SX5E will outperform the TLT by a daily expected return of 0.039%
            * "SX5E - SPX = -0.0002" --> the SX5E will underperform the SPX by a daily expected return of 0.02%
            * "Equity = 0.00010" --> the sum of Equity assets will have a daily expected return of 0.01%
            * "Europe - US = 0.0004" --> the sum of European assets will outperform the sum of US assets by a daily expected return of 0.04%

    groups : dict[str, list[str]] or array-like of strings of shape (n_groups, n_assets), optional
        The assets groups to be referenced in `views`.
        If a dictionary is provided, its (key/value) pair must be the
        (asset name/asset groups) and the input `X` of the `fit` method must be a
        DataFrame with the assets names in columns.

        For example:

            * groups = {"SX5E": ["Equity", "Europe"], "SPX": ["Equity", "US"], "TLT": ["Bond", "US"]}
            * groups = [["Equity", "Equity", "Bond"], ["Europe", "US", "US"]]

    prior_estimator : BasePrior, optional
        The assets' :ref:`prior estimator <prior>`. It is used to estimate
        the :class:`~skfolio.prior.ReturnDistribution` containing estimates of
        expected asset returns, covariance matrix, returns, and optional sample
        weights.
        The default (`None`) is to use `EmpiricalPrior(mu_estimator=EquilibriumMu())`.

    tau : float, default=0.05
        Scaling factor :math:`\tau > 0` for the uncertainty of the prior expected
        returns (:math:`\tau \Sigma`). It scales the estimation uncertainty added to
        the prior covariance matrix and leaves the posterior expected returns
        unchanged. Use `view_confidences` to control view weights. The default value
        is `0.05`. Other common values in the literature are `1.0` or
        `1 / n_observations`.

    view_confidences : array-like of floats of shape (n_views,), optional
        Instead of using a diagonal uncertainty matrix (Omega) proportional to the prior
        covariance matrix, you can provide the vector of view confidences (between 0
        and 1) as described in Idzorek's method [2]_.

    risk_free_rate : float, default=0.0
        Risk-free rate added to the posterior expected returns, expressed in the same
        frequency as the returns `X`. The default value is `0.0`.

    Attributes
    ----------
    return_distribution_ : ReturnDistribution
        Fitted :class:`~skfolio.prior.ReturnDistribution` to be used by the optimization
        estimators. `mu` and `covariance` contain the posterior Black & Litterman
        moments, while `returns` and `sample_weight` are forwarded unchanged from
        `prior_estimator_`. Risk measures computed from `returns` (such as CVaR, EVaR,
        or CDaR) therefore depend on the prior distribution rather than `views`. To
        apply views to scenario-based risk measures, use
        :class:`~skfolio.prior.EntropyPooling`.

    groups_ : ndarray of shape(n_groups, n_assets)
        Assets names and groups converted to an 2D array.

    views_ : ndarray of shape (n_views,)
        The analyst views converted to a ndarray of floats.

    picking_matrix_ : ndarray of shape (n_views, n_assets)
        Picking matrix computed from the views and assets names/groups.

    prior_estimator_ : BasePrior
        Fitted `prior_estimator`.

    n_features_in_ : int
       Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
       Names of features seen during `fit`. Defined only when `X`
       has feature names that are all strings.

    References
    ----------
    .. [1]  "Combining investor views with market equilibrium",
        The Journal of Fixed Income,
        Fischer Black and Robert Litterman, 1991.

    .. [2]  "A step-by-step guide to the Black-Litterman model : Incorporating
        user-specified confidence",
        Forecasting Expected Returns in the Financial Markets,
        Idzorek T, 2007.
    """

    groups_: StrArray
    views_: FloatArray
    picking_matrix_: FloatArray
    prior_estimator_: skt.Estimator[BasePrior]
    n_features_in_: int
    feature_names_in_: StrArray

    def __init__(
        self,
        views: ArrayLike,
        groups: dict[str, list[str]] | ArrayLike | None = None,
        prior_estimator: skt.Estimator[BasePrior] | None = None,
        tau: float = 0.05,
        view_confidences: ArrayLike | None = None,
        risk_free_rate: float = 0,
    ) -> None:
        self.views = views
        self.groups = groups
        self.prior_estimator = prior_estimator
        self.tau = tau
        self.view_confidences = view_confidences
        self.risk_free_rate = risk_free_rate

    def get_metadata_routing(self) -> skm.MetadataRouter:
        """Get metadata routing for this estimator.

        Routes metadata passed to `fit` to the `fit` method of `prior_estimator`.

        Returns
        -------
        routing : MetadataRouter
            Metadata routing configuration.
        """
        router = skm.MetadataRouter(owner=self.__class__.__name__).add(
            prior_estimator=self.prior_estimator,
            method_mapping=skm.MethodMapping().add(caller="fit", callee="fit"),
        )
        return router

    def fit(self, X: ArrayLike, y: None = None, **fit_params: Any) -> BlackLitterman:
        """Fit the Black & Litterman estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : Ignored
            Not used, present for API consistency by convention.

        **fit_params : dict
            Parameters to pass to the underlying estimators.
            Only available if `enable_metadata_routing=True`, which can be
            set by using `sklearn.set_config(enable_metadata_routing=True)`.
            See :ref:`Metadata Routing User Guide <metadata_routing>` for
            more details.

        Returns
        -------
        self : BlackLitterman
            Fitted estimator.
        """
        routed_params = skm.process_routing(self, "fit", **fit_params)

        self.prior_estimator_ = check_estimator(
            self.prior_estimator,
            default=EmpiricalPrior(mu_estimator=EquilibriumMu()),
            check_type=BasePrior,
        )
        # fitting prior estimator
        self.prior_estimator_.fit(X, y, **routed_params.prior_estimator.fit)

        prior_dist = self.prior_estimator_.return_distribution_
        prior_mu = prior_dist.mu
        prior_covariance = prior_dist.covariance
        prior_returns = prior_dist.returns

        # we validate after all models have been fitted to keep features names
        # information.
        skv.validate_data(self, X)

        n_assets = prior_returns.shape[1]
        views = np.asarray(self.views)
        if views.ndim != 1:
            raise ValueError(f"`views` must be a 1D array, got a {views.ndim}D array.")
        if self.groups is None:
            if not hasattr(self, "feature_names_in_"):
                raise ValueError(
                    "You must provide either `groups`"
                    " or `X` as a DataFrame with asset names in columns"
                )
            self.groups_ = np.asarray([self.feature_names_in_])
        else:
            self.groups_ = input_to_array(
                items=self.groups,
                n_assets=n_assets,
                fill_value="",
                dim=2,
                assets_names=(
                    self.feature_names_in_
                    if hasattr(self, "feature_names_in_")
                    else None
                ),
                name="groups",
            )
            if hasattr(self, "feature_names_in_") and not isinstance(self.groups, dict):
                # Add the asset names as the first level, as for a dict.
                names = self.feature_names_in_
                is_names = np.all(self.groups_.astype(str) == names, axis=1)
                self.groups_ = np.vstack([names, self.groups_[~is_names]])
        self.picking_matrix_, self.views_, a_ineq, _ = equations_to_matrix(
            groups=self.groups_,
            equations=views,
            sum_to_one=True,
            raise_if_group_missing=True,
            names=("groups", "views"),
        )

        if len(a_ineq) != 0:
            raise ValueError("Inequalities (<=, >=) are not supported in views")

        if self.view_confidences is None:
            omega = np.diag(
                np.diag(
                    self.tau
                    * self.picking_matrix_
                    @ prior_covariance
                    @ self.picking_matrix_.T
                )
            )
        else:
            # Idzorek's method using Jay Walters closed form solution
            view_confidences = np.asarray(self.view_confidences, dtype=float)
            if np.any(view_confidences < 0) or np.any(view_confidences > 1):
                raise ValueError(
                    "all values of view_confidences must be between 0 and 1"
                )
            view_confidences = np.where(
                view_confidences == 0, _ZERO_CONFIDENCE_EPSILON, view_confidences
            )
            alphas = 1 / view_confidences - 1
            omega = np.diag(
                np.diag(
                    self.tau
                    * alphas[:, np.newaxis]
                    * self.picking_matrix_
                    @ prior_covariance
                    @ self.picking_matrix_.T
                )
            )

        # solving linear system instead of matrix inversion
        _v = self.tau * prior_covariance @ self.picking_matrix_.T
        _a = self.picking_matrix_ @ _v + omega
        _b = self.views_ - self.picking_matrix_ @ prior_mu
        posterior_mu = prior_mu + _v @ np.linalg.solve(_a, _b) + self.risk_free_rate
        posterior_covariance = (
            prior_covariance
            + self.tau * prior_covariance
            - _v @ np.linalg.solve(_a, _v.T)
        )
        self.return_distribution_ = ReturnDistribution(
            mu=posterior_mu,
            covariance=posterior_covariance,
            returns=prior_returns,
            sample_weight=prior_dist.sample_weight,
        )
        return self
