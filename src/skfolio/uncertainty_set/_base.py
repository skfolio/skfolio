"""Base Uncertainty estimator."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numbers
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import scipy.stats as st
import sklearn.base as skb
import sklearn.utils.metadata_routing as skm
import sklearn.utils.validation as skv

import skfolio.typing as skt
from skfolio.prior import BasePrior
from skfolio.typing import ArrayLike, FloatArray
from skfolio.uncertainty_set._model import (
    CompactCovarianceUncertaintySet,
    UncertaintySet,
    UncertaintySetShape,
)


def _compute_mu_uncertainty_radius_and_norm(
    shape: UncertaintySetShape,
    confidence_level: float,
    n_assets: int,
) -> tuple[float, float]:
    r"""Compute the confidence-calibrated radius and norm for a mu uncertainty set.

    Parameters
    ----------
    shape : UncertaintySetShape
        Canonical shape of the uncertainty ball (`ELLIPSOIDAL`, `BOX`, or `DIAMOND`).

    confidence_level : float
        Confidence level :math:`\beta \in (0, 1)`.

    n_assets : int
        Number of assets :math:`N \ge 1`.

    Returns
    -------
    radius : float
        Radius :math:`\kappa` of the normalized uncertainty ball
        :math:`\lVert u \rVert_p \le \kappa`.

    norm : float
        Norm :math:`p` defining the uncertainty ball (`2.0`, `np.inf`, or `1.0`).
    """
    if not isinstance(shape, UncertaintySetShape):
        raise TypeError("`shape` must be an `UncertaintySetShape`.")

    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, numbers.Real)
        or not 0 < confidence_level < 1
    ):
        raise ValueError("`confidence_level` must be a float in (0, 1).")

    beta = float(confidence_level)
    if shape is UncertaintySetShape.ELLIPSOIDAL:
        radius = float(np.sqrt(st.chi2.ppf(q=beta, df=n_assets)))
    elif shape is UncertaintySetShape.BOX:
        # Exact joint Šidák quantile for max_i |Z_i| with Z ~ N(0, I_N).
        radius = float(st.norm.ppf((1.0 + beta ** (1.0 / n_assets)) / 2.0))
    else:
        # Diamond (L1 ball): exact half-normal quantile for N=1; moment-matched
        # Gamma approximation to sum_i |Z_i| for N >= 2.
        if n_assets == 1:
            radius = float(st.norm.ppf((1.0 + beta) / 2.0))
        else:
            mean_l1 = n_assets * np.sqrt(2.0 / np.pi)
            var_l1 = n_assets * (1.0 - 2.0 / np.pi)
            radius = float(
                st.gamma.ppf(
                    q=beta,
                    a=(mean_l1**2) / var_l1,
                    scale=var_l1 / mean_l1,
                )
            )

    return radius, shape.norm


class BaseMuUncertaintySet(skb.BaseEstimator, ABC):
    """Base class for all Mu Uncertainty Set estimators in `skfolio`.

    Notes
    -----
    All estimators should specify all the parameters that can be set
    at the class level in their `__init__` as explicit keyword
    arguments (no `*args` or `**kwargs`).
    """

    uncertainty_set_: UncertaintySet
    prior_estimator_: skt.Estimator[BasePrior]

    @abstractmethod
    def __init__(self, prior_estimator: skt.Estimator[BasePrior] | None = None) -> None:
        self.prior_estimator = prior_estimator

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

    @abstractmethod
    def fit(
        self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
    ) -> BaseMuUncertaintySet:
        """Fit the Mu Uncertainty set estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : array-like of shape (n_observations, n_factors), optional
            Price returns of factors.
            The default is `None`.

        **fit_params : dict
            Parameters to pass to the underlying estimators.
            Only available if `enable_metadata_routing=True`, which can be
            set by using `sklearn.set_config(enable_metadata_routing=True)`.
            See :ref:`Metadata Routing User Guide <metadata_routing>` for
            more details.

        Returns
        -------
        self : BaseMuUncertaintySet
            Fitted estimator.
        """
        ...


class BaseCovarianceUncertaintySet(skb.BaseEstimator, ABC):
    """Base class for all Covariance Uncertainty Set estimators in `skfolio`.

    Notes
    -----
    All estimators should specify all the parameters that can be set
    at the class level in their `__init__` as explicit keyword
    arguments (no `*args` or `**kwargs`).
    """

    uncertainty_set_: UncertaintySet | CompactCovarianceUncertaintySet
    prior_estimator_: skt.Estimator[BasePrior]

    @abstractmethod
    def __init__(self, prior_estimator: skt.Estimator[BasePrior] | None = None) -> None:
        self.prior_estimator = prior_estimator

    def _validate_X_y(
        self, X: ArrayLike, y: ArrayLike | None = None
    ) -> tuple[FloatArray, FloatArray | None]:
        """Validate X and y if provided.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : array-like of shape (n_observations, n_targets), optional
            Price returns of factors or a target benchmark.
            The default is `None`.

        Returns
        -------
        X : ndarray of shape (n_observations, n_assets)
            Validated price returns of the assets.
        y : ndarray of shape (n_observations, n_targets), optional
            Validated price returns of factors or a target benchmark if provided.
        """
        if y is None:
            X = skv.validate_data(self, X)
        else:
            X, y = skv.validate_data(self, X, y, multi_output=True)
        return X, y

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

    @abstractmethod
    def fit(
        self, X: ArrayLike, y: ArrayLike | None = None, **fit_params: Any
    ) -> BaseCovarianceUncertaintySet:
        """Fit the Covariance Uncertainty set estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : array-like of shape (n_observations, n_factors), optional
            Price returns of factors.
            The default is `None`.

        **fit_params : dict
            Parameters to pass to the underlying estimators.
            Only available if `enable_metadata_routing=True`, which can be
            set by using `sklearn.set_config(enable_metadata_routing=True)`.
            See :ref:`Metadata Routing User Guide <metadata_routing>` for
            more details.

        Returns
        -------
        self : BaseCovarianceUncertaintySet
            Fitted estimator.
        """
        ...
