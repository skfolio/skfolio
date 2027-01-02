"""Nonlinear Shrinkage Covariance Estimators."""

# Copyright (c) 2023-2026
# Author: Nicolò Angileri
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# covShrinkage, Copyright (c) 2021, Olivier Ledoit and Michael Wolf.
# Licensed under the BSD 2-clause license.
# https://github.com/pald22/covShrinkage

from __future__ import annotations

import numpy as np
import sklearn.utils.validation as skv

from skfolio.moments.covariance._base import BaseCovariance
from skfolio.typing import ArrayLike, FloatArray
from skfolio.utils.tools import apply_window_size


class NonlinearShrinkageCovariance(BaseCovariance):
    r"""Nonlinear Shrinkage Covariance estimator.

    Linear shrinkage estimators such as :class:`~skfolio.moments.LedoitWolf` pull
    every sample eigenvalue towards the same target with a single coefficient.
    Nonlinear shrinkage keeps the sample eigenvectors and shrinks each sample
    eigenvalue by its own amount.

    This estimator implements the Quadratic-Inverse Shrinkage (QIS) formula of
    Ledoit and Wolf [1]_. It is derived under the Frobenius loss and is also optimal
    under the inverse Stein and minimum variance losses, which makes it well suited
    to minimum variance portfolios. It targets the same asymptotic limit as the
    analytical nonlinear shrinkage of [2]_ with a simpler closed form, and it
    handles more assets than observations.

    Let :math:`S = U \operatorname{diag}(\lambda) U^\top` be the sample covariance
    with eigenvalues sorted in ascending order, :math:`p` the number of assets,
    :math:`n` the effective number of observations (the number of observations minus
    one when the data are demeaned) and :math:`c = p / n`. QIS keeps the inverses
    :math:`t_j = 1 / \lambda_j` of the :math:`m = \min(p, n)` largest eigenvalues
    and uses the bandwidth
    :math:`h = \min(c^2, 1 / c^2)^{0.35} / p^{0.35}`. The smoothed Stein shrinker
    and its conjugate are

    .. math::
        \theta_j = \frac{1}{m} \sum_{i} \frac{t_i (t_i - t_j)}
        {(t_i - t_j)^2 + h^2 t_i^2},
        \qquad
        \mathcal{H}\theta_j = \frac{1}{m} \sum_{i} \frac{h \, t_i^2}
        {(t_i - t_j)^2 + h^2 t_i^2},

    with :math:`|\theta_j|^2 = \theta_j^2 + \mathcal{H}\theta_j^2`. When
    :math:`p \le n`, the shrunk eigenvalues are

    .. math::
        d_j = \frac{1}{t_j \left[(1 - c)^2 + 2 c (1 - c) \theta_j
        + c^2 |\theta_j|^2\right]}.

    When :math:`p > n`, the :math:`n` non-null eigenvalues become
    :math:`d_j = 1 / (t_j |\theta_j|^2)` and the :math:`p - n` null eigenvalues all
    become :math:`1 / \left((c - 1) \bar{t}\right)`, where :math:`\bar{t}` is the
    mean of the :math:`t_j`. Finally, the :math:`d_j` are rescaled so that the
    trace of the estimate equals the trace of :math:`S`, and the estimate is
    :math:`U \operatorname{diag}(d) U^\top`.

    Parameters
    ----------
    window_size : int, optional
        Window size. The model is fitted on the last `window_size` observations.
        The default (`None`) is to use all the data.

    assume_centered : bool, default=False
        If False (default), the data are mean-centered before computing the
        covariance and the effective number of observations is
        `n_observations - 1`.
        If True, the estimator assumes the input data are already centered and the
        effective number of observations is `n_observations`. Use this when you know
        the returns have zero mean, such as pre-demeaned data or regression
        residuals.

    nearest : bool, default=True
        If this is set to True, the covariance is replaced by the nearest covariance
        matrix that is positive definite and with a Cholesky decomposition that can be
        computed. The variance is left unchanged.
        A covariance matrix that is not positive definite often occurs in high
        dimensional problems. It can be due to multicollinearity, floating-point
        inaccuracies, or when the number of observations is smaller than the number of
        assets. For more details, see :func:`~skfolio.utils.stats.cov_nearest`.
        The default is `True`.

    higham : bool, default=False
        If this is set to True, the Higham (2002) algorithm is used to find the
        nearest PD covariance, otherwise the eigenvalues are clipped to a threshold
        above zeros (1e-13). The default is `False` and uses the clipping method as the
        Higham algorithm can be slow for large datasets.

    higham_max_iteration : int, default=100
        Maximum number of iterations of the Higham (2002) algorithm.
        The default value is `100`.

    Attributes
    ----------
    covariance_ : ndarray of shape (n_assets, n_assets)
        Estimated covariance matrix.

    location_ : ndarray of shape (n_assets,)
        Estimated location, i.e. the estimated mean.
        Use for compatibility with scikit-learn Covariance estimators and for
        mahalanobis and score methods.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of assets seen during `fit`. Defined only when `X`
        has assets names that are all strings.

    References
    ----------
    .. [1]  "Quadratic shrinkage for large covariance matrices".
        Ledoit, O. & Wolf, M. (2022). Bernoulli, 28(3), 1519-1547.

    .. [2]  "Analytical nonlinear shrinkage of large-dimensional covariance
        matrices".
        Ledoit, O. & Wolf, M. (2020). The Annals of Statistics, 48(5), 3043-3065.

    Examples
    --------
    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.moments import NonlinearShrinkageCovariance
    >>> from skfolio.preprocessing import prices_to_returns
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices)
    >>> model = NonlinearShrinkageCovariance()
    >>> model.fit(X)
    NonlinearShrinkageCovariance()
    >>> model.covariance_.shape
    (20, 20)
    """

    def __init__(
        self,
        window_size: int | None = None,
        assume_centered: bool = False,
        nearest: bool = True,
        higham: bool = False,
        higham_max_iteration: int = 100,
    ) -> None:
        super().__init__(
            assume_centered=assume_centered,
            nearest=nearest,
            higham=higham,
            higham_max_iteration=higham_max_iteration,
        )
        self.window_size = window_size

    def fit(self, X: ArrayLike, y: None = None) -> NonlinearShrinkageCovariance:
        """Fit the Nonlinear Shrinkage Covariance estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : NonlinearShrinkageCovariance
            Fitted estimator.
        """
        X = skv.validate_data(self, X)
        X = apply_window_size(X, window_size=self.window_size)

        if self.assume_centered:
            self.location_ = np.zeros(X.shape[1])
            n_effective = X.shape[0]
        else:
            self.location_ = X.mean(axis=0)
            X = X - self.location_
            n_effective = X.shape[0] - 1

        if n_effective < 1:
            raise ValueError(
                "NonlinearShrinkageCovariance needs at least two observations, or one "
                "when assume_centered=True."
            )

        covariance = _quadratic_inverse_shrinkage(X, n_effective=n_effective)
        covariance = (covariance + covariance.T) / 2
        self._set_covariance(covariance)
        return self


def _quadratic_inverse_shrinkage(X: FloatArray, n_effective: int) -> FloatArray:
    """Compute the Quadratic-Inverse Shrinkage (QIS) covariance of centered returns.

    Parameters
    ----------
    X : ndarray of shape (n_observations, n_assets)
        Centered returns.

    n_effective : int
        Effective number of observations used to normalize the sample covariance.

    Returns
    -------
    covariance : ndarray of shape (n_assets, n_assets)
        QIS covariance estimate.
    """
    n_assets = X.shape[1]
    concentration = n_assets / n_effective

    sample = X.T @ X / n_effective
    sample = (sample + sample.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(sample)
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    # Only the min(n_assets, n_effective) largest eigenvalues carry information.
    n_kept = min(n_assets, n_effective)
    kept = eigenvalues[n_assets - n_kept :]
    # Below this threshold an eigenvalue is zero up to rounding.
    if kept[0] <= eigenvalues[-1] * n_assets * np.finfo(float).eps:
        raise ValueError(
            "NonlinearShrinkageCovariance requires the returns to have "
            f"{n_kept} non-zero sample eigenvalues. Some assets are perfectly "
            "collinear, for example a constant or duplicated asset."
        )
    inv = 1.0 / kept

    bandwidth = min(concentration**2, 1.0 / concentration**2) ** 0.35 / (n_assets**0.35)
    # diff[i, j] = inv[i] - inv[j]; the means below run over i.
    diff = inv[:, np.newaxis] - inv[np.newaxis, :]
    denominator = diff**2 + (bandwidth * inv[:, np.newaxis]) ** 2
    theta = np.mean(inv[:, np.newaxis] * diff / denominator, axis=0)
    hilbert_theta = np.mean(bandwidth * inv[:, np.newaxis] ** 2 / denominator, axis=0)
    amplitude = theta**2 + hilbert_theta**2

    if n_assets <= n_effective:
        shrunk = 1.0 / (
            inv
            * (
                (1.0 - concentration) ** 2
                + 2.0 * concentration * (1.0 - concentration) * theta
                + concentration**2 * amplitude
            )
        )
    else:
        null = 1.0 / ((concentration - 1.0) * np.mean(inv))
        shrunk = np.concatenate(
            [np.full(n_assets - n_effective, null), 1.0 / (inv * amplitude)]
        )

    # Rescale the shrunk eigenvalues to preserve the trace of the sample covariance.
    shrunk *= np.sum(eigenvalues) / np.sum(shrunk)
    return (eigenvectors * shrunk) @ eigenvectors.T
