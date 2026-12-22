"""Pre-selection DropZeroVariance module."""

# Copyright (c) 2023-2026
# Author: Vincent Maladiere <maladiere.vincent@gmail.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import sklearn.base as skb
import sklearn.feature_selection as skf
import sklearn.utils.validation as skv

from skfolio.typing import ArrayLike, BoolArray


class DropZeroVariance(skf.SelectorMixin, skb.BaseEstimator):
    """Transformer for dropping assets with near-zero variance.

    On short windows, some assets can experience a near-zero variance, making
    the covariance matrix improper for optimization. This simple transformer drops
    assets whose variance is at or below the threshold.

    Parameters
    ----------
    threshold : float, default=1e-8
        Non-negative variance threshold. Set to zero to drop only constant assets.
        For daily returns, the default threshold filters out assets with a daily
        standard deviation at or below 1e-4 (0.01%). This corresponds to an annual
        standard deviation of approximately 0.16%, assuming 252 trading days.

    Attributes
    ----------
    to_keep_ : ndarray of shape (n_assets, )
        Boolean array indicating which assets are remaining.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of assets seen during `fit`. Defined only when `X`
        has assets names that are all strings.
    """

    to_keep_: BoolArray

    def __init__(self, threshold: float = 1e-8) -> None:
        self.threshold = threshold

    def fit(self, X: ArrayLike, y: None = None) -> DropZeroVariance:
        """Fit the transformer on some assets.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : DropZeroVariance
            Fitted estimator.
        """
        X = skv.validate_data(self, X)
        if self.threshold < 0:
            raise ValueError(f"`threshold` must be non-negative, got {self.threshold}.")

        # Rounding the mean of a constant column can produce a nonzero variance.
        self.to_keep_ = X.min(axis=0) != X.max(axis=0)
        if self.threshold != 0:
            # Accumulate in at least float64 so small variances survive low-precision inputs.
            variance = X.var(axis=0, dtype=np.result_type(X.dtype, np.float64))
            self.to_keep_ &= variance > self.threshold

        return self

    def _get_support_mask(self) -> BoolArray:
        """Return the boolean mask of the selected assets `to_keep_`."""
        skv.check_is_fitted(self)
        return self.to_keep_
