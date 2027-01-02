"""Exponentially Weighted Covariance Estimators."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause
# Implementation derived from:
# scikit-learn, Copyright (c) 2007-2010 David Cournapeau, Fabian Pedregosa, Olivier
# Grisel Licensed under BSD 3 clause.

from __future__ import annotations

from typing import ClassVar

import numpy as np
import sklearn.utils as sku
import sklearn.utils.validation as skv

from skfolio.moments.covariance._base import BaseCovariance
from skfolio.moments.covariance._utils import (
    _repair_partial_ew_update,
    _update_ew_covariance,
)
from skfolio.typing import ArrayLike, BoolArray, FloatArray
from skfolio.utils.stats import symmetrize
from skfolio.utils.tools import (
    _validate_mask,
    apply_window_size,
    half_life_to_decay_factor,
)

_FITTED_ATTR = "covariance_"
# Minimum fraction of assets with valid returns for a dense update.
_DENSE_UPDATE_FRACTION = 0.6


class EWCovariance(BaseCovariance):
    r"""Exponentially Weighted Covariance estimator with NaN-aware pairwise updates.

    This estimator uses the recursive EWMA formula:

    .. math::

        \Sigma_t = \lambda \Sigma_{t-1} + (1-\lambda) r_t r_t^\top

    where :math:`\lambda` is the decay factor, which determines how much weight is
    given to past observations. It is computed from the half-life parameter:

    .. math::

        \lambda = 2^{-1/\text{half-life}}

    The half-life is the number of observations for the weight to decay to 50%.

    This estimator supports both batch fitting via :meth:`fit` and incremental updates
    via :meth:`partial_fit`, making it suitable for online learning.

    **NaN handling:**

    The estimator handles missing data (NaN returns) caused by late listings,
    delistings, and holidays using EWMA updates together with `active_mask`. An asset
    with `active_mask=True` is treated as active at time :math:`t`. If its return is
    finite, the EWMA is updated normally. If its return is NaN, the observation is
    treated as a holiday.
    An asset with `active_mask=False` is treated as inactive, for example during
    pre-listing or post-delisting periods, and covariance entries involving this asset
    are set to NaN.

    * **Active with valid return**: Normal EWMA update.
    * **Active with NaN return (holiday)**: The asset's EWMA variance is frozen.
      Its raw covariances stay frozen unless the updated matrix is no longer
      positive semidefinite. In that case, only covariances with active assets
      that have valid returns are multiplied by :math:`\sqrt{\lambda}` to
      restore positive semidefiniteness.
    * **Inactive** (`active_mask=False`): Covariance entries involving this asset are
      set to NaN.

    Without `active_mask`, the estimator treats trailing NaN returns as holidays
    because it cannot distinguish them from a delisting.

    **Late-listing bias correction:**

    When an asset becomes active (late listing), the EWMA recursion for its covariance
    entries is initialized at zero rather than at the outer product of the first return.
    This initialization preserves positive semi-definiteness when adding an asset,
    but it introduces a transient downward scale bias:
    after :math:`n_i` observations, the raw EWMA for asset :math:`i` is damped by a
    factor :math:`(1 - \lambda^{n_i})`. At output time, a per-asset correction removes
    this bias:

    .. math::

        \hat{\Sigma}_{ij} = \frac{S_{ij}}{\sqrt{(1 - \lambda^{n_i})(1 - \lambda^{n_j})}}

    where :math:`S` is the raw internal EWMA. This is a congruence transform
    :math:`D S D` with :math:`D = \text{diag}(1 / \sqrt{1 - \lambda^{n_i}})`,
    which preserves positive semi-definiteness while restoring the correct variance
    scale. Correlations are unaffected by the correction. For assets with a long
    history, the correction is negligible (:math:`\lambda^{n_i} \to 0`).

    The `min_observations` parameter controls a warm-up period: an asset's covariance
    entries remain NaN in the output until it has accumulated enough valid observations
    for a reliable estimate.

    With metadata routing enabled, `active_mask` is requested by default for
    `fit` and `partial_fit`. See :ref:`default_metadata_requests`.

    Parameters
    ----------
    half_life : float, default=40
        Half-life of the exponential weights in number of observations.

        The half-life controls how quickly older observations lose their influence:

        * **Larger half-life**: More stable estimates, slower to adapt (robust to noise)
        * **Smaller half-life**: More responsive estimates, faster to adapt (sensitive to noise)

        The decay factor :math:`\lambda` is computed as:
        :math:`\lambda = 2^{-1/\text{half-life}}`

        For example:
            * half-life = 40: :math:`\lambda \approx 0.983`
            * half-life = 23: :math:`\lambda \approx 0.970`
            * half-life = 11: :math:`\lambda \approx 0.939`
            * half-life = 6: :math:`\lambda \approx 0.891`

        .. note::
            For portfolio optimization, larger half-lives (>= 20) are generally
            preferred to avoid excessive turnover from estimation noise.

    assume_centered : bool, default=True
        If True (default), the EWMA update uses raw returns without demeaning. This
        is the standard convention for EWMA covariance estimation in finance.

        If False, the covariance update uses the one-step prediction error
        :math:`r_t - \mu_{t-1}`, where :math:`\mu_{t-1}` is the EWMA mean before
        observing :math:`r_t`. The first valid return uses a prior mean of zero.
        After the update, `location_` holds the mean including the new return.

        For portfolio risk forecasting, skfolio uses these prediction errors because
        they include uncertainty in each asset's estimated mean. Their covariance
        captures how the errors offset or reinforce one another in the portfolio.

    min_observations : int, optional
        Minimum number of valid observations per asset before its covariance entries
        are considered reliable and exposed in the output `covariance_`. Until this
        threshold is reached, the asset's covariance entries remain NaN.

        The default (`None`) uses `int(half_life)` as the threshold, ensuring
        the late-listing initialization bias has decayed to at most 50%. Set to
        1 to disable warm-up entirely.

    window_size : int, optional
        Window size to truncate data to the last `window_size` observations before
        fitting. Only applies to the initial :meth:`fit` call (or equivalently, the
        first :meth:`partial_fit` call); subsequent :meth:`partial_fit` calls use
        all provided data.

        This is a computational optimization for very long time series. Due to
        exponential decay, observations far in the past contribute negligibly to
        the current estimate. For example, with half-life = 23 (:math:`\lambda = 0.97`),
        observations beyond ~150 periods contribute less than 1% to the estimate.
        Truncating to a reasonable window (e.g., 252 trading days) speeds up
        computation without materially affecting results.

        The default (`None`) uses all available data.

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
        above zeros (1e-13). The default is `False` and uses the clipping method as
        the Higham algorithm can be slow for large datasets.

    higham_max_iteration : int, default=100
        Maximum number of iterations of the Higham (2002) algorithm.
        The default value is `100`.

    Attributes
    ----------
    covariance_ : ndarray of shape (n_assets, n_assets)
        Estimated covariance. Contains NaN for assets that are inactive
        or have not yet accumulated `min_observations` valid observations.

    location_ : ndarray of shape (n_assets,)
        Estimated location (mean). If `assume_centered=True`, this is zeros.
        Otherwise, it tracks the EWMA mean of returns. Contains NaN for inactive
        assets.

    n_features_in_ : int
       Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
       Names of features seen during `fit`. Defined only when `X`
       has feature names that are all strings.

    See Also
    --------
    :ref:`sphx_glr_auto_examples_online_learning_plot_1_online_covariance_forecast_evaluation.py`
        Online covariance forecast evaluation with `EWCovariance` and
        `RegimeAdjustedEWCovariance`.

    Examples
    --------
    >>> import numpy as np
    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.moments import EWCovariance
    >>> from skfolio.preprocessing import prices_to_returns
    >>>
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices)
    >>>
    >>> # Batch fitting
    >>> model = EWCovariance(half_life=40)
    >>> model.fit(X)
    EWCovariance()
    >>> print(model.covariance_.shape)
    (20, 20)
    >>>
    >>> # Streaming updates with partial_fit
    >>> model2 = EWCovariance(half_life=20)
    >>> model2.partial_fit(X[:100])  # Initial fit
    EWCovariance(half_life=20)
    >>> model2.partial_fit(X[100:200])  # Update with new data
    EWCovariance(half_life=20)
    >>> model2.partial_fit(X[200:])  # Continue updating
    EWCovariance(half_life=20)
    >>>
    >>> # NaN-aware fitting with active_mask
    >>> # Asset 2 is listed starting from observation 50
    >>> active_mask = np.ones(X.shape, dtype=bool)
    >>> active_mask[:50, 2] = False
    >>> X_nan = X.copy()
    >>> X_nan.iloc[:50, 2] = np.nan
    >>> model3 = EWCovariance(half_life=40)
    >>> model3.fit(X_nan, active_mask=active_mask)
    EWCovariance()
    """

    # Route universe membership to this estimator by default.
    __metadata_request__fit: ClassVar[dict[str, bool]] = {"active_mask": True}
    __metadata_request__partial_fit: ClassVar[dict[str, bool]] = {"active_mask": True}

    def __init__(
        self,
        half_life: float = 40,
        assume_centered: bool = True,
        min_observations: int | None = None,
        window_size: int | None = None,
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
        self.half_life = half_life
        self.min_observations = min_observations
        self.window_size = window_size

    def fit(
        self,
        X: ArrayLike,
        y: None = None,
        *,
        active_mask: ArrayLike | None = None,
    ) -> EWCovariance:
        """Fit the Exponentially Weighted Covariance estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets. May contain NaN for missing data (holidays,
            late listings, delistings).

        y : Ignored
            Not used, present for API consistency by convention.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Boolean mask indicating whether each asset is structurally active at each
            observation. Use this to distinguish between holidays (`active_mask=True`
            and NaN return: EWMA variance is frozen) and inactive periods such as
            pre-listing or post-delisting (`active_mask=False`: covariance is set to
            NaN). If `None` (default), all assets are assumed active.

        Returns
        -------
        self : EWCovariance
            Fitted estimator.
        """
        self._reset()
        return self.partial_fit(X, y, active_mask=active_mask)

    def partial_fit(
        self,
        X: ArrayLike,
        y: None = None,
        *,
        active_mask: ArrayLike | None = None,
    ) -> EWCovariance:
        """Incrementally fit the Exponentially Weighted Covariance estimator.

        This method allows for streaming/online updates to the covariance estimate.
        Each call updates the internal state with new observations.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets. May contain NaN for missing data (holidays,
            late listings, delistings).

        y : Ignored
            Not used, present for API consistency by convention.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Boolean mask indicating whether each asset is structurally active at each
            observation. Use this to distinguish between holidays (`active_mask=True`
            and NaN return: EWMA variance is frozen) and inactive periods such as
            pre-listing or post-delisting (`active_mask=False`: covariance is set to
            NaN). If `None` (default), all assets are assumed active.

        Returns
        -------
        self : EWCovariance
            Fitted estimator.
        """
        first_call = not hasattr(self, _FITTED_ATTR)
        X = skv.validate_data(
            self, X, reset=first_call, dtype=float, ensure_all_finite="allow-nan"
        )
        active_mask = _validate_mask(X=X, mask=active_mask, name="active_mask")

        if first_call:
            self._validate_params()
            if self.window_size is not None:
                X = apply_window_size(X, window_size=self.window_size)
                if active_mask is not None:
                    active_mask = apply_window_size(
                        active_mask, window_size=self.window_size
                    )
            self._initialize()

        if active_mask is not None:
            for returns, active_row in zip(X, active_mask, strict=True):
                self._process_return_row(returns, active_row)  # ty: ignore[invalid-argument-type]
        elif self.assume_centered and not np.isnan(X).any():
            _update_ew_covariance(self._cov, X, self._decay)
            self._obs_count += len(X)
            self._is_active[:] = True
        else:
            all_active = np.ones(self.n_features_in_, dtype=bool)
            for returns in X:
                self._process_return_row(returns, all_active)

        # Bias-correct and produce output covariance
        covariance = self._bias_correct_covariance()

        nan_mask = ~self._is_active | (self._obs_count < self._min_observations)
        if np.any(nan_mask):
            covariance[nan_mask, :] = np.nan
            covariance[:, nan_mask] = np.nan

        if not self.assume_centered and np.any(~self._is_active):
            self.location_[~self._is_active] = np.nan

        # Re-symmetrize the active submatrix to prevent floating-point drift.
        symmetrize(covariance, where=~nan_mask)

        # Delegate to base (NaN-aware)
        self._set_covariance(covariance)
        return self

    def _validate_params(self) -> None:
        """Validate parameters."""
        if self.half_life <= 0:
            raise ValueError(
                f"half_life must be positive (got {self.half_life}). "
                f"Typical values: 10-100 observations."
            )

        if self.window_size is not None and self.window_size < 1:
            raise ValueError(
                f"window_size must be a positive integer, got {self.window_size}"
            )

        if self.min_observations is None:
            self._min_observations = max(1, int(self.half_life))
        else:
            if self.min_observations < 1:
                raise ValueError(
                    f"min_observations must be >= 1, got {self.min_observations}"
                )
            self._min_observations = self.min_observations

    def _initialize(self) -> None:
        """Initialize internal state.

        `_cov` is zero-initialized (never NaN) so that EWMA arithmetic needs
        no NaN-fill step. Active state is tracked separately; NaN is applied
        only at output time.
        """
        n_assets = self.n_features_in_
        self._decay = half_life_to_decay_factor(self.half_life)
        self._cov = np.zeros((n_assets, n_assets))
        self._is_active = np.ones(n_assets, dtype=bool)
        self._obs_count = np.zeros(n_assets, dtype=int)
        if self.assume_centered:
            self.location_ = np.zeros(n_assets)
        else:
            self.location_ = np.full(n_assets, np.nan)

    def _process_return_row(self, returns: FloatArray, active_row: BoolArray) -> None:
        """Update internal EWMA state with a single observation.

        Only assets with valid returns contribute new products. Covariances with missing
        assets stay frozen unless the update requires repair. When an asset becomes
        inactive, its state is reset so that bias correction restarts if it becomes
        active again.

        Parameters
        ----------
        returns : ndarray of shape (n_assets,)
            Single observation of asset returns. May contain NaN.

        active_row : ndarray of shape (n_assets,)
            Boolean mask indicating which assets are structurally active.
        """
        valid = ~np.isnan(returns) & active_row
        self._obs_count[valid] += 1

        # Reset state for assets becoming inactive.
        newly_left = self._is_active & ~active_row
        if np.any(newly_left):
            self._cov[newly_left, :] = 0.0
            self._cov[:, newly_left] = 0.0
            self._obs_count[newly_left] = 0
            if not self.assume_centered:
                self.location_[newly_left] = np.nan
        self._is_active[:] = active_row

        valid_idx = np.flatnonzero(valid)
        n_valid = valid_idx.size
        if n_valid == 0:
            return

        ret = returns[valid_idx]
        if not self.assume_centered:
            # We use the previous mean because portfolio risk includes errors in the
            # mean forecast. Updating the mean first would shrink each error.
            # Multiplying the outer product by an extra decay factor would also
            # underweight these errors (see #550).
            loc = np.nan_to_num(self.location_[valid_idx], nan=0.0)
            ret = ret - loc
            self.location_[valid_idx] = (
                self._decay * loc + (1.0 - self._decay) * returns[valid_idx]
            )

        if n_valid == self.n_features_in_:
            self._update_dense(ret)
            return

        if n_valid >= _DENSE_UPDATE_FRACTION * self.n_features_in_:
            # When most assets have valid returns, updating the entire matrix and
            # restoring missing entries is usually faster than indexing the valid block.
            # Inactive assets and assets without history already have zero rows.
            missing_idx = np.flatnonzero(~valid & (self._obs_count > 0))
            frozen_rows = self._cov[missing_idx]
            filled_innovation = np.zeros(self.n_features_in_)
            filled_innovation[valid_idx] = ret
            self._update_dense(filled_innovation)
            self._cov[missing_idx] = frozen_rows
            self._cov[:, missing_idx] = frozen_rows.T
        else:
            ix = np.ix_(valid_idx, valid_idx)
            outer = np.outer(ret, ret)
            self._cov[ix] = self._decay * self._cov[ix] + (1.0 - self._decay) * outer

        _repair_partial_ew_update(self._cov, valid, self._obs_count, self._decay)

    def _update_dense(self, innovation: FloatArray) -> None:
        """Update the full EW covariance matrix in place.

        Parameters
        ----------
        innovation : ndarray of shape (n_assets,)
            Returns relative to the lagged mean, or raw returns when
            `assume_centered=True`. On a partial day the caller fills missing entries
            with zeros and restores the corresponding rows and columns after this
            update.
        """
        outer = np.outer(innovation, innovation)
        outer *= 1.0 - self._decay
        self._cov *= self._decay
        self._cov += outer

    def _bias_correct_covariance(self) -> FloatArray:
        """Return a bias-corrected copy of the internal EWMA state.

        Applies a per-asset congruence transform that removes the downward
        scale bias from zero-initialization, preserving PSD.
        """
        covariance = self._cov.copy()
        correction = np.where(
            self._obs_count > 0,
            1.0 / np.sqrt(np.maximum(1.0 - self._decay**self._obs_count, 1e-15)),
            1.0,
        )
        covariance *= np.outer(correction, correction)
        return covariance

    def _reset(self) -> None:
        """Reset fitted state."""
        if hasattr(self, _FITTED_ATTR):
            delattr(self, _FITTED_ATTR)

    def __sklearn_tags__(self) -> sku.Tags:
        """Declare support for missing observations and inactive assets."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
