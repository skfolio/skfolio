"""Regime Adjusted Exponentially Weighted Covariance Estimators."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numbers
import warnings
from collections import deque
from enum import auto
from typing import ClassVar

import numpy as np
import scipy.special as scs
import sklearn.utils as sku
import sklearn.utils.validation as skv

from skfolio.moments._utils import (
    _ewma_weight_sum,
    _update_hac_buffer,
    _update_hac_variance,
)
from skfolio.moments.covariance._base import BaseCovariance
from skfolio.moments.covariance._utils import _repair_partial_ew_update
from skfolio.typing import ArrayLike, BoolArray, FloatArray, IntArray
from skfolio.utils.stats import (
    corr_to_cov,
    inverse_volatility_weights,
    squared_mahalanobis_dist,
    symmetrize,
)
from skfolio.utils.tools import AutoEnum, _validate_mask, half_life_to_decay_factor

_NUMERICAL_THRESHOLD = 1e-12


class RegimeAdjustmentTarget(AutoEnum):
    r"""Target dimension used to calibrate the short-term volatility update (STVU).

    Determines what statistic is computed to detect volatility regime changes.

    The STVU uses a statistic :math:`d^2` that measures the discrepancy between predicted
    and realized risk. The target determines which aspect of the covariance
    matrix is calibrated.

    .. list-table::
       :header-rows: 1
       :widths: 20 35 45

       * - Target
         - Formula
         - What it calibrates
       * - PORTFOLIO
         - :math:`d^2 = n \cdot (w^T r)^2 / (w^T \Sigma w)`
         - Portfolio variance along a single aggregated direction
       * - DIAGONAL
         - :math:`d^2 = \sum_i (r_i / \sigma_i)^2`
         - Individual asset volatilities across the universe (ignores correlations)
       * - MAHALANOBIS
         - :math:`d^2 = r^T \Sigma^{-1} r`
         - Full covariance structure (all eigenvalue directions)

    .. note::

        `PORTFOLIO` (the default) calibrates the covariance along economically
        relevant directions. `MAHALANOBIS` weights all eigenvector directions
        equally, including the smallest-eigenvalue directions whose estimates
        are typically the least stable. In practice this can make the regime
        multiplier sensitive to returns along poorly estimated directions
        that carry little portfolio relevance.

    References
    ----------
    .. [1] "The Elements of Quantitative Investing", Wiley Finance,
        Giuseppe Paleologo (2025).
    """

    MAHALANOBIS = auto()
    DIAGONAL = auto()
    PORTFOLIO = auto()


class RegimeAdjustmentMethod(AutoEnum):
    r"""Transformation used to map the STVU statistic to the volatility multiplier.

    Determines how the raw STVU statistic :math:`d^2` is transformed into the
    regime multiplier :math:`\phi` applied by the estimator.

    .. list-table::
       :header-rows: 1
       :widths: 15 40 45

       * - Method
         - Multiplier :math:`\phi`
         - Characteristics
       * - LOG
         - :math:`\phi = \exp(\text{EWMA}(\log d^2 - \kappa)/2)` where :math:`\kappa = E[\log d^2]`
         - Robust to outliers (log compresses extremes).
       * - FIRST_MOMENT
         - :math:`\phi = \text{EWMA}(d / \mathbb{E}[d])`
         - Calibrates the first moment of the standardized risk statistic.
           More robust than RMS, less robust than LOG.
       * - RMS
         - :math:`\phi = \sqrt{\text{EWMA}(d^2/n)}`
         - :math:`\chi^2` calibration. Sensitive to outliers (RMS ≥ mean).

    References
    ----------
    .. [1] "The Elements of Quantitative Investing", Wiley Finance,
        Giuseppe Paleologo (2025).
    """

    LOG = auto()
    FIRST_MOMENT = auto()
    RMS = auto()


_FITTED_ATTR = "covariance_"

# Minimum active assets required for STVU statistic computation per target
_MIN_ACTIVE_FOR_REGIME = {
    RegimeAdjustmentTarget.MAHALANOBIS: 2,
    RegimeAdjustmentTarget.DIAGONAL: 1,
    RegimeAdjustmentTarget.PORTFOLIO: 1,
}


class RegimeAdjustedEWCovariance(BaseCovariance):
    r"""Exponentially weighted covariance estimator with regime adjustment via the
    Short-Term Volatility Update (STVU) [1]_.

    This estimator computes an exponentially weighted covariance and applies a scalar
    multiplier :math:`\phi_t` to improve risk calibration when volatility regimes change
    more quickly than a plain EWMA can track.

    This estimator also supports separate half life for variance and correlation.
    Lower half life for variance allows the model to adapt faster to volatility shifts,
    while higher half life for correlation enables more stable estimation of
    co-movements, which typically require more data for reliable inference and reduces
    estimation noise. This choice also aligns with empirical evidence that volatility
    tends to mean-revert faster than correlation. Using a lower (more responsive) decay
    factor for variance can capture this behavior.

    Additionally, this estimator supports optional Newey-West HAC (Heteroskedasticity
    and Autocorrelation Consistent) correction via the `hac_lags` parameter. This
    adjusts for serial correlation in returns.

    The STVU is configured by two parameters:

    - :class:`RegimeAdjustmentTarget`: determines the statistic used to detect volatility regime
      changes (see the enum docstring for details and formulae).
    - :class:`RegimeAdjustmentMethod`: determines how the raw statistic is transformed into the
      regime multiplier :math:`\phi` (see the enum docstring for details and formulae).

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
      Without HAC, its raw covariance or correlation entries stay frozen unless the
      updated matrix is no longer positive semidefinite. In that case, only entries
      linking this asset to active assets with valid returns are scaled by the square
      root of the corresponding decay factor to restore positive semidefiniteness. With
      HAC, this scaling always applies. If the asset on holiday has valid returns in
      the previous `hac_lags` observations, the update also pairs them with the other
      assets' current returns. The regime multiplier applies to all assets, so this
      asset's reported variance can still change.
    * **Inactive** (`active_mask=False`): Covariance entries involving this asset are
      set to NaN and its prior history (including lagged returns when `hac_lags` is set)
      is cleared.

    Without `active_mask`, the estimator treats trailing NaN returns as holidays
    because it cannot distinguish them from a delisting. Encode pre-listing and
    inactive periods as NaN with `active_mask=False`, as zero returns count as
    valid observations.

    The `min_observations` parameter controls a warm-up period: an asset's
    covariance entries remain NaN in the output until it has accumulated enough valid
    observations for a reliable estimate.

    Assets with EWMA variance at or below :math:`10^{-12}` are excluded from the STVU
    statistic. With separate half-lives, assets whose bias-corrected variance or
    correlation state diagonal is at or below this threshold have zero off-diagonal
    covariances. Active assets with final variance below :math:`10^{-15}` raise
    :class:`~skfolio.exceptions.NonPositiveVarianceError`.

    **Late-listing bias correction:**

    The EWMA recursion is initialized at zero for every asset. On complete data, the
    internal covariance state remains positive semidefinite at every step, with or
    without HAC. After :math:`n_i` valid observations, the weights on squared returns
    sum to :math:`1 - \lambda^{n_i}`. With a single half-life, a per-asset correction
    removes this initial downward bias.

    .. math::

        \hat{\Sigma}_{ij} = \frac{S_{ij}}{\sqrt{(1 - \lambda^{n_i})(1 - \lambda^{n_j})}}

    where :math:`S` is the raw internal EWMA. This is a congruence transform
    :math:`D S D` with :math:`D = \text{diag}(1 / \sqrt{1 - \lambda^{n_i}})`, which
    preserves positive semi-definiteness whenever :math:`S` is positive semi-definite.

    When `corr_half_life` differs from `half_life`, each return is standardized by its
    bias-corrected EWMA volatility at that observation. Variances use per-asset
    observation counts. With HAC, correlations are normalized using the diagonal of the
    HAC matrix. Without HAC, correlations are corrected using pairwise co-observation
    counts. This pairwise correction can make the output indefinite when assets have
    asynchronous histories. Keep `nearest=True` if positive definiteness is required.

    **Estimation universe for STVU:**

    An optional `estimation_mask` defines the estimation universe used for the STVU
    regime multiplier without affecting pairwise covariance EWMA updates. The STVU
    is computed in a one-step-ahead manner: the return observed at time :math:`t`
    is standardized by the bias-corrected covariance estimate available at time
    :math:`t-1`, and only assets that were already above `min_observations`
    before time :math:`t` contribute to the regime signal. This is important
    because the STVU statistic is sensitive to poorly-estimated assets. Noisy
    or illiquid assets with unreliable covariance estimates can inflate or
    deflate the distance, distorting the regime multiplier for the entire
    covariance matrix.

    For standard exponentially weighted covariance without regime adjustment,
    see :class:`EWCovariance`.

    With metadata routing enabled, `active_mask` is requested by default for
    `fit` and `partial_fit`. See :ref:`default_metadata_requests`.

    Parameters
    ----------
    half_life : float, default=40
        Half-life of the exponential weights for variance estimation, in number of
        observations.

        When `corr_half_life` is None (default), this also controls the correlation
        estimation, resulting in standard EWMA covariance:
        :math:`\Sigma_t = \lambda \Sigma_{t-1} + (1-\lambda) r_t r_t^\top`

        When `corr_half_life` is provided, variance and correlation are updated
        with different half-lives to capture their different dynamics.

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

    corr_half_life : float, optional
        Half-life for correlation estimation, in number of observations.

        If None (default), the same `half_life` is used for both variance and
        correlation, resulting in standard EWMA covariance.

        If provided, enables separate half-lives: `half_life` governs variance
        and `corr_half_life` governs correlation. This is useful because volatility
        typically mean-reverts faster than correlation, so using a smaller (more
        responsive) half-life for variance can better capture regime changes.

    hac_lags : int, optional
        Number of lags :math:`L` for the Newey-West HAC correction. Must be a positive
        integer. If None (default), no correction is applied.

        With complete data and a single half-life, the covariance update replaces
        :math:`r_t r_t^\top` with

        .. math::

            r_t r_t^\top + \sum_{j=1}^L w_j (r_t r_{t-j}^\top + r_{t-j} r_t^\top)

        where :math:`w_j = (1 - j/(L+1))\lambda^{j/2}` combines the Bartlett weight with
        the EWMA decay factor :math:`\lambda` to preserve positive semidefiniteness.
        Missing returns count toward the lag but leave the asset's EWMA weights
        unchanged.

        HAC adjusts the reported covariance without affecting the STVU multiplier. More
        lags can increase sampling noise.

    regime_half_life : float, optional
        Half-life for smoothing the volatility regime signal, in number of
        observations.

        The regime signal is built from one-step-ahead standardized risk
        statistics and then transformed into the multiplier :math:`\phi`
        according to `regime_target` and `regime_method`. A shorter
        `regime_half_life` makes the multiplier react faster to abrupt
        changes in realized risk; a longer one produces a smoother, slower
        moving adjustment.

        If None (default), it is automatically calibrated as:
        :math:`\text{regime-half-life} = 0.5 \times \text{half-life}`

        This makes the STVU more responsive (shorter half-life) than the covariance,
        allowing it to quickly rescale risk when realized volatility deviates from
        the slower EWMA estimate.

    regime_target : RegimeAdjustmentTarget, default=RegimeAdjustmentTarget.PORTFOLIO
        Target dimension used to calibrate the short-term volatility update:

        - `PORTFOLIO`: Portfolio variance :math:`((w^T r)^2/(w^T \Sigma w))`
        - `DIAGONAL`: Individual volatilities :math:`(\sum_i (r_i/\sigma_i)^2)`
        - `MAHALANOBIS`: Full covariance :math:`(r^T \Sigma^{-1} r)`

    regime_method : RegimeAdjustmentMethod, default=RegimeAdjustmentMethod.FIRST_MOMENT
        Method used to transform the update statistic into the volatility multiplier :math:`\phi`:

        - `LOG`: Robust to outliers (log compresses extremes)
        - `FIRST_MOMENT`: Calibrates the first moment of the standardized risk
          statistic
        - `RMS`: :math:`\chi^2` calibration (sensitive to extremes)

    regime_portfolio_weights : array-like of shape (n_assets,) or (n_portfolios, n_assets) or None, default=None
        Portfolio weights used by the STVU `PORTFOLIO` target. Only used when
        `regime_target=RegimeAdjustmentTarget.PORTFOLIO`.

        If None (default), uses inverse-volatility weights, which neutralizes asset
        volatility dispersion so high-volatility assets don't dominate the calibration
        statistic. These weights are recomputed dynamically as variances evolve.

        If a 1D array is provided, a single static portfolio is used. If a 2D array of
        shape `(n_portfolios, n_assets)` is provided, the STVU statistic is computed
        independently for each portfolio, transformed, and then averaged into a single
        regime signal. This calibrates the covariance along multiple traded directions
        without being affected by noise in uninvestable eigenvector directions (unlike
        `MAHALANOBIS`).

        The estimator normalizes each set of asset weights to sum to 1.

        For equal-weight calibration, pass
        `regime_portfolio_weights=np.ones(n_assets)/n_assets`.

    regime_multiplier_clip : tuple[float, float] or None, default=(0.7, 1.6)
        Clip :math:`\phi` to avoid extreme swings in the regime multiplier.
        Set to None to disable clipping. The multiplier is applied to the covariance
        as :math:`\phi^2 \Sigma`. With the default bounds, the covariance scale remains
        between :math:`0.7^2 = 0.49` and :math:`1.6^2 = 2.56`.

    regime_min_observations : int, optional
        Minimum number of one-step-ahead comparisons before enabling STVU.
        If insufficient data, STVU defaults to 1.0 (no adjustment).

        If None (default), it is automatically set to `int(regime_half_life)`,
        ensuring the STVU EWMA has seen roughly one half-life of data before being
        applied.

    min_observations : int, optional
        Minimum number of valid observations per asset before its covariance entries
        are considered reliable and exposed in the output `covariance_`. Until this
        threshold is reached, the asset's covariance entries remain NaN.

        This warm-up prevents noisy estimates from a few initial observations from being
        used by downstream optimizers.

        The default (`None`) uses `int(max(half_life, corr_half_life))` as the
        threshold when `corr_half_life` is set, or `int(half_life)` otherwise. This
        ensures both variance and correlation bias-correction factors have decayed to
        at most 50%. Set to 1 to disable warm-up entirely.

    assume_centered : bool, default=True
        If True (default), the EWMA update uses raw returns without demeaning. This
        is the standard convention for EWMA covariance estimation in finance.

        If False, the update uses the difference between each return and the asset's
        previous exponentially weighted mean, as in
        :class:`~skfolio.moments.EWCovariance`. Each asset's mean starts at zero.

    nearest : bool, default=True
        If this is set to True, the covariance is replaced by the nearest covariance
        matrix that is positive definite and with a Cholesky decomposition that can be
        computed. The variance is left unchanged.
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
        Estimated covariance matrix. Contains NaN for assets that are inactive
        or have not yet accumulated `min_observations` valid observations.

    regime_multiplier_ : float
        The volatility regime adjustment factor applied.
        Equal to 1.0 if insufficient data.

    location_ : ndarray of shape (n_assets,)
        Estimated location (mean). If `assume_centered=True`, this is zeros.
        Otherwise, it tracks the EWMA mean of returns. Contains NaN for inactive
        assets.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during `fit`. Defined only when `X`
        has feature names that are all strings.

    Notes
    -----
    The STVU compares predicted versus realized risk using a one-step-ahead
    standardized statistic :math:`d^2_{t+1}` computed from the covariance
    estimate at time :math:`t` and the return observed at time :math:`t+1`.
    The exact statistic depends on `regime_target`:

    * `PORTFOLIO` calibrates covariance along one or more portfolio
      directions.
    * `DIAGONAL` calibrates the diagonal risk scale and ignores
      correlations.
    * `MAHALANOBIS` calibrates the full covariance structure.

    Under correct calibration, the transformed statistic has unit scale in
    expectation. Persistent values above that level imply realized risk is
    higher than predicted, so :math:`\phi > 1` scales the covariance up.
    Persistent values below that level imply over-prediction, so
    :math:`\phi < 1` scales it down.

    This approach is related to volatility updating in multivariate GARCH
    models, but implemented here as a multiplicative adjustment on top of an
    EWMA covariance estimator.

    References
    ----------
    .. [1] "The Elements of Quantitative Investing", Wiley Finance,
        Giuseppe Paleologo (2025).

    .. [2] "Multivariate exponentially weighted moving covariance matrix",
        Technometrics, Hawkins & Maboudou-Tchao (2008).

    .. [3] "Dynamic conditional correlation: A simple class of multivariate GARCH
        models", Journal of Business & Economic Statistics, Engle (2002).

    .. [4] "Computing the nearest correlation matrix - A problem from finance",
        IMA Journal of Numerical Analysis, Higham (2002)

    .. [5] "An Introduction to Multivariate Statistical Analysis", Wiley,
        Anderson (2003).

    See Also
    --------
    :ref:`sphx_glr_auto_examples_online_learning_plot_1_online_covariance_forecast_evaluation.py`
        Online covariance forecast evaluation with `EWCovariance` and
        `RegimeAdjustedEWCovariance`.
    :ref:`sphx_glr_auto_examples_online_learning_plot_2_online_hyperparameter_tuning.py`
        Online covariance hyperparameter tuning with
        `RegimeAdjustedEWCovariance`.
    :ref:`sphx_glr_auto_examples_online_learning_plot_3_online_portfolio_optimization_evaluation.py`
        Online evaluation of portfolio optimization using `MeanRisk` with
        exponentially weighted moments.

    Examples
    --------
    >>> from skfolio.datasets import load_sp500_dataset
    >>> from skfolio.moments import RegimeAdjustedEWCovariance, RegimeAdjustmentTarget, RegimeAdjustmentMethod
    >>> from skfolio.preprocessing import prices_to_returns
    >>> import numpy as np
    >>>
    >>> prices = load_sp500_dataset()
    >>> X = prices_to_returns(prices)
    >>>
    >>> # Portfolio target with inverse-vol weights and FIRST_MOMENT method (default)
    >>> model = RegimeAdjustedEWCovariance(half_life=23)
    >>> model.fit(X)
    RegimeAdjustedEWCovariance(half_life=23)
    >>> print(model.regime_multiplier_)
    0.869...
    >>>
    >>> # DIAGONAL target (individual asset volatilities)
    >>> model2 = RegimeAdjustedEWCovariance(
    ...     regime_target=RegimeAdjustmentTarget.DIAGONAL,
    ...     regime_method=RegimeAdjustmentMethod.RMS,
    ... )
    >>> model2.fit(X)
    RegimeAdjustedEWCovariance(regime_method=RMS, regime_target=DIAGONAL)
    >>>
    >>> # Mahalanobis target (full covariance structure)
    >>> model_maha = RegimeAdjustedEWCovariance(
    ...     regime_target=RegimeAdjustmentTarget.MAHALANOBIS,
    ...     regime_method=RegimeAdjustmentMethod.FIRST_MOMENT,
    ... )
    >>> model_maha.fit(X)
    RegimeAdjustedEWCovariance(regime_target=MAHALANOBIS)
    >>>
    >>> # Portfolio target with equal weights
    >>> n_assets = X.shape[1]
    >>> model_equal = RegimeAdjustedEWCovariance(
    ...     regime_target=RegimeAdjustmentTarget.PORTFOLIO,
    ...     regime_portfolio_weights=np.ones(n_assets) / n_assets,
    ... )
    >>> model_equal.fit(X)
    RegimeAdjustedEWCovariance(...)
    >>>
    >>> # With Newey-West HAC correction
    >>> model_hac = RegimeAdjustedEWCovariance(
    ...     half_life=23,
    ...     hac_lags=5
    ... )
    >>> model_hac.fit(X)
    RegimeAdjustedEWCovariance(hac_lags=5, half_life=23)
    """

    regime_multiplier_: float

    # Route universe membership to this estimator by default.
    __metadata_request__fit: ClassVar[dict[str, bool]] = {"active_mask": True}
    __metadata_request__partial_fit: ClassVar[dict[str, bool]] = {"active_mask": True}

    def __init__(
        self,
        half_life: float = 40,
        corr_half_life: float | None = None,
        hac_lags: int | None = None,
        regime_half_life: float | None = None,
        regime_target: RegimeAdjustmentTarget = RegimeAdjustmentTarget.PORTFOLIO,
        regime_method: RegimeAdjustmentMethod = RegimeAdjustmentMethod.FIRST_MOMENT,
        regime_portfolio_weights: ArrayLike | None = None,
        regime_multiplier_clip: tuple[float, float] | None = (0.7, 1.6),
        regime_min_observations: int | None = None,
        min_observations: int | None = None,
        assume_centered: bool = True,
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
        self.corr_half_life = corr_half_life
        self.hac_lags = hac_lags
        self.regime_target = regime_target
        self.regime_method = regime_method
        self.regime_portfolio_weights = regime_portfolio_weights
        self.regime_half_life = regime_half_life
        self.regime_multiplier_clip = regime_multiplier_clip
        self.regime_min_observations = regime_min_observations
        self.min_observations = min_observations

    def fit(
        self,
        X: ArrayLike,
        y: None = None,
        *,
        active_mask: ArrayLike | None = None,
        estimation_mask: ArrayLike | None = None,
    ) -> RegimeAdjustedEWCovariance:
        """Fit the Regime-Adjusted Exponentially Weighted Covariance estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Price returns of the assets. May contain NaN for missing data
            (holidays, late listings, delistings).

        y : Ignored
            Not used, present for API consistency by convention.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Boolean mask indicating whether each asset is structurally active at
            each observation. Use this to distinguish between holidays
            (`active_mask=True` and NaN return: EWMA variance is frozen) and
            inactive periods such as pre-listing or post-delisting
            (`active_mask=False`: covariance is set to NaN). If `None`
            (default), all assets are assumed active.

        estimation_mask : array-like of shape (n_observations, n_assets), optional
            Boolean mask indicating which active assets contribute to the STVU statistic
            at each observation.

            - If None (default), all active assets with finite returns and finite
              covariance estimates are used.
            - If provided, only assets where the mask is True contribute to the
              regime multiplier calculation.

            Pairwise covariance EWMA updates still use all active assets with valid
            observations; this mask only affects the STVU regime multiplier calculation.

            This is important because the STVU statistic is sensitive to
            poorly-estimated assets. Noisy or illiquid assets with unreliable covariance
            estimates can inflate or deflate the distance, distorting the regime
            multiplier for the entire covariance matrix.

            Use cases:
                * Focus on liquid assets to reduce noise in regime detection
                * Exclude recently-listed assets whose covariance is still poorly
                  estimated
                * Match the estimation universe used in a factor model

        Returns
        -------
        self : RegimeAdjustedEWCovariance
            Fitted estimator.
        """
        self._reset()
        self.partial_fit(X, y, active_mask=active_mask, estimation_mask=estimation_mask)
        return self

    def partial_fit(
        self,
        X: ArrayLike,
        y: None = None,
        *,
        active_mask: ArrayLike | None = None,
        estimation_mask: ArrayLike | None = None,
    ) -> RegimeAdjustedEWCovariance:
        """Incrementally fit the Regime-Adjusted EW Covariance estimator.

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

        estimation_mask : array-like of shape (n_observations, n_assets), optional
            Boolean mask indicating which active assets contribute to the STVU statistic
            at each observation. See `fit` for details.

        Returns
        -------
        self : RegimeAdjustedEWCovariance
            Fitted estimator.
        """
        first_call = not hasattr(self, _FITTED_ATTR)
        X = skv.validate_data(
            self, X, reset=first_call, dtype=float, ensure_all_finite="allow-nan"
        )

        if first_call:
            self._validate_params()
            self._initialize()

        active_mask = _validate_mask(X=X, mask=active_mask, name="active_mask")
        estimation_mask = _validate_mask(
            X=X, mask=estimation_mask, name="estimation_mask"
        )

        all_active = np.ones(self.n_features_in_, dtype=bool)
        for t, returns in enumerate(X):
            active_row = active_mask[t] if active_mask is not None else all_active
            est_row = estimation_mask[t] if estimation_mask is not None else None
            self._process_return_row(returns, active_row, est_row)

        # Produce output covariance with bias correction
        covariance = self._bias_correct_covariance()

        # Inactive assets have zero observations, so the same mask covers them.
        not_ready = self._obs_count < self._min_observations
        if np.any(not_ready):
            covariance[not_ready, :] = np.nan
            covariance[:, not_ready] = np.nan

        # Re-symmetrize active submatrix to prevent floating-point drift
        symmetrize(covariance, where=np.isfinite(np.diag(covariance)))

        # Compute regime multiplier
        if self._n_regime_observations < self._regime_min_observations:
            regime_multiplier = 1.0
        else:
            match self.regime_method:
                case RegimeAdjustmentMethod.RMS:
                    regime_multiplier = np.sqrt(max(self._regime_state, 0.0))
                case RegimeAdjustmentMethod.FIRST_MOMENT:
                    regime_multiplier = self._regime_state
                case RegimeAdjustmentMethod.LOG:
                    regime_multiplier = np.exp(0.5 * self._regime_state)
            if self.regime_multiplier_clip is not None:
                lo, hi = self.regime_multiplier_clip
                regime_multiplier = np.clip(regime_multiplier, lo, hi)

        self.regime_multiplier_ = regime_multiplier
        covariance = regime_multiplier**2 * covariance

        self._set_covariance(covariance)
        return self

    def _validate_params(self) -> None:
        """Validate parameters."""
        if not isinstance(self.regime_target, RegimeAdjustmentTarget):
            raise ValueError(
                f"regime_target must be a RegimeAdjustmentTarget, got "
                f"{self.regime_target!r}"
            )

        if not isinstance(self.regime_method, RegimeAdjustmentMethod):
            raise ValueError(
                f"regime_method must be a RegimeAdjustmentMethod, got "
                f"{self.regime_method!r}"
            )

        if self.regime_portfolio_weights is not None:
            if self.regime_target != RegimeAdjustmentTarget.PORTFOLIO:
                raise ValueError(
                    f"regime_portfolio_weights can only be used with "
                    f"regime_target=RegimeAdjustmentTarget.PORTFOLIO, got "
                    f"regime_target={self.regime_target}"
                )
            weights = np.atleast_2d(np.asarray(self.regime_portfolio_weights))
            if weights.ndim != 2:
                raise ValueError(
                    f"regime_portfolio_weights must be 1D or 2D, "
                    f"got shape {np.asarray(self.regime_portfolio_weights).shape}"
                )
            if weights.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"regime_portfolio_weights must have n_assets={self.n_features_in_} "
                    f"columns, got {weights.shape[1]}"
                )
            if np.any(weights < 0):
                raise ValueError("regime_portfolio_weights must be non-negative")
            row_sums = np.sum(weights, axis=1)
            if np.any(row_sums <= 0):
                raise ValueError(
                    "Each row of regime_portfolio_weights must have positive sum"
                )

        if (
            self.regime_min_observations is not None
            and self.regime_min_observations < 1
        ):
            raise ValueError(
                f"regime_min_observations must be >= 1 (got {self.regime_min_observations})"
            )

        if self.regime_multiplier_clip is not None:
            if len(self.regime_multiplier_clip) != 2:
                raise ValueError(
                    f"regime_multiplier_clip must be a tuple of length 2, got "
                    f"{len(self.regime_multiplier_clip)}"
                )
            lo, hi = self.regime_multiplier_clip
            if not (0 < lo < hi):
                raise ValueError(
                    f"regime_multiplier_clip must satisfy 0 < lo < hi, got ({lo}, {hi})"
                )

        if self.half_life <= 0:
            raise ValueError(
                f"half_life must be positive (got {self.half_life}). "
                f"Typical values: 10-100 observations."
            )

        if self.corr_half_life is not None and self.corr_half_life <= 0:
            raise ValueError(
                f"corr_half_life must be positive (got {self.corr_half_life}). "
                f"Typical values: 10-100 observations."
            )

        if self.hac_lags is not None:
            if not isinstance(self.hac_lags, numbers.Integral) or self.hac_lags < 1:
                raise ValueError(
                    f"hac_lags must be a positive integer, got {self.hac_lags}"
                )

        if self.regime_half_life is not None:
            if self.regime_half_life <= 0:
                raise ValueError(
                    f"regime_half_life must be positive (got {self.regime_half_life})."
                )
            if self.regime_half_life > 138:
                warnings.warn(
                    f"regime_half_life = {self.regime_half_life} produces a "
                    f"very slow-moving STVU that may desynchronize "
                    f"from covariance evolution and cause erratic behavior. "
                    f"Consider using auto-calibration (regime_half_life=None) or "
                    f"a value <= 138 for more stable results.",
                    UserWarning,
                    stacklevel=2,
                )

        effective_hl = self.half_life
        if self.corr_half_life is not None:
            effective_hl = max(self.half_life, self.corr_half_life)

        if self.min_observations is None:
            self._min_observations = max(1, int(effective_hl))
        else:
            if self.min_observations < 1:
                raise ValueError(
                    f"min_observations must be >= 1, got {self.min_observations}"
                )
            self._min_observations = self.min_observations

    def _initialize(self) -> None:
        """Initialize internal state with zero-seeded accumulators."""
        n_assets = self.n_features_in_
        self._n_regime_observations = 0
        self._obs_count = np.zeros(n_assets, dtype=int)

        if self.regime_portfolio_weights is not None:
            w = np.atleast_2d(
                np.asarray(self.regime_portfolio_weights, dtype=np.float64)
            )
            self._regime_portfolio_weights = w / w.sum(axis=1, keepdims=True)
        else:
            self._regime_portfolio_weights = None

        self._regime_state = 0.0

        self._decay = half_life_to_decay_factor(self.half_life)

        if self.corr_half_life is not None and not np.isclose(
            self.corr_half_life, self.half_life
        ):
            self._separate_var_corr = True
            self._corr_decay = half_life_to_decay_factor(self.corr_half_life)
        else:
            self._separate_var_corr = False
            self._corr_decay = self._decay

        self._ewma_diagonal_only = (
            self.hac_lags is not None
            and self.regime_target == RegimeAdjustmentTarget.DIAGONAL
        )

        if self._separate_var_corr or self._ewma_diagonal_only:
            self._var = np.zeros(n_assets)
        else:
            self._cov = np.zeros((n_assets, n_assets))

        if self._separate_var_corr and not self._ewma_diagonal_only:
            self._corr_state = np.zeros((n_assets, n_assets))

        if self._separate_var_corr and self.hac_lags is None:
            self._pair_obs_count = np.zeros((n_assets, n_assets), dtype=np.uint32)

        if self.assume_centered:
            self.location_ = np.zeros(n_assets)
        else:
            self.location_ = np.full(n_assets, np.nan)

        if self.regime_half_life is None:
            self._regime_half_life = 0.5 * self.half_life
        else:
            self._regime_half_life = self.regime_half_life
        self._regime_decay = half_life_to_decay_factor(self._regime_half_life)

        if self.regime_min_observations is None:
            self._regime_min_observations = max(1, int(self._regime_half_life))
        else:
            self._regime_min_observations = self.regime_min_observations

        if self.hac_lags is not None:
            self._hac_state = np.zeros((n_assets, n_assets))
            self._return_buffer = deque(maxlen=int(self.hac_lags))
        else:
            self._return_buffer = None

        if self._return_buffer is not None and self._separate_var_corr:
            self._hac_var = np.zeros(n_assets)
            self._standardized_return_buffer = deque(maxlen=self._return_buffer.maxlen)

    def _bias_correct_covariance(self) -> FloatArray:
        """Return the bias-corrected output covariance matrix.

        With separate half-lives, the HAC matrix is normalized by its own diagonal
        because pairwise observation counts do not account for lagged products.

        Returns
        -------
        covariance : ndarray of shape (n_assets, n_assets)
            Bias-corrected covariance before applying the regime multiplier.
        """
        if not self._separate_var_corr:
            state = self._cov if self.hac_lags is None else self._hac_state
            bc = 1.0 / np.sqrt(_ewma_weight_sum(self._decay, self._obs_count))
            return state * np.outer(bc, bc)

        n_assets = self.n_features_in_
        covariance = np.full((n_assets, n_assets), np.nan)

        active = self._obs_count > 0
        if not np.any(active):
            return covariance

        active_idx = np.flatnonzero(active)

        variance = self._var if self.hac_lags is None else self._hac_var
        var_bc = variance[active_idx] / _ewma_weight_sum(
            self._decay, self._obs_count[active_idx]
        )

        ix = np.ix_(active_idx, active_idx)
        if self.hac_lags is None:
            corr_bc = 1.0 / _ewma_weight_sum(self._corr_decay, self._pair_obs_count[ix])
            corr_raw = self._corr_state[ix] * corr_bc
        else:
            corr_raw = self._hac_state if active.all() else self._hac_state[ix]

        covariance[ix] = _reconstruct_dcc_covariance(corr_raw, var_bc)
        return covariance

    def _get_bias_corrected_cov_for_regime(self, regime_idx: IntArray) -> FloatArray:
        """Return a bias-corrected covariance submatrix for STVU calibration.

        STVU uses the previous EWMA estimate without HAC or pairwise bias correction.

        Parameters
        ----------
        regime_idx : ndarray of shape (n_regime_assets,)
            Indices of regime-eligible assets.

        Returns
        -------
        covariance : ndarray of shape (n_regime_assets, n_regime_assets)
            Bias-corrected covariance submatrix for the selected assets.
        """
        state = self._corr_state if self._separate_var_corr else self._cov
        if regime_idx.size != self.n_features_in_:
            state = state[np.ix_(regime_idx, regime_idx)]

        weight_sum = _ewma_weight_sum(self._decay, self._obs_count[regime_idx])
        if not self._separate_var_corr:
            bc = 1.0 / np.sqrt(weight_sum)
            return state * np.outer(bc, bc)

        var_bc = self._var[regime_idx] / weight_sum
        return _reconstruct_dcc_covariance(state, var_bc)

    def _process_return_row(
        self,
        returns: FloatArray,
        active_row: BoolArray,
        estimation_row: BoolArray | None = None,
    ) -> None:
        r"""Update internal states with a single observation.

        Parameters
        ----------
        returns : ndarray of shape (n_assets,)
            Single observation of asset returns. May contain NaN.

        active_row : ndarray of shape (n_assets,)
            Boolean mask indicating which assets are structurally active.

        estimation_row : ndarray of shape (n_assets,) or None
            Boolean mask indicating which assets should contribute to STVU.
        """
        valid = ~np.isnan(returns) & active_row

        # We clear inactive assets' past returns before forming lagged products.
        newly_inactive = ~active_row & (self._obs_count > 0)
        if np.any(newly_inactive):
            self._clear_inactive_assets(newly_inactive)

        innovation = np.where(valid, returns, 0.0)
        if not self.assume_centered:
            # We use the previous EWMA mean to avoid biasing the variance downward.
            loc = np.where(np.isnan(self.location_), 0.0, self.location_)
            innovation[valid] -= loc[valid]
            self.location_[valid] = (
                self._decay * loc[valid] + (1.0 - self._decay) * returns[valid]
            )

        # STVU uses the previous EWMA estimate and observation counts. The correlation
        # update standardizes each return using the updated EWMA variance.
        self._update_regime(innovation, valid, estimation_row)
        self._obs_count[valid] += 1

        if self._separate_var_corr or self._ewma_diagonal_only:
            self._var = np.where(
                valid,
                self._decay * self._var + (1.0 - self._decay) * innovation**2,
                self._var,
            )

        inv_std = None
        if self._separate_var_corr:
            has_var = valid & (self._var > _NUMERICAL_THRESHOLD)
            weight_sum = _ewma_weight_sum(self._decay, self._obs_count[has_var])
            inv_std = np.zeros_like(innovation)
            inv_std[has_var] = np.sqrt(weight_sum / self._var[has_var])

        if not self._ewma_diagonal_only and valid.any():
            self._update_ewma_covariance(innovation, valid, inv_std)

        if self._return_buffer is not None:
            if inv_std is not None:
                _update_hac_variance(
                    self._hac_var, self._return_buffer, innovation, valid, self._decay
                )
                innovation = innovation * inv_std
                return_buffer = self._standardized_return_buffer
            else:
                return_buffer = self._return_buffer
            self._update_hac_covariance(innovation, valid, return_buffer)

    def _clear_inactive_assets(self, newly_inactive: BoolArray) -> None:
        """Clear the history of assets that have just become inactive.

        Parameters
        ----------
        newly_inactive : ndarray of bool of shape (n_assets,)
            Inactive assets with at least one valid return since their last reset.
        """
        self._obs_count[newly_inactive] = 0
        if not self.assume_centered:
            self.location_[newly_inactive] = np.nan

        if self._separate_var_corr or self._ewma_diagonal_only:
            self._var[newly_inactive] = 0.0

        if not self._ewma_diagonal_only:
            state = self._corr_state if self._separate_var_corr else self._cov
            state[newly_inactive, :] = 0.0
            state[:, newly_inactive] = 0.0

        if self._return_buffer is not None:
            self._hac_state[newly_inactive, :] = 0.0
            self._hac_state[:, newly_inactive] = 0.0
            for past_innovation in self._return_buffer:
                past_innovation[newly_inactive] = np.nan
            if self._separate_var_corr:
                self._hac_var[newly_inactive] = 0.0
                for past_innovation in self._standardized_return_buffer:
                    past_innovation[newly_inactive] = np.nan
        elif self._separate_var_corr:
            self._pair_obs_count[newly_inactive, :] = 0
            self._pair_obs_count[:, newly_inactive] = 0

    def _update_regime(
        self,
        innovation: FloatArray,
        valid: BoolArray,
        estimation_row: BoolArray | None = None,
    ) -> None:
        """Update the STVU regime state using the previous bias-corrected EWMA estimate.

        Parameters
        ----------
        innovation : ndarray of shape (n_assets,)
            Raw returns or deviations from the lagged EWMA mean, zeroed for invalid
            observations.

        valid : ndarray of shape (n_assets,)
            Boolean mask of assets with valid returns and active status.

        estimation_row : ndarray of shape (n_assets,) or None
            Boolean mask restricting which assets contribute to STVU.
        """
        raw_var = (
            self._var
            if self._separate_var_corr or self._ewma_diagonal_only
            else np.diag(self._cov)
        )
        regime_valid = (
            valid
            & (self._obs_count >= self._min_observations)
            & (raw_var > _NUMERICAL_THRESHOLD)
        )
        if estimation_row is not None:
            regime_valid &= estimation_row
        active_idx = np.flatnonzero(regime_valid)
        n_active = active_idx.size
        if n_active < _MIN_ACTIVE_FOR_REGIME[self.regime_target]:
            return

        innovation_active = innovation[active_idx]

        match self.regime_target:
            case RegimeAdjustmentTarget.MAHALANOBIS:
                cov_active = self._get_bias_corrected_cov_for_regime(active_idx)
                try:
                    regime_statistic = squared_mahalanobis_dist(
                        X=innovation_active, covariance=cov_active
                    )
                except (ValueError, np.linalg.LinAlgError):
                    # A failed Cholesky decomposition leaves no usable distance.
                    return
            case RegimeAdjustmentTarget.DIAGONAL:
                weight_sum = _ewma_weight_sum(self._decay, self._obs_count[active_idx])
                if self._separate_var_corr:
                    var_bc = raw_var[active_idx] / weight_sum
                else:
                    # This matches the diagonal of the single-half-life transform.
                    var_bc = raw_var[active_idx] * (1.0 / np.sqrt(weight_sum)) ** 2
                regime_statistic = np.sum((innovation_active / np.sqrt(var_bc)) ** 2)
            case RegimeAdjustmentTarget.PORTFOLIO:
                cov_active = self._get_bias_corrected_cov_for_regime(active_idx)
                if self._regime_portfolio_weights is not None:
                    w = self._regime_portfolio_weights[:, active_idx]
                    keep = np.any(w > 0, axis=1)
                    if not np.any(keep):
                        return
                    w = w[keep]
                    w = w / w.sum(axis=1, keepdims=True)
                else:
                    w = inverse_volatility_weights(cov_active)[np.newaxis, :]
                r_ptf = w @ innovation_active
                var_ptf = np.sum((w @ cov_active) * w, axis=1)
                var_ptf = np.maximum(var_ptf, _NUMERICAL_THRESHOLD)
                regime_statistic = n_active * (r_ptf**2) / var_ptf

        # Each portfolio needs its own transformation because the square root and
        # logarithm are nonlinear.
        stats = np.atleast_1d(regime_statistic)
        match self.regime_method:
            case RegimeAdjustmentMethod.RMS:
                transformed_values = stats / n_active
            case RegimeAdjustmentMethod.FIRST_MOMENT:
                sqrt_stats = np.sqrt(np.maximum(stats, 0.0))
                if self.regime_target == RegimeAdjustmentTarget.PORTFOLIO:
                    denom = np.sqrt(n_active) * np.sqrt(2.0 / np.pi)
                else:
                    # E[chi_n] avoids the sqrt(n) bias for independent standard normal
                    # returns. DIAGONAL calibration is approximate for correlated or
                    # non-Gaussian returns and estimated variances.
                    denom = np.sqrt(2.0) * np.exp(
                        scs.gammaln(0.5 * (n_active + 1)) - scs.gammaln(0.5 * n_active)
                    )
                transformed_values = sqrt_stats / denom
            case RegimeAdjustmentMethod.LOG:
                if self.regime_target == RegimeAdjustmentTarget.PORTFOLIO:
                    kappa = np.log(n_active) + scs.digamma(0.5) + np.log(2.0)
                else:
                    kappa = scs.digamma(0.5 * n_active) + np.log(2.0)
                transformed_values = (
                    np.log(np.maximum(stats, _NUMERICAL_THRESHOLD)) - kappa
                )
        transformed = float(np.mean(transformed_values))

        if self._n_regime_observations == 0:
            self._regime_state = transformed
        else:
            self._regime_state = (
                self._regime_decay * self._regime_state
                + (1.0 - self._regime_decay) * transformed
            )
        self._n_regime_observations += 1

    def _update_ewma_covariance(
        self, innovation: FloatArray, valid: BoolArray, inv_std: FloatArray | None
    ) -> None:
        """Update the EWMA covariance or correlation state without HAC.

        Parameters
        ----------
        innovation : ndarray of shape (n_assets,)
            Raw returns or deviations from the lagged EWMA mean, zeroed for invalid
            observations.

        valid : ndarray of bool of shape (n_assets,)
            Active assets with valid returns at the current observation.

        inv_std : ndarray of shape (n_assets,) or None
            Inverse EWMA volatilities for separate half-lives, zero for assets at or
            below the variance threshold. None for a single half-life.
        """
        outer = np.outer(innovation, innovation)
        if inv_std is None:
            state = self._cov
        else:
            state = self._corr_state
            outer *= inv_std
            outer *= inv_std[:, None]

        decay = self._corr_decay
        outer *= 1.0 - decay
        if valid.all():
            state *= decay
            state += outer
            if self._separate_var_corr and self.hac_lags is None:
                self._pair_obs_count += 1
        else:
            pair_valid = np.outer(valid, valid)
            np.multiply(state, decay, out=state, where=pair_valid)
            np.add(state, outer, out=state, where=pair_valid)
            if self._separate_var_corr and self.hac_lags is None:
                self._pair_obs_count[pair_valid] += 1
            _repair_partial_ew_update(state, valid, self._obs_count, decay)

    def _update_hac_covariance(
        self, innovation: FloatArray, valid: BoolArray, return_buffer: deque[FloatArray]
    ) -> None:
        """Update the Bartlett matrix of exponentially weighted innovations in place.

        Parameters
        ----------
        innovation : ndarray of shape (n_assets,)
            Current innovations, standardized when using separate half-lives and zeroed
            for invalid observations.

        valid : ndarray of bool of shape (n_assets,)
            Active assets with valid returns at the current observation.

        return_buffer : deque of ndarray of shape (n_assets,)
            Past innovations on the same scale as `innovation`, oldest first.
        """
        decay = self._corr_decay
        lag_sum = _update_hac_buffer(return_buffer, innovation, valid, decay)
        if not valid.any():
            return

        # EW weights decay only for assets with valid returns. An asset with a missing
        # return can still contribute its past returns to the current lagged products.
        if valid.all():
            self._hac_state *= decay
        else:
            scale = np.where(valid, np.sqrt(decay), 1.0)
            self._hac_state *= scale
            self._hac_state *= scale[:, None]

        # We split the lag-zero term equally between the two symmetric terms so one
        # outer product suffices for all lags.
        cross = np.outer(innovation, (1.0 - decay) * (0.5 * innovation + lag_sum))
        self._hac_state += cross + cross.T

    def _reset(self) -> None:
        """Clear the fitted marker and optional state a refit may leave unused."""
        for attr in (
            _FITTED_ATTR,
            "_cov",
            "_var",
            "_corr_state",
            "_pair_obs_count",
            "_hac_state",
            "_hac_var",
            "_standardized_return_buffer",
        ):
            if hasattr(self, attr):
                delattr(self, attr)

    def __sklearn_tags__(self) -> sku.Tags:
        """Declare support for missing observations and inactive assets."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


def _reconstruct_dcc_covariance(
    corr_state: FloatArray, variance: FloatArray
) -> FloatArray:
    """Reconstruct a covariance matrix from a DCC correlation state and variances.

    Assets with `variance` or `corr_state` diagonal at or below
    `_NUMERICAL_THRESHOLD` have their off-diagonal covariances set to zero.

    Parameters
    ----------
    corr_state : ndarray of shape (n_assets, n_assets)
        Raw or bias-corrected DCC correlation accumulator.

    variance : ndarray of shape (n_assets,)
        Per-asset variances.

    Returns
    -------
    covariance : ndarray of shape (n_assets, n_assets)
        Reconstructed covariance matrix.
    """
    variance = np.maximum(variance, 0.0)
    diag_corr = np.diag(corr_state)
    valid = (variance > _NUMERICAL_THRESHOLD) & (diag_corr > _NUMERICAL_THRESHOLD)

    inv_diag_sqrt = np.zeros_like(diag_corr)
    inv_diag_sqrt[valid] = 1.0 / np.sqrt(diag_corr[valid])

    corr = corr_state * inv_diag_sqrt
    corr *= inv_diag_sqrt[:, None]
    np.clip(corr, -1.0, 1.0, out=corr)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    cov = corr_to_cov(corr, np.sqrt(variance))
    np.fill_diagonal(cov, variance)
    return cov
