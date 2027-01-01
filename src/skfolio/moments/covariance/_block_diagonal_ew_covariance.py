"""Block-diagonal exponentially weighted covariance estimation."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.sparse as sps
import scipy.spatial.distance as scd
import sklearn.utils as sku
import sklearn.utils.validation as skv
from scipy.signal import lfilter
from scipy.sparse.csgraph import connected_components

from skfolio.containers import MISSING_CATEGORY_CODE
from skfolio.moments.covariance._base import BaseCovariance
from skfolio.moments.covariance._ew_covariance import EWCovariance
from skfolio.moments.covariance._utils import _update_ew_covariance
from skfolio.typing import ArrayLike, BoolArray, FloatArray, IntArray
from skfolio.utils.stats import cov_nearest, cov_to_corr
from skfolio.utils.tools import (
    _find_stack_level,
    _validate_bool,
    _validate_mask,
    _validate_unit_interval,
    apply_window_size,
)

_FITTED_ATTR = "covariance_"
_WEAK_CORRELATION = 0.20
_CORR_NOISE_MULTIPLIER = 5.0
_BUFFER_HALF_LIVES = 8
_MIN_BUFFER_MULTIPLIER = 1.5


class BlockDiagonalEWCovariance(BaseCovariance):
    r"""Block-diagonal exponentially weighted covariance estimator.

    This estimator imposes a block-diagonal structure on the covariance matrix to reduce
    estimation noise. It assumes that asset returns can be strongly correlated within
    groups of related assets but are uncorrelated across groups.

    A common application in factor risk models is the estimation of idiosyncratic
    covariance. After accounting for common factors, most asset pairs are expected to
    have little residual correlation. However, linked securities, such as different
    share classes of the same issuer, can still exhibit strong idiosyncratic
    correlations. Ignoring these correlations can lead an optimizer to overestimate
    diversification.

    By default, the estimator infers groups from correlations between asset returns. You
    can also specify known groups with `group_labels` in `fit` or `partial_fit`. Set
    `corr_threshold=1` to use only the supplied groups or keep the default to infer
    additional links from returns.

    Each group forms one block of the covariance matrix. The estimator retains the
    signed correlations within each block or re-estimates them jointly on shared
    observations. It sets covariances between groups to zero. The resulting covariance
    matrix is therefore positive semidefinite by construction. The estimator preserves
    the variances estimated by :class:`~skfolio.moments.EWCovariance`.

    Assets with the same label stay together regardless of their correlation. Each asset
    without a label starts in its own group. The estimator uses complete linkage to
    merge groups. Two groups can merge only if every absolute correlation across the
    groups exceeds the threshold for that pair. Among eligible groups, the pair with the
    largest minimum absolute correlation merges first. This repeats until no more groups
    can merge. Ties can depend on asset order.

    Parameters
    ----------
    half_life : float, default=126
        Number of observations over which the weight of a return is halved.

    min_observations : int or None, default=40
        Minimum number of valid returns required to estimate each asset's variance and
        covariances. The same minimum applies to observations shared by all members of
        a known or merged group. If None, use the integer part of `half_life`, with a
        minimum of one.

    assume_centered : bool, default=True
        If True, assume returns have zero mean. Otherwise, subtract the exponentially
        weighted mean estimated from previous returns.

    window_size : int, optional
        Number of observations to retain from the end of the initial batch. Subsequent
        calls to `partial_fit` use all new observations.

    corr_threshold : float, default=0.5
        Minimum absolute correlation in :math:`[0, 1]` for merging groups. The absolute
        correlation of every pair of assets across the two groups must strictly exceed
        the threshold for that pair.

        At 0, only the adaptive threshold applies. With `adaptive_corr_threshold=False`
        and `corr_threshold=0`, any nonzero correlation passes the threshold.

        Set to 1 to keep only the groups supplied through `group_labels`. Without
        labels, this yields a diagonal covariance matrix.

    adaptive_corr_threshold : bool, default=True
        If True, increase the threshold for pairs with few effective observations to
        reduce the risk of grouping unrelated assets by chance. Assets with the same
        supplied label always stay together.

    nearest : bool, default=True
        If True, apply the nearest positive definite covariance correction separately to
        each block.

    higham : bool, default=False
        If True, apply Higham's algorithm before clipping the eigenvalues of the
        correlation matrix. Otherwise, use eigenvalue clipping alone.

    higham_max_iteration : int, default=100
        Maximum number of iterations of Higham's algorithm.

    Attributes
    ----------
    covariance_ : ndarray of shape (n_assets, n_assets)
        Estimated covariance matrix. Assets in the same group need not be adjacent.
        Inactive assets and assets without a variance estimate have NaN covariances.

    labels_ : ndarray of shape (n_assets,)
        Integer labels of the final groups. Assets in the same group have the same
        label. Inactive assets and assets without a variance estimate have label -1.
        Each call to `fit` or `partial_fit` recomputes the labels.

    location_ : ndarray of shape (n_assets,)
        Exponentially weighted mean of each asset's returns, or zeros when
        `assume_centered=True`.

    n_features_in_ : int
        Number of assets seen during `fit`.

    feature_names_in_ : ndarray of shape (n_assets,)
        Names of assets seen during `fit`. Defined only when `X` has asset names that
        are all strings.

    Notes
    -----
    **Correlation thresholding**

    In :class:`~skfolio.prior.CharacteristicsFactorModel`, correlation thresholding can
    identify linked securities from idiosyncratic returns [1]_. The threshold determines
    which groups to merge. Keeping entire covariance blocks preserves positive
    semidefiniteness [2]_.

    The adaptive threshold for assets :math:`i` and :math:`j` is

    .. math::

        \max\left(\tau, \frac{5}{\sqrt{\min(N_i, N_j)}}\right),

    where :math:`\tau` is `corr_threshold` and :math:`N_i = 1 / \sum_t w_{it}^2` is the
    effective number of observations based on normalized EW weights. The multiplier of 5
    is a heuristic to limit spurious links. With the defaults, the threshold decreases
    from about 0.79 at 40 valid observations per asset to 0.50 at 103. A short half-life
    can keep it above 1 and prevent all inferred merges.

    **Late listings and missing returns**

    Full-history correlations determine which groups merge but can underestimate the
    correlation between share classes listed at different times. To reduce this bias,
    the estimator re-estimates correlations on observations shared by all members of
    each known group. When a known group with different listing dates merges, this rule
    applies to the entire merged group. Other merged groups retain full-history
    covariances.

    A change in a known group's label or active members restarts its shared history. For
    merged groups, the history starts no earlier than the latest activation. The maximum
    window is the larger of eight half-lives and 1.5 times `min_observations`, rounded
    up.

    Using the same observations and EW weights for all pairs yields a positive
    semidefinite correlation matrix. Rescaling by full-history volatilities preserves
    this property. If fewer than `min_observations` are shared or any member has zero
    variance on those observations, the entire block uses full-history covariances.

    References
    ----------
    .. [1] "The Elements of Quantitative Investing", Section 6.4.4, Wiley Finance,
        Giuseppe A. Paleologo (2025).

    .. [2] "Retaining positive definiteness in thresholded matrices", Linear Algebra and
        its Applications, Dominique Guillot and Bala Rajaratnam (2012).

    Examples
    --------
    Consider the idiosyncratic returns of three assets A, B and C. A has a correlation
    of 0.87 with B and 0.71 with C. At a threshold of 0.5, A and B merge first. C
    remains separate because its correlation with B is only 0.41.

    >>> from skfolio.moments import BlockDiagonalEWCovariance
    >>> X = [[-1, -2, -1], [0, 1, -1], [0, 0, 1], [1, 1, 1]]
    >>> model = BlockDiagonalEWCovariance(
    ...     min_observations=4, corr_threshold=0.5, adaptive_corr_threshold=False
    ... )
    >>> model.fit(X)
    BlockDiagonalEWCovariance(...)
    >>> model.labels_
    array([0, 0, 1])
    >>> model.covariance_.round(2)
    array([[0.5 , 0.75, 0.  ],
           [0.75, 1.49, 0.  ],
           [0.  , 0.  , 1.  ]])

    In this example, pairwise correlation thresholding would set only the covariance
    between B and C to zero. The resulting matrix would have a negative eigenvalue
    (-0.085). The block-diagonal estimate above has a minimum eigenvalue of 0.099.

    Now suppose B and C are share classes of the same issuer and A is an American
    depositary receipt (ADR) with a missing issuer label. The issuer labels keep B and C
    together. A joins their group because its absolute correlation with each exceeds
    0.5.

    >>> model.fit(X, group_labels=[None, "issuer", "issuer"])
    BlockDiagonalEWCovariance(...)
    >>> model.labels_
    array([0, 0, 0])
    """

    labels_: IntArray

    __metadata_request__fit: ClassVar[dict[str, bool]] = {"active_mask": True}
    __metadata_request__partial_fit: ClassVar[dict[str, bool]] = {"active_mask": True}

    def __init__(
        self,
        half_life: float = 126,
        min_observations: int | None = 40,
        assume_centered: bool = True,
        window_size: int | None = None,
        corr_threshold: float = 0.5,
        adaptive_corr_threshold: bool = True,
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
        self.corr_threshold = corr_threshold
        self.adaptive_corr_threshold = adaptive_corr_threshold

    def fit(
        self,
        X: ArrayLike,
        y: None = None,
        *,
        group_labels: ArrayLike | None = None,
        active_mask: ArrayLike | None = None,
    ) -> BlockDiagonalEWCovariance:
        """Fit the block-diagonal EW covariance estimator.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            Asset returns. May contain NaN for holidays, late listings and delistings.

        y : Ignored
            Not used, present for API consistency by convention.

        group_labels : array-like of shape (n_assets,) or (n_observations, n_assets)
            Optional string or integer labels identifying known groups, either fixed or
            specified at each observation. Assets with the same label stay together, so
            broad labels such as industry can prevent stronger links across groups.

            Missing labels (e.g. `None` or NaN) and the integer `-1` indicate assets
            without a known group. These assets can still join a group when
            `corr_threshold` is less than 1.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Boolean mask indicating which assets are active at each observation. An
            inactive asset leaves its known group and its EW estimates are reset. A
            missing return for an active asset counts as a holiday. Without
            `active_mask`, the first valid return marks the start of the asset's
            history.

        Returns
        -------
        self : BlockDiagonalEWCovariance
            Fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the labels or active mask do not match `X`.

        Warns
        -----
        UserWarning
            If a known group has more assets than shared observations or its weakest
            absolute correlation is below 0.20. The size check waits for
            `min_observations` observations with unchanged membership. The correlation
            check requires that many observations shared by all members.
        """
        self._reset()
        return self.partial_fit(
            X, y, group_labels=group_labels, active_mask=active_mask
        )

    def partial_fit(
        self,
        X: ArrayLike,
        y: None = None,
        *,
        group_labels: ArrayLike | None = None,
        active_mask: ArrayLike | None = None,
    ) -> BlockDiagonalEWCovariance:
        """Incrementally fit the block-diagonal EW covariance estimator.

        Each call updates the covariance estimator and recomputes the groups.

        Parameters
        ----------
        X : array-like of shape (n_observations, n_assets)
            New asset returns.

        y : Ignored
            Not used, present for API consistency by convention.

        group_labels : array-like of shape (n_assets,) or (n_observations, n_assets)
            Optional string or integer group labels, as in `fit`. Supply them on every
            update, even for fixed groups. Use the same label for the same group across
            calls. Changing a group's label or its active members resets its shared
            history. Omitting the labels removes all known groups and clears their
            shared history. The full-universe EW estimates continue to update.

        active_mask : array-like of shape (n_observations, n_assets), optional
            Active assets at each observation, as in `fit`.

        Returns
        -------
        self : BlockDiagonalEWCovariance
            Updated estimator.

        Raises
        ------
        ValueError
            If a parameter is invalid or the labels or active mask do not match `X`.

        Warns
        -----
        UserWarning
            When a known group first meets either warning condition described in `fit`.
            Each group is reported at most once per condition until the next fit.
        """
        first_call = not hasattr(self, _FITTED_ATTR)
        X = skv.validate_data(
            self, X, reset=first_call, dtype=float, ensure_all_finite="allow-nan"
        )

        n_observations, n_assets = X.shape

        active_mask = _validate_mask(X=X, mask=active_mask, name="active_mask")

        if first_call:
            self._validate_params()
            self._initialize()
            # The full universe and known groups must start with the same observations.
            X = apply_window_size(X, window_size=self.window_size)
            if active_mask is not None:
                active_mask = active_mask[-len(X) :]

        memberships = _current_groups(
            group_labels=group_labels,
            active_mask=active_mask,
            n_observations=n_observations,
            n_assets=n_assets,
            window_size=len(X),
        )

        self._ew_covariance.partial_fit(X, active_mask=active_mask)
        self.location_ = self._ew_covariance.location_
        full_covariance = self._ew_covariance.covariance_
        available = np.isfinite(full_covariance.diagonal())

        known_groups = self._update_known_groups(
            X=X, memberships=memberships, available=available
        )

        if self.corr_threshold < 1:
            self._update_return_buffer(X=X, active_mask=active_mask)

        self.covariance_, self.labels_ = self._compute_block_diagonal_covariance(
            full_covariance=full_covariance,
            available=available,
            known_groups=known_groups,
        )
        return self

    def _validate_params(self) -> None:
        """Validate the correlation thresholding parameters."""
        _validate_unit_interval(self.corr_threshold, "corr_threshold")
        _validate_bool(self.adaptive_corr_threshold, "adaptive_corr_threshold")

    def _initialize(self) -> None:
        """Initialize internal estimator state."""
        # We apply the nearest positive definite correction to the final blocks only.
        self._ew_covariance = EWCovariance(
            half_life=self.half_life,
            min_observations=self.min_observations,
            assume_centered=self.assume_centered,
            nearest=False,
        )
        self._group_history: dict[tuple[int, ...], _GroupState] = {}
        self._warned_groups: set[tuple[object, str]] = set()
        self._n_active_observations = np.zeros(self.n_features_in_, dtype=int)
        self._return_buffer: FloatArray | None = None
        self._buffer_n_seen = 0

    def _update_return_buffer(
        self, X: FloatArray, active_mask: BoolArray | None
    ) -> None:
        """Retain recent returns for known groups with late listings that may merge.

        Parameters
        ----------
        X : ndarray of shape (n_observations, n_assets)
            Returns from the current batch.

        active_mask : ndarray of shape (n_observations, n_assets) or None
            Assets active at each observation. Without a mask, leading NaNs indicate
            that the asset has no return history yet.
        """
        # We count observations since activation, including holidays. Counting valid
        # returns alone would confuse different trading calendars with late listings.
        counts = self._n_active_observations
        counts += len(X)
        if active_mask is not None:
            # Counting back to the last inactive observation excludes earlier listings.
            inactive = ~active_mask.all(axis=0)
            counts[inactive] = np.argmin(active_mask[::-1, inactive], axis=0)
        else:
            # Only assets without a return history need a search for the first return.
            pending = (counts == len(X)) & np.isnan(X[0])
            if pending.any():
                valid = np.isfinite(X[:, pending])
                counts[pending] = np.where(
                    valid.any(axis=0), len(X) - valid.argmax(axis=0), 0
                )

        # A group can only use observations since its last membership change and the
        # listing of its newest member. Once a group needs earlier batches, we know
        # that the entire current batch must be appended.
        window_size = 0
        if self._group_history and np.ptp(counts) > 0:
            for members, state in self._group_history.items():
                active_counts = counts[list(members)]
                n_active = active_counts.min()
                if n_active == active_counts.max():
                    continue
                window_size = max(window_size, min(state.n_observations, n_active))
                if window_size > len(X):
                    break

        if window_size == 0:
            self._return_buffer = None
            self._buffer_n_seen = 0
            return

        # Holidays occupy space in the buffer but do not count toward the minimum.
        # We allow up to a third of a full window to have missing returns.
        min_window = _MIN_BUFFER_MULTIPLIER * self._ew_covariance._min_observations
        limit = int(np.ceil(max(_BUFFER_HALF_LIVES * self.half_life, min_window)))
        window_size = min(window_size, limit)
        if self._return_buffer is None or window_size <= len(X):
            self._return_buffer = X[-window_size:].copy()
            self._buffer_n_seen = len(self._return_buffer)
            return

        # The circular buffer grows only as returns arrive. Once full, each new
        # observation replaces the oldest without copying the entire history.
        start = self._buffer_n_seen
        self._buffer_n_seen += len(X)
        capacity = len(self._return_buffer)
        if capacity < min(self._buffer_n_seen, limit):
            size = min(max(2 * capacity, self._buffer_n_seen), limit)
            buffer = np.zeros((size, self.n_features_in_))
            buffer[:capacity] = self._return_buffer
            self._return_buffer = buffer
        self._return_buffer[np.arange(start, self._buffer_n_seen) % limit] = X

    def _compute_block_diagonal_covariance(
        self,
        full_covariance: FloatArray,
        available: BoolArray,
        known_groups: dict[tuple[int, ...], FloatArray | None],
    ) -> tuple[FloatArray, IntArray]:
        """Group available assets and assemble the covariance blocks.

        Parameters
        ----------
        full_covariance : ndarray of shape (n_assets, n_assets)
            Full covariance matrix before grouping.

        available : ndarray of shape (n_assets,)
            Assets with available estimates that can join a group.

        known_groups : dict
            Asset indices that must stay together, mapped to their shared-history
            correlation matrix or None to use full-history covariances.

        Returns
        -------
        covariance : ndarray of shape (n_assets, n_assets)
            Block-diagonal covariance with the original variances.

        labels : ndarray of shape (n_assets,)
            Integer group assignments with -1 for unavailable assets.
        """
        # We use full-history correlations to decide which groups can merge, even when
        # we estimate correlations within the resulting groups on shared observations.
        labels = _cluster_assets(
            full_covariance=full_covariance,
            available=available,
            corr_threshold=self._get_corr_threshold(),
            known_groups=[np.asarray(idx) for idx in known_groups],
        )

        buffer = self._return_buffer
        windows = self._merged_group_windows(labels=labels, known_groups=known_groups)
        variances = full_covariance.diagonal()
        covariance = np.diag(variances)
        for idx in _split_groups(labels):
            ix = np.ix_(idx, idx)
            window_size = windows.get(labels[idx[0]])
            if buffer is None or window_size is None:
                group_corr = known_groups.get(tuple(idx))
            else:
                # We exclude returns before the last activation of any member,
                # including assets that joined the group through complete linkage.
                end = self._buffer_n_seen
                n_active = self._n_active_observations[idx].min()
                n = min(window_size, n_active, end, len(buffer))
                indices = np.arange(end - n, end) % len(buffer)
                # Replacing only the known correlations can make the block indefinite,
                # so we re-estimate the entire block on the same observations.
                group_corr = self._update_group_correlation(
                    X=buffer[np.ix_(indices, idx)], state=_GroupState()
                )

            if group_corr is None:
                block = full_covariance[ix]
            else:
                std = np.sqrt(variances[idx])
                block = np.outer(std, std)
                block *= group_corr
                np.fill_diagonal(block, variances[idx])

            if self.nearest:
                block = cov_nearest(
                    block,
                    higham=self.higham,
                    higham_max_iteration=self.higham_max_iteration,
                )

            covariance[ix] = block

        covariance[~available] = np.nan
        covariance[:, ~available] = np.nan

        # Group labels initially refer to asset indices. We number the final groups
        # consecutively, starting at zero.
        _, labels[available] = np.unique(labels[available], return_inverse=True)
        labels[~available] = MISSING_CATEGORY_CODE

        return covariance, labels

    def _merged_group_windows(
        self,
        labels: IntArray,
        known_groups: dict[tuple[int, ...], FloatArray | None],
    ) -> dict[int, int]:
        """Find the history available to each group affected by late listings.

        Parameters
        ----------
        labels : ndarray of shape (n_assets,)
            Group assignments after complete linkage.

        known_groups : dict
            Known group members mapped to their shared-history correlations or None
            while their estimates are unavailable.

        Returns
        -------
        windows : dict
            Group labels mapped to the number of observations since the most recent
            membership change among their known groups.
        """
        if self._return_buffer is None:
            return {}

        sizes = np.bincount(labels)
        windows = {}
        late_listings = set()
        for members, corr in known_groups.items():
            label = labels[members[0]]

            # A known group that stayed separate already has its own estimate.
            if sizes[label] == len(members):
                continue

            # A zero window keeps the full block until all known groups are ready.
            length = 0 if corr is None else self._group_history[members].n_observations
            windows[label] = min(windows.get(label, length), length)
            if np.ptp(self._n_active_observations[list(members)]):
                late_listings.add(label)

        return {label: windows[label] for label in late_listings if windows[label]}

    def _get_corr_threshold(self) -> float | FloatArray:
        """Determine the minimum absolute correlation for inferring groups.

        Returns
        -------
        corr_threshold : float or ndarray of shape (n_assets,)
            Fixed threshold or one threshold per asset based on the effective number of
            observations used to estimate its correlations.
        """
        if not self.adaptive_corr_threshold or self.corr_threshold == 1:
            return self.corr_threshold

        decay = self._ew_covariance._decay
        # The effective sample size is the reciprocal of the sum of squared normalized
        # EW weights. Assets without observations are excluded from clustering.
        decay_power = decay**self._ew_covariance._obs_count
        n_eff = (1 + decay) / (1 - decay) * (1 - decay_power) / (1 + decay_power)
        threshold = _CORR_NOISE_MULTIPLIER / np.sqrt(np.maximum(n_eff, 1))
        threshold = np.maximum(self.corr_threshold, threshold)

        # A common threshold requires only one comparison per pair during clustering.
        if np.all(threshold == threshold[0]):
            return float(threshold[0])

        return threshold

    def _update_known_groups(
        self,
        X: FloatArray,
        memberships: list[_GroupMembership],
        available: BoolArray,
    ) -> dict[tuple[int, ...], FloatArray | None]:
        """Update the return history of each group specified by `group_labels`.

        Parameters
        ----------
        X : ndarray of shape (n_observations, n_assets)
            Returns from the current batch.

        memberships : list of _GroupMembership
            Current members of each known group and when the membership last changed.

        available : ndarray of shape (n_assets,)
            Assets with available estimates that can join a group.

        Returns
        -------
        known_groups : dict
            Each key contains the indices of at least two available group members. Its
            value is their shared-history correlation matrix, or None if the group must
            use full-history covariances.

        Warns
        -----
        UserWarning
            When a known group has weak correlations or too few observations with valid
            returns for all members.
        """
        previous_history = self._group_history
        self._group_history = {}

        known_groups = {}
        issues = []
        for group in memberships:
            idx = group.asset_indices
            members = tuple(idx)
            # We can reuse the previous observations only if the label and members
            # stayed the same throughout the batch.
            state = previous_history.get(members)
            if state is None or group.start > 0 or state.label != group.label:
                state = _GroupState(label=group.label)

            self._group_history[members] = state

            group_corr = self._update_group_correlation(
                X=X[group.start :, idx], state=state
            )

            # During warm-up, we keep the assets with variance estimates together. The
            # other members join the group as their estimates become available.
            available_idx = idx[available[idx]]
            if len(available_idx) == len(idx):
                known_groups[members] = group_corr
                issues.extend(
                    self._check_group(group=group, state=state, corr=group_corr)
                )
            elif len(available_idx) >= 2:
                known_groups[tuple(available_idx)] = None

        if issues:
            details = ", ".join(issues[:5])
            if len(issues) > 5:
                details += f", ... ({len(issues)} issues in total)"
            message = (
                f"Check the supplied group assignments for {details}. These groups "
                "have more assets than shared observations or contain pairs with "
                f"absolute correlations below {_WEAK_CORRELATION:.2f}."
            )

            if self.corr_threshold < 1:
                message += (
                    " Keeping these assets together can prevent a member from joining "
                    "a group of more strongly correlated assets."
                )
            warnings.warn(message, UserWarning, stacklevel=_find_stack_level())

        return known_groups

    def _update_group_correlation(
        self, X: FloatArray, state: _GroupState
    ) -> FloatArray | None:
        """Estimate the correlation using only observations shared by all members.

        Parameters
        ----------
        X : ndarray of shape (n_observations, n_assets)
            Returns for all group members over the observations to include.

        state : _GroupState
            EW history of the group to update in place.

        Returns
        -------
        corr : ndarray of shape (n_assets, n_assets) or None
            Correlations estimated on shared observations, or None during warm-up or if
            any member has zero variance over those observations.
        """
        decay = self._ew_covariance._decay
        min_observations = self._ew_covariance._min_observations
        state.n_observations += len(X)
        valid = np.isfinite(X)
        if not valid.all():
            X = X[valid.all(axis=1)]

        state.n_shared_observations += len(X)
        if state.covariance is None:
            if state.n_shared_observations == 0:
                return None

            n_assets = X.shape[1]
            state.covariance = np.zeros((n_assets, n_assets))
            if not self.assume_centered:
                state.mean = np.zeros((1, n_assets))

        if len(X):
            if state.mean is not None:
                # The filter outputs the previous EW mean at each observation. Its final
                # state is the mean to subtract at the next observation.
                lagged_mean, state.mean = lfilter(
                    [0, 1 - decay], [1, -decay], X, axis=0, zi=state.mean
                )
                X = X - lagged_mean
            _update_ew_covariance(
                covariance=state.covariance, innovations=X, decay=decay
            )

        # A member may have positive full-history variance but no variation over the
        # shared observations. We keep the history and use the full block until a
        # correlation can be estimated for every member.
        if state.n_shared_observations < min_observations or np.any(
            state.covariance.diagonal() <= 0
        ):
            return None

        # The same bias correction applies to every member, so it cancels when we
        # convert the covariance matrix to a correlation matrix.
        return cov_to_corr(state.covariance)[0]

    def _check_group(
        self,
        group: _GroupMembership,
        state: _GroupState,
        corr: FloatArray | None,
    ) -> list[str]:
        """Report each issue with a known group once per fit.

        Parameters
        ----------
        group : _GroupMembership
            Label and active members of the known group.

        state : _GroupState
            History of the group since its membership last changed.

        corr : ndarray of shape (n_members, n_members) or None
            EW correlations estimated on shared observations, if available.

        Returns
        -------
        issues : list of str
            New warnings about too few shared observations or weak correlations.
        """
        if state.n_observations < self._ew_covariance._min_observations:
            return []

        idx = group.asset_indices
        issues = []

        if (
            state.n_shared_observations < len(idx)
            and (group.label, "size") not in self._warned_groups
        ):
            issues.append(
                f"{group.label!r} ({len(idx)} assets, "
                f"{state.n_shared_observations} shared observations)"
            )
            self._warned_groups.add((group.label, "size"))

        if corr is None or (group.label, "weak") in self._warned_groups:
            return issues

        abs_corr = np.abs(corr)
        if np.min(abs_corr) < _WEAK_CORRELATION:
            i, j = np.unravel_index(np.argmin(abs_corr), abs_corr.shape)
            assets = (
                self.feature_names_in_[idx]
                if hasattr(self, "feature_names_in_")
                else idx
            )
            issues.append(
                f"{group.label!r} (assets {assets[i]} and {assets[j]}, "
                f"correlation {corr[i, j]:.3f})"
            )
            self._warned_groups.add((group.label, "weak"))

        return issues

    def _reset(self) -> None:
        """Reset fitted state for a new learning run."""
        if hasattr(self, _FITTED_ATTR):
            delattr(self, _FITTED_ATTR)

    def __sklearn_tags__(self) -> sku.Tags:
        """Declare support for missing observations.

        Returns
        -------
        tags : Tags
            Scikit-learn estimator tags.
        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


class _GroupMembership(NamedTuple):
    """Active members of a known group at the last observation of a batch.

    Parameters
    ----------
    label : object
        Group label supplied by the user.

    asset_indices : ndarray of shape (n_members,)
        Indices of active assets in this group.

    start : int
        Index of the first observation in the batch since membership last changed. Zero
        indicates that membership was constant throughout the batch.
    """

    label: object
    asset_indices: IntArray
    start: int


def _current_groups(
    group_labels: ArrayLike | None,
    active_mask: BoolArray | None,
    n_observations: int,
    n_assets: int,
    window_size: int,
) -> list[_GroupMembership]:
    """Find the active assets in each known group and when the group last changed.

    Parameters
    ----------
    group_labels : array-like or None
        One label per asset or per observation and asset.

    active_mask : ndarray of shape (window_size, n_assets) or None
        Active assets at each retained observation.

    n_observations : int
        Number of observations in the current batch before applying `window_size`.

    n_assets : int
        Number of assets.

    window_size : int
        Number of observations retained from the current batch.

    Returns
    -------
    memberships : list of _GroupMembership
        Known groups with at least two active members at the last observation.

    Raises
    ------
    ValueError
        If the labels do not match the return matrix.
    """
    if group_labels is None:
        return []

    labels = np.asarray(group_labels, dtype=object)
    if labels.shape not in ((n_assets,), (n_observations, n_assets)):
        raise ValueError(
            f"group_labels must have shape ({n_assets},) or "
            f"({n_observations}, {n_assets}), got {labels.shape}."
        )

    # We encode fixed labels once, before applying the time-varying mask. Shifting the
    # missing code from -1 to 0 keeps all codes nonnegative for np.bincount.
    labels = np.atleast_2d(labels)[-window_size:]
    codes, levels = pd.factorize(labels.ravel())
    codes = codes.reshape(labels.shape)
    codes += 1
    levels = np.insert(levels, 0, MISSING_CATEGORY_CODE)
    if active_mask is not None and not active_mask.all():
        codes = np.where(active_mask, codes, 0)

    # When an asset changes groups, we restart both estimates at the first observation
    # with the new label. Only the last change for each group matters.
    starts = np.zeros(len(levels), dtype=int)
    obs_idx, asset_idx = np.nonzero(codes[1:] != codes[:-1])
    previous_codes = codes[obs_idx, asset_idx]
    new_codes = codes[obs_idx + 1, asset_idx]
    np.maximum.at(starts, previous_codes, obs_idx + 1)
    np.maximum.at(starts, new_codes, obs_idx + 1)

    memberships = []
    for idx in _split_groups(codes[-1]):
        code = codes[-1, idx[0]]
        if levels[code] != MISSING_CATEGORY_CODE:
            memberships.append(
                _GroupMembership(
                    label=levels[code], asset_indices=idx, start=int(starts[code])
                )
            )

    return memberships


@dataclass(slots=True)
class _GroupState:
    """Track observations with valid returns for all assets in a group.

    Known groups retain their history across calls to `partial_fit`. A change in the
    group label or its active members starts a new history.

    Parameters
    ----------
    label : object, optional
        Supplied group label, or None for a merged group.

    n_observations : int, default=0
        Number of observations since the label or active members last changed.

    n_shared_observations : int, default=0
        Number of observations shared by all members.

    covariance : ndarray or None, optional
        EW covariance before bias correction, estimated on shared observations.

    mean : ndarray or None, optional
        Last EW mean when the returns are not assumed to be centered.
    """

    label: object = None
    n_observations: int = 0
    n_shared_observations: int = 0
    covariance: FloatArray | None = None
    mean: FloatArray | None = None


def _split_groups(labels: IntArray) -> list[IntArray]:
    """Return asset indices for groups with at least two members.

    Parameters
    ----------
    labels : ndarray of shape (n_assets,)
        Nonnegative integer group assignments.

    Returns
    -------
    groups : list of ndarray
        Asset indices for each group with at least two members.
    """
    # A stable sort preserves asset order within each group so that its indices match
    # the key used to look up its correlations.
    order = np.argsort(labels, kind="stable")
    sizes = np.bincount(labels)
    ends = sizes.cumsum()
    starts = ends - sizes
    return [order[starts[i] : ends[i]] for i in np.flatnonzero(sizes > 1)]


def _cluster_assets(
    full_covariance: FloatArray,
    available: BoolArray,
    corr_threshold: float | FloatArray,
    known_groups: list[IntArray],
) -> IntArray:
    """Merge groups by complete linkage on absolute correlations.

    Parameters
    ----------
    full_covariance : ndarray of shape (n_assets, n_assets)
        Covariance matrix estimated before grouping.

    available : ndarray of shape (n_assets,)
        Assets with available estimates that can join a group.

    corr_threshold : float or ndarray of shape (n_assets,)
        Minimum absolute correlation for merging groups. Each pair across groups must
        strictly exceed both assets' thresholds.

    known_groups : list of ndarray
        Asset indices for each known group. All members of a known group stay together.

    Returns
    -------
    labels : ndarray of shape (n_assets,)
        Group assignments.
    """
    labels = np.arange(len(full_covariance))
    representatives = labels.copy()

    for idx in known_groups:
        representatives[idx] = idx[0]

    if np.all(corr_threshold >= 1):
        return representatives

    similarity, _ = cov_to_corr(full_covariance)
    np.abs(similarity, out=similarity)
    if isinstance(corr_threshold, np.ndarray):
        # Rounding can put the correlation of identical assets just above one. An
        # infinite threshold prevents a spurious merge without clipping the matrix.
        threshold = np.where(corr_threshold >= 1, np.inf, corr_threshold)
        adjacency = similarity > threshold
        adjacency &= similarity > threshold[:, None]
    else:
        adjacency = similarity > corr_threshold

    # The first asset represents its group. We check each pair before taking the minimum
    # because the weakest correlation and the highest threshold can belong to different
    # pairs.
    for idx in known_groups:
        for matrix in (similarity, adjacency):
            matrix[idx[0]] = matrix[idx].min(axis=0)
            matrix[:, idx[0]] = matrix[:, idx].min(axis=1)

    excluded = ~available | (representatives != labels)
    adjacency[excluded] = False
    adjacency[:, excluded] = False
    np.fill_diagonal(adjacency, False)
    if not adjacency.any():
        return representatives

    # Assets in different connected components cannot merge. Within a component, we only
    # need complete linkage if some pairs fail the threshold.
    _, components = connected_components(sps.csr_array(adjacency), directed=False)
    np.fill_diagonal(adjacency, True)
    for idx in _split_groups(components):
        ix = np.ix_(idx, idx)
        eligible = adjacency[ix]
        if eligible.all():
            labels[idx] = idx[0]
            continue

        # We compare correlations before subtracting them from one to preserve the
        # strict threshold under rounding. Eligible pairs have distances in [0, 1]. A
        # distance of 2 prevents a merge when we cut the hierarchy at 1.
        abs_corr = scd.squareform(similarity[ix], checks=False)
        condensed_distance = np.where(
            scd.squareform(eligible, checks=False), np.maximum(0, 1 - abs_corr), 2
        )
        linkage_matrix = sch.linkage(condensed_distance, method="complete")
        clusters = sch.fcluster(linkage_matrix, t=1, criterion="distance")
        # SciPy numbers clusters from one. Using asset indices as labels keeps clusters
        # in different components distinct.
        labels[idx] = idx[clusters - 1]

    return labels[representatives]
