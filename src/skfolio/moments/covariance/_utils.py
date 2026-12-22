"""Shared utilities for covariance estimators."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np

from skfolio.typing import BoolArray, FloatArray, IntArray
from skfolio.utils.stats import is_cholesky_dec


def _update_ew_covariance(
    covariance: FloatArray, innovations: FloatArray, decay: float
) -> None:
    """Update the EW covariance in place from complete observations.

    The weighted Gram matrix applies all updates in one matrix multiplication.

    Parameters
    ----------
    covariance : ndarray of shape (n_assets, n_assets)
        Uncorrected EW covariance before the update.

    innovations : ndarray of shape (n_observations, n_assets)
        Returns relative to the lagged EW mean, or raw returns when `assume_centered` is
        True. All assets must have valid returns at every observation.

    decay : float
        Decay factor per observation.
    """
    n_observations = len(innovations)
    weights = (1.0 - decay) * decay ** np.arange(n_observations - 1, -1, -1)
    weighted_returns = innovations * np.sqrt(weights)[:, None]
    covariance *= decay**n_observations
    covariance += weighted_returns.T @ weighted_returns


def _repair_partial_ew_update(
    state: FloatArray, valid: BoolArray, observation_counts: IntArray, decay: float
) -> None:
    r"""Repair an indefinite exponentially weighted update in place.

    When some active assets have missing returns, freezing cross-covariances can make
    the updated matrix indefinite. The check runs only when at least one active asset
    has a valid return and another has a missing return and prior history. A passing
    update is left intact. On failure, all entries linking these two groups are scaled
    by :math:`\sqrt{\lambda}`. Both within-group blocks are preserved.

    Parameters
    ----------
    state : ndarray of shape (n_assets, n_assets)
        Raw covariance or standardized second-moment matrix after updating assets with
        valid returns and clearing inactive assets, before bias correction or output
        masking.

    valid : ndarray of bool of shape (n_assets,)
        Active assets with valid returns at the current observation. A zero return is
        valid.

    observation_counts : ndarray of int of shape (n_assets,)
        Per-asset counts of valid returns through the current observation. Positive
        counts identify assets with history, including those still warming up.

    decay : float
        Weight :math:`\lambda` applied to the previous state for pairs with valid
        returns. For separate variance and correlation half-lives, use the correlation
        decay with the standardized state.

    Notes
    -----
    The repaired update is equivalent to multiplying the previous state on both sides
    by a diagonal matrix with entries :math:`\sqrt{\lambda}` for active assets with
    valid returns and 1 elsewhere, then adding the innovation's outer product with
    weight :math:`1-\lambda`. This preserves positive semidefiniteness if the previous
    state was positive semidefinite.
    """
    has_observations = observation_counts > 0
    missing = has_observations & ~valid

    if not missing.any() or not valid.any():
        return

    if _is_ew_state_psd(state, has_observations):
        return

    # We scale the cross block once and mirror it to preserve symmetry.
    ix = np.ix_(valid, missing)
    cross = state[ix]
    cross *= np.sqrt(decay)
    state[ix] = cross
    state.T[ix] = cross


def _is_ew_state_psd(state: FloatArray, has_observations: BoolArray) -> bool:
    """Check the EW state for positive semidefiniteness up to roundoff.

    Parameters
    ----------
    state : ndarray of shape (n_assets, n_assets)
        Finite, symmetric second-moment matrix with nonnegative variances.
        The input is never modified.

    has_observations : ndarray of bool of shape (n_assets,)
        Boolean mask of assets with at least one valid return since their last reset,
        including the current observation.

    Returns
    -------
    is_psd : bool
        Whether the selected submatrix admits a Cholesky factorization after a small
        relative diagonal shift. A singular state can pass during warm-up.
    """
    if has_observations.all():
        block = state.copy(order="F")
    else:
        # Gathering from the transpose gives us a Fortran-order copy of the original
        # block after transposing back, without a second allocation.
        block = state.T[np.ix_(has_observations, has_observations)].T

    # A relative shift gives each asset the same tolerance on the correlation scale.
    # The positive floor also admits a zero row with zero variance.
    tol = 64 * np.finfo(float).eps * len(block)
    np.fill_diagonal(
        block, np.maximum(block.diagonal() * (1 + tol), np.finfo(float).tiny)
    )

    return is_cholesky_dec(block, overwrite_input=True)
