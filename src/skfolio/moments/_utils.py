"""Shared utilities for moment estimators."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections import deque

import numpy as np

from skfolio.typing import BoolArray, FloatArray, IntArray

_BIAS_CORRECTION_FLOOR = 1e-15


def _ewma_weight_sum(decay: float, observation_counts: IntArray) -> FloatArray:
    """Return the sum of EWMA weights used to correct for zero initialization.

    Parameters
    ----------
    decay : float
        EWMA decay factor.

    observation_counts : ndarray of int
        Valid observation counts per asset or per pair of assets.

    Returns
    -------
    weight_sum : ndarray of same shape as `observation_counts`
        Sum of weights, floored to avoid division by zero for assets or pairs with no
        observations.
    """
    return np.maximum(1.0 - decay**observation_counts, _BIAS_CORRECTION_FLOOR)


def _update_hac_buffer(
    return_buffer: deque[FloatArray],
    innovation: FloatArray,
    valid: BoolArray,
    decay: float,
) -> FloatArray:
    r"""Compute the Bartlett-weighted lag sum and append the current observation.

    Missing observations count toward the lag. Each valid return scales the asset's
    earlier returns by the square root of the EWMA decay factor, preserving positive
    semidefiniteness.

    Parameters
    ----------
    return_buffer : deque of ndarray of shape (n_assets,)
        Past innovations, oldest first, with maximum length equal to the number of lags.
        Missing returns are stored as NaN.

    innovation : ndarray of shape (n_assets,)
        Current innovations, optionally standardized by the updated EWMA volatility.

    valid : ndarray of bool of shape (n_assets,)
        Active assets with valid returns at the current observation.

    decay : float
        EW decay factor for the variance or correlation estimate.

    Returns
    -------
    lag_sum : ndarray of shape (n_assets,)
        Weighted sum of past innovations. With complete observations, the coefficient at
        lag :math:`j` is :math:`(1-j/(L+1))\lambda^{j/2}` for :math:`L` lags.
    """
    lag_sum = np.zeros_like(innovation)
    if return_buffer:
        sqrt_decay = np.sqrt(decay)
        scale = np.where(valid, sqrt_decay, 1.0)
        denominator = return_buffer.maxlen + 1  # ty: ignore[unsupported-operator]
        for j, past_innovation in enumerate(reversed(return_buffer), start=1):
            weight = 1.0 - j / denominator
            past_valid = np.isfinite(past_innovation)
            lag_sum += weight * scale * np.where(past_valid, past_innovation, 0.0)
            # Only earlier returns decay when this return is valid.
            np.multiply(scale, sqrt_decay, out=scale, where=past_valid)

    return_buffer.append(np.where(valid, innovation, np.nan))
    return lag_sum


def _update_hac_variance(
    variance: FloatArray,
    return_buffer: deque[FloatArray],
    innovation: FloatArray,
    valid: BoolArray,
    decay: float,
) -> None:
    """Update the raw EW HAC variance and its lag history in place.

    Parameters
    ----------
    variance : ndarray of shape (n_assets,)
        Accumulated variance before bias correction and regime adjustment.

    return_buffer : deque of ndarray of shape (n_assets,)
        Past innovations, oldest first, with maximum length equal to the number of lags.

    innovation : ndarray of shape (n_assets,)
        Raw returns or deviations from the lagged EWMA mean.

    valid : ndarray of bool of shape (n_assets,)
        Active assets with valid returns at the current observation.

    decay : float
        EW decay factor for the variance estimate.
    """
    lag_sum = _update_hac_buffer(return_buffer, innovation, valid, decay)
    # A reversal can reduce variance. Clipping the contribution would bias it upward.
    valid_innovation = innovation[valid]
    variance[valid] = decay * variance[valid] + (1.0 - decay) * valid_innovation * (
        valid_innovation + 2.0 * lag_sum[valid]
    )
