"""Conversion of portfolio weights into tradable units."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import scipy.optimize as sco
import sklearn.utils.validation as skv

from skfolio.exceptions import OptimizationError
from skfolio.portfolio._base import _ZERO_THRESHOLD
from skfolio.typing import ArrayLike, FloatArray, IntArray
from skfolio.utils.tools import _validate_positive_real

__all__ = ["discrete_allocation"]


def discrete_allocation(
    weights: ArrayLike,
    prices: ArrayLike,
    capital: float,
    *,
    lot_size: float | ArrayLike = 1,
) -> IntArray | FloatArray:
    r"""Convert portfolio weights into the closest affordable number of units.

    Optimal weights rarely correspond to a whole number of shares, which matters when
    the capital is small relative to the asset prices. This function selects the units
    whose realized weights are closest to the target weights, without exceeding the
    target long exposure or the target short exposure.

    Parameters
    ----------
    weights : array-like of shape (n_assets,)
        Target portfolio weights. They are not normalized: if they sum to less than
        one, the remainder is kept in cash. Negative weights are short positions.
        Absolute weights up to `1e-5` are treated as zero, as in
        :attr:`Portfolio.nonzero_assets`.

    prices : array-like of shape (n_assets,)
        Strictly positive price of one unit of each asset, in the same currency as
        `capital` and in the order of `weights`. Pandas labels are not used.

    capital : float
        Portfolio value corresponding to a weight of one.

    lot_size : float or array-like of shape (n_assets,), default=1
        Smallest tradable number of units, for all assets or for each asset. For
        example, use `100` for round lots or `0.001` for fractional shares.

    Returns
    -------
    units : ndarray of shape (n_assets,)
        Number of units of each asset, a multiple of `lot_size`. Short positions are
        negative. The array has an integer dtype if `lot_size` is an integer, and a
        float dtype otherwise.

    Notes
    -----
    With :math:`w_i` the target weights and
    :math:`x_i = n_i \, p_i / \text{capital}` the realized weights of :math:`n_i` units
    at price :math:`p_i`, a long-only allocation solves

    .. math::

        \min_{n} \; \sum_i |w_i - x_i| + \sum_i (w_i - x_i)
        \quad \text{s.t.} \quad \sum_i x_i \le \sum_i w_i

    where the second term is the uninvested exposure. The objective is twice the
    one-way turnover between the target and the realized portfolio, cash included.
    For long-short portfolios, the long and short positions each have their own
    uninvested exposure and constraint, so neither exposure exceeds its target.

    The objective equals twice the total shortfall :math:`\sum_i \max(w_i - x_i, 0)`.
    It is minimized with a mixed-integer linear program, solved with HiGHS through
    :func:`scipy.optimize.milp` and its default optimality and feasibility tolerances.
    No position exceeds its target by a full lot. A position can be reduced by more than
    one lot when this pays for a lot of another asset that would otherwise be missing.

    Because uninvested cash counts as a deviation, a position can be rounded up by
    almost one lot when this is the best use of the remaining cash. Set the weights of
    the assets that should not be traded to zero.

    Examples
    --------
    Rounding each position to the nearest unit would give `[2, 3, 4]`, which costs 1110
    and exceeds the capital. The closest affordable allocation is:

    >>> import numpy as np
    >>> from skfolio.portfolio import discrete_allocation
    >>> weights = np.array([0.5, 0.3, 0.2])
    >>> prices = np.array([300.0, 110.0, 45.0])
    >>> units = discrete_allocation(weights, prices, capital=1000)
    >>> units
    array([2, 2, 4])

    Realized weights and remaining cash:

    >>> units * prices / 1000
    array([0.6 , 0.22, 0.18])
    >>> float(1000 - units @ prices)
    0.0
    """
    _validate_positive_real(capital, "capital")
    weights = _check_vector(weights, name="weights")
    prices = _check_vector(prices, name="prices")
    lot_sizes = np.asarray(lot_size)
    is_integer = np.issubdtype(lot_sizes.dtype, np.integer)
    lot_sizes = _check_vector(
        np.full(weights.shape, lot_sizes) if lot_sizes.ndim == 0 else lot_sizes,
        name="lot_size",
    )
    if not len(weights) == len(prices) == len(lot_sizes):
        raise ValueError(
            "`weights`, `prices` and `lot_size` must have the same number of assets, "
            f"got {len(weights)}, {len(prices)} and {len(lot_sizes)}."
        )
    if np.any(prices <= 0):
        raise ValueError("`prices` must be strictly positive.")
    if np.any(lot_sizes <= 0):
        raise ValueError("`lot_size` must be strictly positive.")

    weights = np.where(np.abs(weights) > _ZERO_THRESHOLD, weights, 0.0)
    lot_values = prices * lot_sizes
    target_lots = np.abs(weights) * capital / lot_values
    lots = np.floor(target_lots)
    fractions = target_lots - lots

    for side in (weights > 0, weights < 0):
        if np.any(fractions[side] > 0):
            lots[side] += _optimal_lot_changes(
                lots=lots[side], fractions=fractions[side], lot_values=lot_values[side]
            )

    units = np.sign(weights) * lots * lot_sizes
    return np.rint(units).astype(np.int64) if is_integer else units


def _optimal_lot_changes(
    *, lots: FloatArray, fractions: FloatArray, lot_values: FloatArray
) -> FloatArray:
    """Changes from rounded-down positions that minimize the total shortfall.

    The positions share the same sign. Rounding every position down leaves
    `fractions @ lot_values` uninvested. Adding a lot of asset `i` costs
    `lot_values[i]` and reduces the shortfall by `fractions[i] * lot_values[i]`.
    Removing a lot frees `lot_values[i]` and increases the shortfall by the same amount.

    Parameters
    ----------
    lots : FloatArray of shape (n_positions,)
        Target number of lots rounded down.

    fractions : FloatArray of shape (n_positions,)
        Fraction of a lot lost when rounding down, between 0 and 1.

    lot_values : FloatArray of shape (n_positions,)
        Strictly positive value of one lot.

    Returns
    -------
    changes : FloatArray of shape (n_positions,)
        Number of lots to add to each position, at most one.
    """
    # HiGHS tolerances are absolute, so express the values relative to the largest lot.
    lot_values = lot_values / np.max(lot_values)
    shortfalls = fractions * lot_values
    # The first half of the variables are added lots, the second half removed lots.
    result = sco.milp(
        c=np.concatenate([-shortfalls, lot_values]),
        integrality=np.ones(2 * len(lots)),
        bounds=sco.Bounds(0, np.concatenate([fractions > 0, lots])),
        constraints=sco.LinearConstraint(
            np.concatenate([lot_values, -lot_values])[None, :], ub=shortfalls.sum()
        ),
    )
    if not result.success:
        raise OptimizationError(f"The discrete allocation failed: {result.message}")
    added, removed = np.split(np.rint(result.x), 2)
    return added - removed


def _check_vector(values: ArrayLike, *, name: str) -> FloatArray:
    """Validate a finite one-dimensional numeric array.

    Parameters
    ----------
    values : array-like of shape (n_assets,)
        Values to validate.

    name : str
        Name used in error messages.

    Returns
    -------
    values : FloatArray of shape (n_assets,)
        Validated values.
    """
    values = skv.check_array(values, dtype=np.float64, ensure_2d=False, input_name=name)
    if values.ndim != 1:
        raise ValueError(f"`{name}` must be a 1D array, got a {values.ndim}D array.")
    return values
