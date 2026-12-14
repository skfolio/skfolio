"""Homogenization and mixed-integer bounds for convex portfolio optimization."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain
from math import hypot, nextafter, sqrt

import cvxpy as cp
import numpy as np
import scipy.linalg as sla

from skfolio.prior import ReturnDistribution
from skfolio.typing import FloatArray

# Mixed-integer ratio optimization needs a finite upper bound on the homogenization
# factor. We use this default when the model gives no bound or the bound is too
# large for the solver to enforce the position constraints reliably.
_DEFAULT_HOMOGENIZATION_FACTOR_BOUND = 1_000.0


@dataclass
class _RatioBounds:
    """Bounds on asset weights and the homogenization factor in ratio optimization.

    Parameters
    ----------
    factor_bound : cvxpy Parameter
        Upper bound on the homogenization factor for the current optimization.

    min_weights : float | ndarray of shape (n_assets,)
        Minimum asset weights.

    max_weights : float | ndarray of shape (n_assets,)
        Maximum asset weights.

    cardinality : int | None
        Maximum number of assets with nonzero weights.

    group_limits : tuple[ndarray, ndarray] | None
        Group membership matrix of shape (n_groups, n_assets) and an array of
        shape (n_groups,) giving the maximum number of invested assets per group.

    threshold_long : float | ndarray of shape (n_assets,) | None
        Minimum weight for a long position.

    threshold_short : float | ndarray of shape (n_assets,) | None
        Maximum weight for a short position.

    Attributes
    ----------
    factor_bound_values : ndarray
        Upper bound on the homogenization factor derived from the model for each
        optimization. A scalar applies to all optimizations. An infinite value
        means no bound could be derived.
    """

    factor_bound: cp.Parameter
    min_weights: float | FloatArray
    max_weights: float | FloatArray
    cardinality: int | None
    group_limits: tuple[FloatArray, FloatArray] | None
    threshold_long: float | FloatArray | None
    threshold_short: float | FloatArray | None
    factor_bound_values: FloatArray = field(init=False)

    def positions_are_valid(self, weights: FloatArray, tolerance: float) -> bool:
        """Check weight bounds, threshold constraints and cardinality constraints.

        Parameters
        ----------
        weights : ndarray of shape (n_assets,)
            Portfolio weights, one per investable asset.

        tolerance : float
            Absolute tolerance for weight bounds and threshold constraints. Weights
            within this distance of zero count as zero for threshold and cardinality
            constraints.

        Returns
        -------
        valid : bool
            Whether the weights satisfy all three types of constraints.
        """
        if np.any(weights < self.min_weights - tolerance) or np.any(
            weights > self.max_weights + tolerance
        ):
            return False

        long = weights > tolerance
        short = weights < -tolerance
        if self.threshold_long is not None and np.any(
            long & (weights < self.threshold_long - tolerance)
        ):
            return False

        if self.threshold_short is not None and np.any(
            short & (weights > self.threshold_short + tolerance)
        ):
            return False

        invested = long | short
        if (
            self.cardinality is not None
            and np.count_nonzero(invested) > self.cardinality
        ):
            return False

        if self.group_limits is not None:
            matrix, limits = self.group_limits
            if np.any(matrix @ invested > limits):
                return False

        return True


def _ratio_normalization_target(mu: FloatArray) -> float:
    """Return the target for scaled excess return in ratio optimization.

    The target is chosen on the scale of the expected returns to improve numerical
    conditioning.

    Parameters
    ----------
    mu : ndarray of shape (n_assets,)
        Vector of expected returns.

    Returns
    -------
    value : float
        Normalization target.
    """
    return min(1e3, max(1e-3, np.mean(np.abs(mu))))


def _round_up_to_float(value: Fraction) -> float:
    """Round a non-negative value up to the nearest representable float.

    Parameters
    ----------
    value : Fraction
        Value to round.

    Returns
    -------
    rounded : float
        Smallest float greater than or equal to `value`, or `np.inf` if the value
        exceeds the largest finite float.
    """
    if value > np.finfo(float).max:
        return np.inf
    rounded = float(value)
    return nextafter(rounded, np.inf) if rounded < value else rounded


def _greedy_weights(
    *,
    ratio_bounds: _RatioBounds,
    budget: Fraction,
    returns_after_fees: FloatArray,
    transaction_costs: FloatArray | None,
    previous_weights: float | FloatArray,
    max_turnover: float | FloatArray | None = None,
) -> FloatArray | None:
    """Compute long-only weights to bound the homogenization factor.

    These weights are used only to calculate the bound before solving the
    optimization problem. The solver determines the final portfolio weights.

    The budget is allocated in decreasing order of marginal return, first including
    transaction costs and then, if needed, using returns after fees alone.

    Parameters
    ----------
    ratio_bounds : _RatioBounds
        Weight bounds, cardinality constraints and threshold constraints.

    budget : Fraction
        Required sum of the asset weights.

    returns_after_fees : ndarray of shape (n_assets,)
        Asset return coefficients after management fees and before transaction costs.

    transaction_costs : ndarray of shape (n_assets,) | None
        Transaction cost per unit traded for each investable asset.

    previous_weights : float | ndarray of shape (n_assets,)
        Asset weights before rebalancing.

    max_turnover : float | ndarray of shape (n_assets,), optional
        Maximum absolute change in each asset's weight from `previous_weights`.

    Returns
    -------
    weights : ndarray of shape (n_assets,) | None
        Long-only weights, or `None` if neither allocation satisfies the budget
        and the constraints in `ratio_bounds`.
    """
    min_weights = np.broadcast_to(ratio_bounds.min_weights, returns_after_fees.shape)
    max_weights = np.broadcast_to(ratio_bounds.max_weights, returns_after_fees.shape)
    if max_turnover is not None:
        sell_limit = previous_weights - max_turnover
        buy_limit = previous_weights + max_turnover
        # These weights must satisfy the turnover constraint exactly. We only
        # round inwards when a limit would allow too large a trade. Subtracting
        # the previous weight can hide the rounding error when the trade is
        # larger, so we also check by reversing the trade.
        too_low = (previous_weights - sell_limit > max_turnover) | (
            sell_limit + max_turnover < previous_weights
        )
        too_high = (buy_limit - previous_weights > max_turnover) | (
            buy_limit - max_turnover > previous_weights
        )
        sell_limit = np.where(too_low, np.nextafter(sell_limit, np.inf), sell_limit)
        buy_limit = np.where(too_high, np.nextafter(buy_limit, -np.inf), buy_limit)
        min_weights = np.maximum(min_weights, sell_limit)
        max_weights = np.minimum(max_weights, buy_limit)

    allocations = []
    if transaction_costs is not None:
        # Increasing a weight up to its previous value saves the cost of selling.
        # Increasing it further incurs the cost of buying.
        marginal_returns = np.concatenate(
            (
                returns_after_fees + transaction_costs,
                returns_after_fees - transaction_costs,
            )
        )
        limits = np.concatenate(
            (np.clip(previous_weights, min_weights, max_weights), max_weights)
        )
        allocations.append((marginal_returns, limits))

    # Keeping previous positions to save costs can violate cardinality constraints.
    # We then rank assets by return after fees and still deduct all trading costs
    # when evaluating the portfolio.
    allocations.append((returns_after_fees, max_weights))
    for marginal_returns, limits in allocations:
        weights = min_weights.astype(float)
        remaining = budget - sum(Fraction(w) for w in weights[weights > 0])
        tried_rounding_up = False
        for index in np.argsort(-marginal_returns, kind="stable"):
            if remaining <= 0:
                break
            # With transaction costs, each asset appears twice in marginal_returns.
            i = index % weights.size
            if limits[index] <= weights[i]:
                continue
            limit = float(limits[index])
            weight = Fraction(weights[i]) + remaining
            if weight >= limit:
                weights[i] = limit
                remaining = weight - Fraction(limit)
                continue

            weights[i] = weight
            remaining = weight - Fraction(weights[i])
            if not remaining or tried_rounding_up:
                continue

            # A rounding difference allocated to a new asset can violate cardinality
            # or threshold constraints. We first try to balance the budget using
            # existing positions. If that fails, the next asset may absorb the rest.
            tried_rounding_up = True
            rounded = _round_up_to_float(weight)
            excess = Fraction(rounded) - weight
            for j in np.flatnonzero(weights > min_weights):
                if j == i:
                    continue
                adjusted = Fraction(weights[j]) - excess
                if adjusted >= float(min_weights[j]) and float(adjusted) == adjusted:
                    weights[j] = adjusted
                    weights[i] = rounded
                    remaining = Fraction()
                    break

        if not remaining and ratio_bounds.positions_are_valid(weights, tolerance=0):
            return weights
    return None


def _asset_volatility_floors(return_distribution: ReturnDistribution) -> FloatArray:
    """Compute per-asset lower bounds on long-only portfolio volatility.

    Parameters
    ----------
    return_distribution : ReturnDistribution
        Asset return distribution.

    Returns
    -------
    floors : ndarray of shape (n_assets,)
        For long-only weights `w`, portfolio volatility is at least the Euclidean
        norm of `w * floors`. A zero entry means this calculation found no positive
        lower bound from that asset's weight alone.
    """
    root = return_distribution.covariance_sqrt
    floors = (
        np.zeros(len(return_distribution.mu))
        if root.diagonal is None
        else np.abs(root.diagonal)
    )
    # If all exposures in a column have the same sign, buying more of one asset
    # cannot offset the exposure from another.
    for component in root.components:
        one_sign = (component.min(axis=0) >= 0) | (component.max(axis=0) <= 0)
        exposures = np.max(np.abs(component[:, one_sign]), axis=1, initial=0.0)
        floors = np.maximum(floors, exposures)
    return floors


def _homogenization_factor_bound_from_volatility(
    *,
    return_distribution: ReturnDistribution,
    weights: FloatArray,
    homogenization_factor: Fraction,
    budget: Fraction,
    l2_coef: float,
    asset_volatility_floors: FloatArray | None = None,
) -> tuple[float, Fraction] | None:
    """Use the portfolio given by `weights` to bound the homogenization factor.

    For standard deviation, the risk term in the objective is the homogenization
    factor times portfolio volatility. For variance, it is the square of this
    product. Above the returned bound, no long-only portfolio with the same
    budget can achieve a lower risk term or a lower regularization penalty
    than the portfolio given by `weights`.

    Parameters
    ----------
    return_distribution : ReturnDistribution
        Asset return distribution.

    weights : ndarray of shape (n_assets,)
        Long-only weights used to calculate the upper bound.

    homogenization_factor : Fraction
        Homogenization factor needed to reach the target with `weights`.

    budget : Fraction
        Required sum of the asset weights.

    l2_coef : float
        L2 regularization coefficient applied to the sum of squared weights.

    asset_volatility_floors : ndarray of shape (n_assets,), optional
        Per-asset volatility floors computed from `return_distribution`.
        If omitted, they are computed internally.

    Returns
    -------
    bounds : tuple[float, Fraction] | None
        Upper bound on the homogenization factor and upper bound on the
        volatility of `weights`, or `None` if no finite factor bound was found.
    """
    root = return_distribution.covariance_sqrt
    n_assets = len(return_distribution.mu)
    # The weighted sum of asset volatilities bounds the portfolio's volatility.
    volatility_upper = Fraction()
    for i in np.flatnonzero(weights):
        row = chain.from_iterable(component[i] for component in root.components)
        diagonal = 0 if root.diagonal is None else root.diagonal[i]
        volatility = nextafter(hypot(diagonal, *row), np.inf)
        volatility_upper += Fraction(weights[i]) * Fraction(volatility)

    # Cauchy-Schwarz gives volatility >= budget / norm(1 / asset_volatility_floors).
    # We scale the reciprocals first to keep them in [0, 1], then round up.
    if asset_volatility_floors is None:
        asset_volatility_floors = _asset_volatility_floors(return_distribution)
    smallest = float(np.min(asset_volatility_floors))
    if smallest > 0:
        direction = np.nextafter(smallest / asset_volatility_floors, np.inf)
        projection_lower = smallest
    else:
        # For a dense Cholesky factor L, solving L y = 1 gives the budget direction.
        # We check the actual projections before using the bound.
        component = next(
            (a for a in root.components if a.shape == (n_assets, n_assets)), None
        )
        if component is None or np.any(np.diag(component) == 0):
            return None
        direction = sla.solve_triangular(
            component, np.ones(n_assets), lower=True, check_finite=False
        )
        scale = np.max(np.abs(direction))
        if not np.isfinite(scale):
            return None
        direction /= scale
        # Each direction entry is at most one in magnitude. Each row has n products of
        # size at most max_entry and at most 2n rounding steps.
        max_entry = float(np.max(np.abs(component)))
        precision = np.finfo(float)
        rounding_error = (
            4 * n_assets**2 * max(precision.eps * max_entry, precision.tiny)
        )
        projection_lower = nextafter(
            float(np.min(component @ direction)) - rounding_error, -np.inf
        )
        if projection_lower <= 0:
            return None

    # We divide the upper bound on this portfolio's scaled volatility by the
    # lower bound on volatility for all long-only portfolios with this budget.
    norm_upper = nextafter(hypot(*direction), np.inf)
    bound = volatility_upper * Fraction(norm_upper) / Fraction(projection_lower)

    # For long-only weights, the L1 norm equals the budget, so the L1 penalty already
    # increases with the homogenization factor.
    if l2_coef:
        # Equal weights give the smallest L2 penalty at a fixed budget. Beyond
        # the larger of the two bounds, neither risk nor the penalty can improve.
        weight_norm = Fraction(nextafter(hypot(*weights), np.inf))
        bound = max(bound, weight_norm * Fraction(nextafter(sqrt(n_assets), np.inf)))

    rounded = _round_up_to_float(bound * homogenization_factor / budget)
    if not np.isfinite(rounded):
        return None

    return rounded, volatility_upper


def _excess_return_floor(
    *,
    return_coefficients: FloatArray,
    management_fees: float | FloatArray,
    risk_free_rate: Fraction,
    liquidation_cost: Fraction,
    min_weights: float | FloatArray,
    max_weights: float | FloatArray,
    budget: float | None,
    min_budget: float | None,
    max_budget: float | None,
    cardinality: int | None = None,
    threshold_long: float | FloatArray | None = None,
    transaction_costs: FloatArray | None = None,
    previous_weights: float | FloatArray = 0.0,
) -> Fraction:
    """Return a lower bound on excess return for ratio optimization.

    With a fixed nonzero budget and at most one position, the asset's weight must equal
    the budget. Only portfolios with positive excess return can satisfy ratio
    normalization.

    Parameters
    ----------
    return_coefficients : ndarray of shape (n_assets,)
        Asset coefficients in the ratio numerator before costs and fees.
        For `MeanRisk`, these are the expected asset returns.

    management_fees : float | ndarray of shape (n_assets,)
        Management fees applied to the asset weights.

    risk_free_rate : Fraction
        Risk-free rate for the same period as the asset returns.

    liquidation_cost : Fraction
        Cost of closing positions in assets that are no longer investable.

    min_weights : float | ndarray of shape (n_assets,)
        Minimum asset weights.

    max_weights : float | ndarray of shape (n_assets,)
        Maximum asset weights.

    budget : float | None
        Required sum of the asset weights. If `None`, the budget can vary
        between `min_budget` and `max_budget`.

    min_budget : float | None
        Minimum sum of the asset weights when `budget` is `None`.

    max_budget : float | None
        Maximum sum of the asset weights when `budget` is `None`.

    cardinality : int, optional
        Maximum number of assets with nonzero weights.

    threshold_long : float | ndarray of shape (n_assets,), optional
        Minimum weight for a long position.

    transaction_costs : ndarray of shape (n_assets,), optional
        Transaction cost per unit traded for each investable asset.

    previous_weights : float | ndarray of shape (n_assets,), default=0.0
        Asset weights before rebalancing.

    Returns
    -------
    floor : Fraction
        Lower bound on excess return after costs and fees. A nonpositive value
        gives no upper bound on the homogenization factor.
    """
    return_coefficients, management_fees, min_weights, max_weights = (
        np.broadcast_arrays(
            return_coefficients, management_fees, min_weights, max_weights
        )
    )
    # Turnover or volatility limits can conflict with the weight bounds. The
    # cumulative capacity used by searchsorted assumes nonnegative intervals.
    if np.any(min_weights > max_weights):
        return Fraction()

    # Near the risk-free rate, rounding away a small positive excess return
    # would exclude the portfolio that needs the largest factor.
    net_coefficients = [
        Fraction(float(coefficient)) - Fraction(float(fee))
        for coefficient, fee in zip(return_coefficients, management_fees, strict=True)
    ]
    single_position = cardinality == 1 or return_coefficients.size == 1

    if (
        not single_position
        and budget is not None
        and threshold_long is not None
        and np.all(min_weights >= 0)
    ):
        entries = np.broadcast_to(
            np.maximum(threshold_long, 0), return_coefficients.shape
        )
        smallest_pair = np.partition(entries, 1)[:2].sum(dtype=float)
        # If the two smallest entry weights nearly fit the budget, we allow
        # for the possibility that the solver accepts both positions.
        budget_tolerance = 1e-7 * max(1.0, abs(budget))
        single_position = smallest_pair > budget + budget_tolerance

    cost_intercepts = None
    if transaction_costs is not None:
        previous_weights = np.broadcast_to(previous_weights, return_coefficients.shape)
        cost_intercepts = [Fraction()] * len(net_coefficients)
        # Transaction costs are convex. The line joining the costs at the minimum
        # and maximum weights gives an upper bound on the cost between them.
        # With one position each weight is either zero or the budget, so the
        # line gives the exact cost at both possible weights.
        for i in np.flatnonzero(transaction_costs):
            if single_position and budget:
                lo, hi = Fraction(), Fraction(float(budget))
            else:
                lo, hi = (
                    Fraction(float(min_weights[i])),
                    Fraction(float(max_weights[i])),
                )
            transaction_cost = Fraction(float(transaction_costs[i]))
            previous_weight = Fraction(float(previous_weights[i]))
            cost_at_lower = transaction_cost * abs(lo - previous_weight)
            cost_at_upper = transaction_cost * abs(hi - previous_weight)
            slope = (
                (cost_at_upper - cost_at_lower) / (hi - lo) if hi != lo else Fraction()
            )
            net_coefficients[i] -= slope
            cost_intercepts[i] = cost_at_lower - slope * lo

    floor = -risk_free_rate - liquidation_cost
    if single_position and budget:
        fixed_budget = Fraction(float(budget))
        if cost_intercepts is not None:
            floor -= sum(cost_intercepts)
        excess_returns = (
            fixed_budget * coefficient + floor
            for coefficient, lo, hi in zip(
                net_coefficients, min_weights, max_weights, strict=True
            )
            if lo <= budget <= hi
        )
        return min((value for value in excess_returns if value > 0), default=Fraction())

    if budget is not None:
        min_budget = max_budget = budget
    float_coefficients = (
        return_coefficients - management_fees
        if cost_intercepts is None
        else np.asarray(net_coefficients, dtype=float)
    )
    total_weight = np.where(float_coefficients < 0, max_weights, min_weights).sum(
        dtype=float
    )

    # The float sum tells us which budget limit to try. We use the configured
    # limit itself when we evaluate the bound below.
    if min_budget is not None and total_weight < min_budget:
        budget_limit = min_budget
    elif max_budget is not None and total_weight > max_budget:
        budget_limit = max_budget
    else:
        budget_limit = None

    budget_multiplier = Fraction()
    if budget_limit is not None:
        order = np.argsort(float_coefficients)
        capacity = np.cumsum((max_weights - min_weights)[order])
        i = min(
            np.searchsorted(capacity, budget_limit - min_weights.sum()), len(order) - 1
        )
        marginal_return = net_coefficients[order[i]]
        # We only use the float sort to choose a budget multiplier. Any multiplier
        # with the correct sign gives a lower bound, which we evaluate exactly below.
        budget_multiplier = (
            max(0, marginal_return)
            if budget_limit > total_weight
            else min(0, marginal_return)
        )
        floor += budget_multiplier * Fraction(float(budget_limit))

    for i, coefficient in enumerate(net_coefficients):
        adjusted_return = coefficient - budget_multiplier
        weight = min_weights[i] if adjusted_return >= 0 else max_weights[i]
        contribution = adjusted_return * Fraction(float(weight))
        if cost_intercepts is not None:
            # We combine the slope and intercept for each asset before summing.
            # Otherwise different weight limits can lead to very large denominators.
            contribution -= cost_intercepts[i]
        floor += contribution

    return floor
