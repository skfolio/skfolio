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
import cvxpy.constraints as cpc
import numpy as np
import scipy.linalg as sla
from cvxpy.reductions import Dcp2Cone, EvalParams

from skfolio.prior import CovarianceSqrt, ReturnDistribution
from skfolio.typing import FloatArray

# Mixed-integer ratio optimization needs a finite upper bound on the homogenization
# factor. We use this default when the model gives no bound or the bound is too large
# for the solver to enforce the position constraints reliably.
_DEFAULT_HOMOGENIZATION_FACTOR_BOUND = 1_000.0

# Some portfolios require a homogenization factor above 100 million. For big-M bounds of
# 1 billion or more, we use 1,000 to reduce the risk of violating cardinality or
# threshold constraints.
_EXTREME_HOMOGENIZATION_FACTOR_BOUND = 1e9


@dataclass
class _RatioBounds:
    """Bounds on asset weights and the homogenization factor in ratio optimization.

    Parameters
    ----------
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
    factor_bound : cvxpy Parameter
        Upper bound on the homogenization factor for the current optimization.

    boolean_products : list of (cvxpy Variable, cvxpy Variable)
        Each Boolean variable in `add_constraints` and its product with the
        homogenization factor.

    requires_non_negative_objective : bool
        Whether the bound requires a non-negative objective at the solution.

    required_exposures : list of (ndarray, float)
        Coefficients and minimum absolute exposure required by the constraints.

    risk_degree : int
        Power of the homogenization factor applied to risk when checking the
        objective bound. It is one for standard deviation and two for variance.

    objective_lower_bound : float
        Lower bound on the objective for homogenization factors above the
        default bound. The default is negative infinity.

    factor_bound_values : ndarray
        Upper bound on the homogenization factor derived from the model for each
        optimization. A scalar applies to all optimizations. An infinite value
        means no bound could be derived.
    """

    min_weights: float | FloatArray
    max_weights: float | FloatArray
    cardinality: int | None = None
    group_limits: tuple[FloatArray, FloatArray] | None = None
    threshold_long: float | FloatArray | None = None
    threshold_short: float | FloatArray | None = None
    factor_bound: cp.Parameter = field(
        init=False,
        default_factory=lambda: cp.Parameter(nonneg=True, name="factor_bound"),
    )
    boolean_products: list[tuple[cp.Variable, cp.Variable]] = field(
        init=False, default_factory=list
    )
    requires_non_negative_objective: bool = field(init=False, default=False)
    required_exposures: list[tuple[FloatArray, float]] = field(
        init=False, default_factory=list
    )
    risk_degree: int = field(init=False, default=1)
    objective_lower_bound: float = field(init=False, default=-np.inf)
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


def _homogenize_constraints(
    constraints: list[cpc.Constraint],
    factor: cp.Variable,
    *,
    save_problem: bool,
    other_expressions: tuple[cp.Expression, ...],
) -> tuple[list[cpc.Constraint], list[tuple[cp.Variable, cp.Variable]]]:
    """Express custom portfolio constraints in terms of scaled weights.

    Parameters
    ----------
    constraints : list of cvxpy Constraint
        Constraints on the asset weights.

    factor : cvxpy Variable
        Homogenization factor.

    save_problem : bool
        Whether the problem must retain live CVXPY parameters after fitting.

    other_expressions : tuple of cvxpy Expression
        Objective and return expressions that may share auxiliary variables
        with the constraints.

    Returns
    -------
    constraints : list of cvxpy Constraint
        Constraints on the scaled weights and auxiliary variables.

    boolean_products : list of (cvxpy Variable, cvxpy Variable)
        Boolean variables and their scaled counterparts. The caller adds the
        constraints linking each pair using the bound on the homogenization factor.
    """
    # Affine constraints need no conversion, so their parameters are not subject to the
    # DPP check below.
    affine = []
    nonlinear = []
    for constraint in constraints:
        if all(arg.is_affine() for arg in constraint.args):
            affine.append(constraint)
        else:
            nonlinear.append(constraint)

    if nonlinear:
        # CVXPY converts nonlinear expressions to cones with affine arguments.
        # This problem is only used for the conversion and is never solved.
        problem = cp.Problem(cp.Minimize(0), nonlinear)
        if not problem.is_dcp():
            raise ValueError("`add_constraints` must satisfy CVXPY's DCP rules.")
        if problem.parameters() and not problem.is_dpp():
            # Some reductions need the parameter values at construction time.
            if save_problem:
                raise ValueError(
                    "Nonlinear constraints with parameters must satisfy CVXPY's "
                    "DPP rules when `save_problem=True`."
                )
            problem, _ = EvalParams().apply(problem)
        problem, _ = Dcp2Cone().apply(problem)
        affine.extend(problem.constraints)

    # CVXPY's tree_copy uses object identity. A variable shared by several constraints
    # must have the same replacement throughout the callback.
    variables = {id(v): v for c in affine for v in c.variables()}
    zeros = {}
    replacements = {}
    boolean_products = []
    domains = []
    for key, variable in variables.items():
        zeros[key] = cp.Constant(np.zeros(variable.shape))
        attributes = variable.attributes
        if variable.is_complex() or attributes["integer"]:
            raise ValueError(
                "`add_constraints` requires real continuous or Boolean variables "
                "when the asset weights are scaled."
            )
        if attributes["boolean"]:
            if attributes["boolean"] is not True:
                raise ValueError("Only fully Boolean variables are supported.")
            product = cp.Variable(variable.shape, nonneg=True)
            replacements[key] = product
            boolean_products.append((variable, product))
        elif attributes["bounds"] is not None:
            # Bounds on the variable itself would also constrain its scaled value.
            if any(
                variable is v for expr in other_expressions for v in expr.variables()
            ):
                raise ValueError(
                    "For variables shared across callbacks, specify bounds as "
                    "inequalities in `add_constraints`."
                )
            replacements[key] = cp.Variable(
                variable.shape, **(attributes | {"bounds": None})
            )
            domains.extend(variable.domain)

    def scale(arg: cp.Expression) -> cp.Expression:
        """Multiply the constant term by the homogenization factor."""
        if not arg.is_affine():
            raise ValueError(f"Cannot scale the expression {arg} in `add_constraints`.")
        if isinstance(arg, cp.Variable):
            return replacements.get(id(arg), arg)
        if arg.is_constant():
            return cp.multiply(factor, arg)
        # For F(x) = A x + b, only the offset b = F(0) needs scaling.
        offset = arg.tree_copy(zeros)
        expression = arg.tree_copy(replacements) if replacements else arg
        if offset.is_zero():
            return expression
        return expression + cp.multiply(factor - 1, offset)

    scaled_constraints = []
    for constraint in chain(affine, domains):
        if not isinstance(
            constraint,
            (cpc.Cone, cpc.Zero, cpc.NonNeg, cpc.NonPos, cpc.Equality, cpc.Inequality),
        ):
            raise ValueError(
                f"Cannot scale {type(constraint).__name__} in `add_constraints`."
            )
        scaled_constraints.append(
            constraint.copy(args=[scale(arg) for arg in constraint.args])
        )
    return scaled_constraints, boolean_products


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
    target = float(np.mean(np.abs(mu)))
    return min(1e3, max(1e-3, target))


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


def _volatility_floor_from_exposures(
    covariance_sqrt: CovarianceSqrt,
    required_exposures: list[tuple[FloatArray, float]],
    max_gross_exposure: float,
    asset_volatility_floors: FloatArray | None = None,
) -> float:
    """Lower bound on portfolio volatility from required exposures.

    Parameters
    ----------
    covariance_sqrt : CovarianceSqrt
        Square root of the asset return covariance matrix.

    required_exposures : list of (ndarray, float)
        Each pair `(a, b)` requires `abs(a @ w) >= b` for the asset weights `w`.

    max_gross_exposure : float
        Upper bound on the sum of absolute asset weights.

    asset_volatility_floors : ndarray of shape (n_assets,), optional
        Per-asset volatility floors for a long-only portfolio. With short selling,
        only the diagonal component of the covariance square root can be used
        this way.

    Returns
    -------
    floor : float
        Lower bound on volatility, or zero if no positive bound was found.
    """
    exposures = [(a, b) for a, b in required_exposures if b > 0]

    if not exposures:
        return 0.0

    coefficients, minimums = zip(*exposures, strict=True)
    a = np.column_stack(coefficients)
    b = np.asarray(minimums, dtype=float)
    diagonal = (
        covariance_sqrt.diagonal
        if asset_volatility_floors is None
        else asset_volatility_floors
    )

    # For each exposure, L y = a gives b <= |a.T w| <= ||y|| ||L.T w||.
    if diagonal is not None and np.all(diagonal > 0):
        directions = np.nextafter(np.abs(a) / diagonal[:, None], np.inf)
    else:
        n_assets = a.shape[0]
        component = next(
            (c for c in covariance_sqrt.components if c.shape == (n_assets, n_assets)),
            None,
        )

        if component is None or np.any(np.diag(component) == 0):
            return 0.0

        directions = sla.solve_triangular(component, a, lower=True, check_finite=False)
        scale = np.max(np.abs(directions), axis=0)

        if not np.all(np.isfinite(scale) & (scale > 0)):
            return 0.0

        directions /= scale
        # We account for the residual of the triangular solve. With short selling
        # its contribution can be as large as the largest error times gross exposure.
        # Each scaled direction has entries at most one in absolute value.
        max_entry = max(-np.min(component), np.max(component))
        precision = np.finfo(float)
        rounding_error = (
            4 * n_assets**2 * max(precision.eps * max_entry, precision.tiny)
        )
        residual = np.max(np.abs(component @ directions - a / scale), axis=0)
        b = b / scale - max_gross_exposure * (residual + rounding_error)

    norms = np.array([nextafter(hypot(*y), np.inf) for y in directions.T])
    floors = np.divide(b, norms, out=np.zeros_like(b), where=norms > 0)
    return max(0.0, nextafter(float(floors.max()), -np.inf))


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

    # We compute the volatility floor per unit of budget. For long-only
    # portfolios the gross exposure is equal to the budget.
    if asset_volatility_floors is None:
        asset_volatility_floors = _asset_volatility_floors(return_distribution)
    floor = _volatility_floor_from_exposures(
        root,
        required_exposures=[(np.ones(n_assets), 1.0)],
        max_gross_exposure=1.0,
        asset_volatility_floors=asset_volatility_floors,
    )
    if floor <= 0:
        return None
    bound = volatility_upper / Fraction(floor)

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

    if budget is not None:
        min_budget = max_budget = budget

    # In a long-only portfolio, no asset can exceed the total budget.
    if max_budget is not None and np.all(min_weights >= 0):
        max_weights = np.minimum(max_weights, np.float64(max_budget))

    # Turnover or volatility limits may supply otherwise missing weight bounds.
    if not np.all(np.isfinite(min_weights) & np.isfinite(max_weights)):
        return Fraction()

    # When limits conflict, the cumulative capacity used by searchsorted would no longer
    # be increasing.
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
