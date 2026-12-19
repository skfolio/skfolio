"""Shared convex expressions for portfolio constraints.

Inputs are already aligned to the investable asset universe by the caller.
"""

# Copyright (c) 2023-2026 skfolio contributors (integration and modifications)
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Callable
from typing import TypeVar

import cvxpy as cp
import cvxpy.constraints as cpc
import numpy as np

import skfolio.typing as skt
from skfolio.prior import ReturnDistribution
from skfolio.typing import AnyArray, BoolArray, FloatArray, StrArray
from skfolio.utils.equations import equations_to_matrix


def _scaled(
    expression: cp.Expression | float | FloatArray, scale: float | cp.Constant
) -> cp.Expression:
    """Avoid an unnecessary CVXPY multiplication when the scale is one."""
    # CVXPY accepts numeric constants despite this method's narrower annotation.
    expression = cp.Expression.cast_to_const(expression)  # ty: ignore[invalid-argument-type]
    value = scale.value if isinstance(scale, cp.Constant) else scale
    return expression if value == 1 else expression * scale


def weight_constraints(
    w: cp.Variable,
    factor: skt.Factor | float,
    min_weights: float | FloatArray | None,
    max_weights: float | FloatArray | None,
    allow_negative_weights: bool,
    max_long: float | None = None,
    max_short: float | None = None,
    scale: float | cp.Constant = 1.0,
    owner: str = "Optimizer",
) -> list[cpc.Constraint]:
    """Constrain aligned weights and aggregate long and short exposure."""
    constraints = []
    if min_weights is not None:
        if not allow_negative_weights and np.any(min_weights < 0):
            raise ValueError(
                f"{owner} must have non negative `min_weights` "
                f"constraint otherwise the problem becomes non-convex."
            )
        constraints.append(_scaled(w, scale) >= _scaled(min_weights * factor, scale))

    if max_weights is not None:
        constraints.append(_scaled(w, scale) <= _scaled(max_weights * factor, scale))

    if max_long is not None:
        max_long = float(max_long)
        if max_long <= 0:
            raise ValueError("`max_long` must be strictly positive")
        constraints.append(
            _scaled(cp.sum(cp.pos(w)), scale) <= _scaled(max_long * factor, scale)
        )

    if max_short is not None:
        max_short = float(max_short)
        if max_short <= 0:
            raise ValueError("`max_short` must be strictly positive")
        constraints.append(
            _scaled(cp.sum(cp.neg(w)), scale) <= _scaled(max_short * factor, scale)
        )

    return constraints


def budget_constraints(
    w: cp.Variable,
    factor: skt.Factor | float,
    budget: float | None,
    min_budget: float | None = None,
    max_budget: float | None = None,
    scale: float | cp.Constant = 1.0,
) -> list[cpc.Constraint]:
    """Constrain the equality budget or lower and upper budget limits."""
    constraints = []
    if min_budget is not None:
        constraints.append(
            _scaled(cp.sum(w), scale) >= _scaled(float(min_budget) * factor, scale)
        )

    if max_budget is not None:
        constraints.append(
            _scaled(cp.sum(w), scale) <= _scaled(float(max_budget) * factor, scale)
        )

    if budget is not None:
        if max_budget is not None:
            raise ValueError(
                "`max_budget`and `budget` cannot be provided at the same time"
            )
        if min_budget is not None:
            raise ValueError(
                "`min_budget`and `budget` cannot be provided at the same time"
            )
        constraints.append(
            _scaled(cp.sum(w), scale) == _scaled(float(budget) * factor, scale)
        )

    return constraints


def linear_constraints(
    w: cp.Variable,
    factor: skt.Factor | float,
    linear_constraints: skt.LinearConstraints | None,
    groups: AnyArray | None,
    assets_names: StrArray | None = None,
    investable_mask: BoolArray | None = None,
    return_distribution: ReturnDistribution | None = None,
    scale: float | cp.Constant = 1.0,
    raise_if_group_missing: bool = False,
    include_asset_names: bool = True,
    required_exposures: list[tuple[FloatArray, float]] | None = None,
) -> list[cpc.Constraint]:
    """Build named asset, group and factor constraints on the aligned universe."""
    constraints = []
    if linear_constraints is not None:
        if groups is None:
            if assets_names is None:
                raise ValueError(
                    "If `linear_constraints` is provided you must provide either"
                    " `groups` or `X` as a DataFrame with asset names in columns"
                )
            if investable_mask is None:
                groups = np.asarray([assets_names])
            else:
                groups = np.asarray([assets_names[investable_mask]])
        elif assets_names is not None and include_asset_names:
            names = (
                assets_names
                if investable_mask is None
                else assets_names[investable_mask]
            )
            if not np.any(np.all(groups.astype(str) == names, axis=1)):
                groups = np.vstack([names, groups])

        # Extract factor info from return_distribution for factor constraints
        loading_matrix = None
        factor_groups = None
        if return_distribution is not None:
            factor_model = return_distribution.factor_model
            if factor_model is not None:
                loading_matrix = factor_model.loading_matrix
                if factor_model.factor_families is not None:
                    factor_groups = np.array(
                        [
                            factor_model.factor_names,
                            factor_model.factor_families,
                        ]
                    )
                else:
                    factor_groups = np.array([factor_model.factor_names])

        a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
            groups=groups,
            equations=linear_constraints,
            raise_if_group_missing=raise_if_group_missing,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        if required_exposures is not None:
            required_exposures.extend(zip(a_eq, abs(b_eq), strict=True))
            required_exposures.extend(zip(a_ineq, -b_ineq, strict=True))
        if len(a_eq) != 0:
            constraints.append(a_eq @ w * scale - b_eq * factor * scale == 0)
        if len(a_ineq) != 0:
            constraints.append(a_ineq @ w * scale - b_ineq * factor * scale <= 0)

    return constraints


_ResultT = TypeVar("_ResultT")


def call_custom_function(
    *,
    func: Callable[..., _ResultT],
    w: cp.Variable,
    estimator: object,
    name: str = "custom_func",
) -> _ResultT:
    """Call the shared one- or two-argument optimization callback interface."""
    try:
        func_code = func.__code__  # ty: ignore[missing-attribute]
    except AttributeError as err:
        raise ValueError("Custom functions is invalid") from err

    if func_code.co_argcount == 1:
        args = (w,)
    elif func_code.co_argcount == 2:
        args = (w, estimator)
    else:
        raise ValueError(
            "Custom functions must have 1 or 2 positional arguments, got"
            f" {func_code.co_argcount}"
        )
    try:
        return func(*args)
    except Exception as err:
        raise TypeError(
            f"Error while calling {name}. "
            f"{name} must be a function taking as argument "
            "the weight variable OR the weight variable and the estimator object."
        ) from err


def tracking_error_expression(
    *,
    returns: cp.Expression,
    benchmark: np.ndarray,
    factor: skt.Factor | float = 1.0,
) -> cp.Expression:
    """Return the uncentred active-return norm used by convex optimizers."""
    return cp.norm(returns - benchmark * factor, "fro") / cp.sqrt(returns.shape[0] - 1)
