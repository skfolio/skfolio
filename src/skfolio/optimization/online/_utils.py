"""Utility functions for online portfolio selection."""

# Copyright (c) 2023-2026 skfolio contributors (integration and modifications)
# Copyright (c) 2025
# Author: Carlo Nicolini <nicolini.carlo@gmail.com>
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Callable

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import rel_entr

CLIP_EPSILON = 1e-12


def check_primal_feasibility(
    problem: cp.Problem, *, context: str, tolerance: float = 1e-6
) -> None:
    """Check returned primal values, including implicit variable domains."""
    for variable in problem.variables():
        value = variable.value
        if value is None or not np.isfinite(np.asarray(value)).all():
            raise RuntimeError(f"{context} has missing or nonfinite constraint values.")
        if np.max(np.abs(value - variable.project(value))) > tolerance:
            raise RuntimeError(f"{context} violates a variable domain constraint.")

    for constraint in problem.constraints:
        if isinstance(constraint, cp.ExpCone):
            # CVXPY computes an exponential cone distance via a second solve.
            # Test the closed cone directly in log space, including y == 0.
            x, y, z = (np.asarray(arg.value, dtype=float) for arg in constraint.args)
            log_residual = x + rel_entr(np.maximum(y, 0), np.maximum(z, 0) + tolerance)
            residual = np.maximum(np.maximum(-y, -z), log_residual)
        else:
            residual = constraint.violation()
        error = float(np.max(residual))
        if not np.isfinite(error) or error > tolerance:
            raise RuntimeError(
                f"{context} violates a constraint (residual {error:.6g}, "
                f"tolerance {tolerance:.6g})."
            )


def relatives_to_net(X: ArrayLike) -> np.ndarray:
    """Convert finite nonnegative price relatives to net returns.

    Accepts one observation or a matrix and returns shape (T, n_assets).
    Zero relatives represent a total loss and convert to -1 without clipping.
    Algorithms may impose stricter positivity requirements.
    """
    relatives = np.asarray(X, dtype=float)
    if relatives.ndim not in (1, 2):
        raise ValueError("Price relatives must be a 1D or 2D array")
    if not np.all(np.isfinite(relatives)) or np.any(relatives < 0):
        raise ValueError("Price relatives must be finite and nonnegative")
    return np.atleast_2d(relatives) - 1.0


def evaluate_learning_rate(
    schedule: float | np.ndarray | Callable[[int], float], t: int
) -> float:
    """Evaluate a schedule, holding its final array value after exhaustion."""
    if callable(schedule):
        return float(np.asarray(schedule(t)))
    if isinstance(schedule, np.ndarray):
        if t < len(schedule):
            return float(schedule[t])
        return float(schedule[-1])
    return float(schedule)
