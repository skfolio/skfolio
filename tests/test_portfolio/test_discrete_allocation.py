import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as sco

from skfolio.exceptions import OptimizationError
from skfolio.portfolio import discrete_allocation


def _deviation(units, weights, prices, capital):
    """Absolute weight deviations plus the uninvested long and short exposures."""
    realized = units * prices / capital
    long, short = weights > 0, weights < 0
    uninvested_long = (weights - realized)[long].sum()
    uninvested_short = (realized - weights)[short].sum()
    assert uninvested_long >= -1e-9
    assert uninvested_short >= -1e-9
    return np.abs(weights - realized).sum() + uninvested_long + uninvested_short


def _brute_force_deviation(weights, prices, capital):
    """Smallest deviation over every affordable number of units.

    Unlike the implementation, each position can take any size from zero up to its
    side's full target exposure.
    """
    total = 0.0
    for sign in (1, -1):
        side = weights * sign > 0
        target = np.abs(weights[side]) * capital
        if not side.any():
            continue
        budget = target.sum()
        grids = [range(int(budget // price) + 1) for price in prices[side]]
        total += min(
            np.abs(target - value).sum() + budget - value.sum()
            for value in (
                np.array(units) * prices[side] for units in itertools.product(*grids)
            )
            if value.sum() <= budget + 1e-9
        )
    return total / capital


@pytest.mark.parametrize(
    "weights,prices,capital,expected",
    [
        # Exact whole numbers of units.
        ([0.5, 0.3, 0.2], [50, 30, 20], 1000, [10, 10, 10]),
        # Targets of 1.67, 2.73 and 4.44 units. Rounding down leaves 300, which removes
        # a shortfall of 200 with asset 0, or 80 + 20 with assets 1 and 2.
        ([0.5, 0.3, 0.2], [300, 110, 45], 1000, [2, 2, 4]),
        # Targets of 0.5, 0.6 and 1 units. The uninvested 50 pays for asset 0 or 1, which
        # removes a shortfall of 20 or 30.
        ([0.2, 0.3, 0.5], [40, 50, 50], 100, [0, 1, 1]),
        # Targets of 13, 2 and 0.8 units. Rounding down leaves 40. Selling one unit of
        # asset 0 pays for asset 2 and replaces a shortfall of 40 with one of 10.
        ([0.65, 0.15, 0.2], [10, 15, 50], 200, [12, 2, 1]),
        # A single unit costs more than the capital.
        ([1.0], [500], 400, [0]),
        # Cash is kept when weights sum to less than one.
        ([0.25, 0.25], [100, 100], 1000, [3, 2]),
        # Shorts mirror longs and do not fund them.
        ([1.0, -0.5], [100, 30], 250, [2, -4]),
    ],
)
def test_discrete_allocation_hand_computed(weights, prices, capital, expected):
    units = discrete_allocation(weights, prices, capital)
    assert units.dtype == np.int64
    if expected == [3, 2]:
        units = np.sort(units)[::-1]  # both assets are identical
    np.testing.assert_array_equal(units, expected)


@pytest.mark.parametrize("long_short", [False, True])
def test_discrete_allocation_is_optimal(long_short):
    rng = np.random.default_rng(0)
    nearest_is_unaffordable = 0
    for _ in range(40):
        weights = rng.dirichlet(np.ones(4))
        if long_short:
            weights *= [1, 1, -1, -1]
        prices = rng.uniform(5, 60, size=4).round(2)
        capital = rng.uniform(80, 250)
        units = discrete_allocation(weights, prices, capital)
        np.testing.assert_allclose(
            _deviation(units, weights, prices, capital),
            _brute_force_deviation(weights, prices, capital),
            atol=1e-4,
        )
        nearest = np.rint(np.abs(weights) * capital / prices)
        nearest_is_unaffordable += nearest @ prices > np.abs(weights).sum() * capital
    # Independent rounding fails on part of these problems.
    assert nearest_is_unaffordable > 5


def test_discrete_allocation_large_universe():
    rng = np.random.default_rng(1)
    weights = rng.dirichlet(np.ones(500))
    prices = rng.lognormal(4, 1, size=500)
    capital = 100_000
    units = discrete_allocation(weights, prices, capital)
    assert units @ prices <= capital + 1e-3
    assert np.all(units * prices < weights * capital + prices)

    # Greedy alternative: buy the largest remaining fractions while cash is left.
    targets = weights * capital / prices
    greedy = np.floor(targets)
    for i in np.argsort(greedy - targets):
        if (greedy @ prices) + prices[i] <= capital:
            greedy[i] += 1
    assert _deviation(units, weights, prices, capital) < _deviation(
        greedy, weights, prices, capital
    )


def test_discrete_allocation_converges_to_weights():
    weights = np.array([0.5, 0.3, -0.2])
    prices = np.array([310.7, 42.3, 97.1])
    capital = 1e9
    units = discrete_allocation(weights, prices, capital)
    np.testing.assert_allclose(units * prices / capital, weights, atol=1e-6)


def test_discrete_allocation_invariances():
    weights = np.array([0.35, 0.4, -0.15, -0.3])
    prices = np.array([70.0, 33.0, 41.0, 12.5])
    units = discrete_allocation(weights, prices, 900)
    np.testing.assert_array_equal(discrete_allocation(-weights, prices, 900), -units)
    # Change of currency, including prices below the solver tolerances.
    for rate in (1e4, 1e-9):
        np.testing.assert_array_equal(
            discrete_allocation(weights, prices * rate, 900 * rate), units
        )


def test_discrete_allocation_lot_size():
    weights = np.array([0.6, 0.4])
    prices = np.array([10.0, 20.0])
    # 600 and 200 units are whole lots. 100 units of asset 1 cost 2000.
    np.testing.assert_array_equal(
        discrete_allocation(weights, prices, 10_000, lot_size=100), [600, 200]
    )
    # Targets of 66 and 22 units. Rounding down leaves 60 + 40, which pays for one lot
    # of asset 0 (shortfall of 60).
    np.testing.assert_array_equal(
        discrete_allocation(weights, prices, 1100, lot_size=[10, 5]), [70, 20]
    )
    fractional = discrete_allocation(weights, prices, 101, lot_size=0.01)
    assert fractional.dtype == np.float64
    np.testing.assert_allclose(fractional, [6.06, 2.02])


def test_discrete_allocation_ignores_numerical_noise():
    # 0.29 * 100 / 1 is 28.999999999999996 in floating point.
    np.testing.assert_array_equal(
        discrete_allocation([0.29, 0.71], [1.0, 1.0], 100), [29, 71]
    )
    # Cash is available, but solver residuals are not traded.
    np.testing.assert_array_equal(
        discrete_allocation([0.99, 9e-6, -9e-6], [60, 1, 1], 100), [1, 0, 0]
    )


def test_discrete_allocation_pandas():
    weights = pd.Series([0.5, 0.5], index=["A", "B"])
    prices = pd.Series([10.0, 25.0], index=["A", "B"])
    units = discrete_allocation(weights, prices, 100)
    assert isinstance(units, np.ndarray)
    np.testing.assert_array_equal(units, [5, 2])


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"capital": 0}, "capital must be a positive number"),
        ({"capital": np.nan}, "capital must be a positive number"),
        ({"weights": [0.5, np.nan]}, "weights contains NaN"),
        ({"weights": [[0.5, 0.5]]}, "`weights` must be a 1D array, got a 2D array"),
        ({"prices": [10.0, np.nan]}, "prices contains NaN"),
        ({"prices": [10.0, 0.0]}, "`prices` must be strictly positive"),
        ({"prices": [10.0]}, "must have the same number of assets, got 2, 1 and 2"),
        ({"lot_size": 0}, "`lot_size` must be strictly positive"),
        ({"lot_size": [1, 1, 1]}, "must have the same number of assets"),
    ],
)
def test_discrete_allocation_invalid_inputs(kwargs, match):
    kwargs = {"weights": [0.5, 0.5], "prices": [10.0, 20.0], "capital": 100} | kwargs
    with pytest.raises(ValueError, match=match):
        discrete_allocation(**kwargs)


def test_discrete_allocation_solver_failure(monkeypatch):
    result = sco.OptimizeResult(success=False, message="Time limit reached.", x=None)
    monkeypatch.setattr(sco, "milp", lambda **kwargs: result)
    with pytest.raises(OptimizationError, match="failed: Time limit reached"):
        discrete_allocation([0.5, 0.5], [30.0, 20.0], 100)
