"""Test Measure module."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import skfolio.measures as skm
from skfolio.datasets import load_sp500_dataset
from skfolio.measures import autocorrelation_adjusted_sharpe_ratio
from skfolio.preprocessing import prices_to_returns

WEIGHTED_RETURN_MEASURES = [
    skm.mean,
    skm.mean_absolute_deviation,
    skm.first_lower_partial_moment,
    skm.variance,
    skm.semi_variance,
    skm.standard_deviation,
    skm.semi_deviation,
    skm.fourth_lower_partial_moment,
    skm.drawdown_at_risk,
    skm.average_drawdown,
    skm.cdar,
    skm.edar,
    skm.ulcer_index,
    skm.third_central_moment,
    skm.skew,
    skm.fourth_central_moment,
    skm.kurtosis,
    skm.value_at_risk,
    skm.cvar,
    skm.entropic_risk_measure,
    skm.evar,
    skm.gini_mean_difference,
]


@pytest.mark.parametrize(
    "measure,kwargs,expected",
    [
        (skm.mean, {}, [0.16, 0.4, np.nan]),
        (skm.variance, {"biased": True}, [0.0024, 0.0, np.nan]),
        (skm.variance, {}, [0.005, np.nan, np.nan]),
        (skm.semi_variance, {"biased": True}, [0.00144, 0.0, np.nan]),
        (skm.semi_variance, {}, [0.003, np.nan, np.nan]),
    ],
)
def test_weighted_moments_normalize_each_column(measure, kwargs, expected):
    returns = np.array([[0.1, np.nan, np.nan], [0.2, 0.4, np.nan]])
    # The first column keeps weights [0.4, 0.6]; the second keeps only weight 1.
    # The first column's unbiased correction is 1 - 0.4**2 - 0.6**2 = 0.48.
    np.testing.assert_allclose(
        measure(returns, sample_weight=np.array([0.4, 0.6]), **kwargs),
        expected,
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("measure", WEIGHTED_RETURN_MEASURES)
@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_weighted_measures_ignore_missing_returns(measure, uniform, two_dimensional):
    returns = np.array(
        [
            [np.nan, 0.1, np.nan],
            [0.1, np.nan, np.nan],
            [-0.5, -0.5, np.nan],
            [np.nan, 0.3, np.nan],
            [np.nan, 0.2, np.nan],
            [-0.3, -0.3, np.nan],
            [0.8, 0.8, np.nan],
        ]
    )
    weights = np.ones(7) if uniform else np.arange(1.0, 8.0)
    weights /= weights.sum()
    if not two_dimensional:
        returns = returns[:, 0]
    expected = []
    columns = returns.T if two_dimensional else [returns]
    for column in columns:
        valid = ~np.isnan(column)
        if not valid.any():
            expected.append(np.nan)
        else:
            remaining = weights[valid] / weights[valid].sum()
            expected.append(measure(column[valid], sample_weight=remaining))
    expected = np.array(expected) if two_dimensional else expected[0]
    original = returns.copy()
    original_weights = weights.copy()
    returns.setflags(write=False)
    weights.setflags(write=False)

    actual = measure(returns, sample_weight=weights)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    if uniform:
        np.testing.assert_allclose(actual, measure(returns), rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(returns, original)
    np.testing.assert_array_equal(weights, original_weights)


@pytest.mark.parametrize("measure", WEIGHTED_RETURN_MEASURES)
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_weighted_measures_rescale_weights(measure, two_dimensional):
    returns = np.array(
        [[0.1, -0.2], [-0.5, 0.3], [0.2, 0.1], [-0.3, -0.4], [0.8, 0.05], [-0.1, 0.2]]
    )
    if not two_dimensional:
        returns = returns[:, 0]
    weights = np.arange(1.0, 7.0)
    weights.setflags(write=False)

    np.testing.assert_allclose(
        measure(returns, sample_weight=weights),
        measure(returns, sample_weight=weights / weights.sum()),
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_array_equal(weights, np.arange(1.0, 7.0))


def test_weighted_moments_keep_normalized_weights():
    # The sum is one ulp below one, so rescaling would change the results.
    weights = np.arange(1.0, 7.0) / 21.0
    returns = np.linspace(-0.05, 0.05, 6)
    assert weights.sum() != 1.0
    mean = weights @ returns
    assert skm.mean(returns, sample_weight=weights) == mean
    assert skm.variance(returns, sample_weight=weights, biased=True) == weights @ (
        (returns - mean) ** 2
    )


@pytest.mark.parametrize("measure", WEIGHTED_RETURN_MEASURES)
@pytest.mark.parametrize(
    "returns,weights",
    [
        ([], []),
        ([np.nan, np.nan], [0.2, 0.8]),
        ([0.1, np.nan], [0.0, 1.0]),
        ([0.1, 0.2], [0.0, 0.0]),
    ],
)
def test_weighted_measures_without_usable_mass(measure, returns, weights):
    assert np.isnan(measure(np.array(returns), sample_weight=np.array(weights)))


@pytest.mark.parametrize("measure", [skm.variance, skm.semi_variance])
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("tiny", [None, 1e-200, 1e-320])
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_weighted_second_moments_after_missing_returns(
    measure, biased, tiny, two_dimensional
):
    returns = np.array([[0.01, np.nan], [0.03, 0.02], [np.nan, 0.04]])
    weights = np.array([tiny, tiny, 1.0]) if tiny else np.array([0.2, 0.3, 0.5])
    kwargs = {"biased": biased}
    if measure is skm.semi_variance:
        kwargs["min_acceptable_return"] = np.array([0.04, 0.01])
    if not two_dimensional:
        returns = returns[:, 0]
        if measure is skm.semi_variance:
            kwargs["min_acceptable_return"] = 0.04
    actual = measure(returns, sample_weight=weights, **kwargs)
    columns = returns.T if two_dimensional else [returns]
    expected = []
    for j, column in enumerate(columns):
        valid = ~np.isnan(column)
        remaining = weights[valid] / weights[valid].sum()
        args = kwargs.copy()
        if measure is skm.semi_variance and two_dimensional:
            args["min_acceptable_return"] = kwargs["min_acceptable_return"][j]
        expected.append(measure(column[valid], sample_weight=remaining, **args))
    np.testing.assert_allclose(actual, expected if two_dimensional else expected[0])


@pytest.mark.parametrize("tiny", [1e-200, 1e-320])
def test_weighted_mean_with_tiny_surviving_mass(tiny):
    returns = np.array([0.01, 0.03, np.nan])
    weights = np.array([tiny, tiny, 1.0])
    np.testing.assert_allclose(skm.mean(returns, sample_weight=weights), 0.02)
    np.testing.assert_allclose(
        skm.mean(returns[:, None], sample_weight=weights), [0.02]
    )


@pytest.mark.parametrize("measure", [skm.variance, skm.semi_variance])
def test_unbiased_second_moment_requires_two_positive_weights(measure):
    kwargs = {"min_acceptable_return": 0.1} if measure is skm.semi_variance else {}
    assert np.isnan(
        measure(np.array([0.01, np.nan]), sample_weight=np.array([0.2, 0.8]), **kwargs)
    )
    assert np.isnan(
        measure(np.array([0.01, 0.02]), sample_weight=np.array([1.0, 0.0]), **kwargs)
    )
    # The scalar and column paths must agree even if rounding leaves a tiny
    # positive correction for the column with only one usable observation.
    result = measure(
        np.array([[0.01, 0.02], [np.nan, 0.04]]),
        sample_weight=np.array([0.43, 0.57]),
        **kwargs,
    )
    assert np.isnan(result[0])
    assert np.isfinite(result[1])


@pytest.mark.parametrize("measure", WEIGHTED_RETURN_MEASURES)
def test_weighted_measures_empty_matrix(measure):
    np.testing.assert_array_equal(
        measure(np.empty((2, 0)), sample_weight=np.array([0.2, 0.8])), []
    )


@pytest.mark.parametrize("measure", [skm.value_at_risk, skm.cvar])
def test_weighted_tail_missing_mass_and_fractional_boundary(measure):
    # The worst return carries exactly the tail mass 1 - beta, so the VaR is the
    # next loss and the CVaR is the worst loss.
    expected = -0.1 if measure is skm.value_at_risk else 0.1
    np.testing.assert_allclose(
        measure(
            np.array([-0.1, 0.1, np.nan]),
            beta=0.5,
            sample_weight=np.array([0.25, 0.25, 0.5]),
        ),
        expected,
    )
    # Only half of the second observation belongs to the lower 50% tail.
    expected = 0.1 if measure is skm.value_at_risk else 0.22
    np.testing.assert_allclose(
        measure(
            np.array([-0.3, -0.1, 0.2, np.nan]),
            beta=0.5,
            sample_weight=np.array([0.15, 0.20, 0.15, 0.50]),
        ),
        expected,
    )


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_weighted_var_endpoints_ignore_zero_mass(beta):
    returns = np.array([-0.5, 0.1, 0.2, 0.9, np.nan])
    weights = np.array([0.0, 0.2, 0.3, 0.0, 0.5])
    expected = -0.1 if beta == 1 else -0.2
    assert skm.value_at_risk(returns, beta=beta, sample_weight=weights) == expected


def test_weighted_tail_zero_beta_rounding():
    rng = np.random.default_rng(0)
    returns = rng.normal(size=11)
    weights = rng.random(11)
    weights /= weights.sum()
    assert skm.value_at_risk(returns, beta=0, sample_weight=weights) == -returns.max()
    np.testing.assert_allclose(
        skm.cvar(returns, beta=0, sample_weight=weights), -weights @ returns
    )


@pytest.fixture(scope="module")
def returns_1d():
    prices = load_sp500_dataset()
    X = prices_to_returns(X=prices[["AAPL"]], log_returns=False)
    returns_1d = X.to_numpy().reshape(-1)
    return returns_1d


@pytest.fixture(scope="module")
def returns_2d():
    prices = load_sp500_dataset()
    X = prices_to_returns(X=prices[["AAPL", "AMD"]], log_returns=False)
    returns_2d = X.to_numpy()
    return returns_2d


@pytest.fixture(scope="module")
def returns_1d_nan():
    returns_1d_nan = np.array([np.nan, 0.1, -0.5, np.nan, np.nan, -0.3, 0.8])
    return returns_1d_nan


@pytest.fixture(scope="module")
def returns_2d_nan():
    returns_2d_nan = np.array(
        [
            [0.15, 0.1, -0.5, np.nan, np.nan, -0.3, 0.8],
            [0.15, 0.1, -0.5, 0.3, 0.2, -0.3, 0.8],
        ]
    ).T
    return returns_2d_nan


@pytest.fixture(scope="module")
def returns_all_nan(returns_1d):
    returns_all_nan = np.full(len(returns_1d), np.nan)
    return returns_all_nan


@pytest.fixture(
    scope="module",
    params=["1d", "2d", "1d_nan", "2d_nan", "all_nan"],
)
def returns(
    request, returns_1d, returns_2d, returns_1d_nan, returns_2d_nan, returns_all_nan
):
    match request.param:
        case "1d":
            return returns_1d
        case "2d":
            return returns_2d
        case "1d_nan":
            return returns_1d_nan
        case "2d_nan":
            return returns_2d_nan
        case "all_nan":
            return returns_all_nan
        case _:
            raise ValueError(f"request.param {request.param} not found")


@pytest.fixture(scope="module", params=[True, False])
def sample_weight(request, returns_1d):
    if not request.param:
        return
    rng = np.random.default_rng(0)
    sample_weight = rng.random(len(returns_1d))
    sample_weight /= sample_weight.sum()
    return sample_weight


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, 0.0011233),
        ("1d", True, 0.0010021),
        ("2d", False, [0.0011234, 0.0010841]),
        ("2d", True, [0.0010021, 0.0010231]),
        ("1d_nan", False, 0.025),
        ("2d_nan", False, [0.05, 0.1071429]),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_mean(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.mean(returns, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_mean_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.mean(returns, sample_weight=q),
        skm.mean(returns),
        10,
    )


@pytest.mark.parametrize(
    "returns,min_acceptable_return,sample_weight,expected",
    [
        ("1d", None, False, 0.0186077),
        ("1d", 0.0, False, 0.0185881),
        ("1d", None, True, 0.0185890),
        ("1d", 0.0, True, 0.0185672),
        ("2d", None, False, [0.0186077, 0.0268726]),
        ("2d", 0.0, False, [0.0185882, 0.0268155]),
        ("2d", None, True, [0.0185890, 0.0267258]),
        ("2d", 0.0, True, [0.0185672, 0.0266662]),
        ("1d_nan", None, False, 0.425),
        ("all_nan", None, False, np.nan),
        ("all_nan", None, True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_mean_absolute_deviation(
    returns, min_acceptable_return, sample_weight, expected
):
    np.testing.assert_almost_equal(
        skm.mean_absolute_deviation(
            returns,
            min_acceptable_return=min_acceptable_return,
            sample_weight=sample_weight,
        ),
        expected,
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
@pytest.mark.parametrize("min_acceptable_return", [None, 0.0])
def test_mean_absolute_deviation_sample_weight(returns, min_acceptable_return):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.mean_absolute_deviation(
            returns, min_acceptable_return=min_acceptable_return, sample_weight=q
        ),
        skm.mean_absolute_deviation(
            returns, min_acceptable_return=min_acceptable_return
        ),
        10,
    )


@pytest.mark.parametrize(
    "returns,min_acceptable_return,sample_weight,expected",
    [
        ("1d", None, False, 0.0093038),
        ("1d", 0.0, False, 0.0087324),
        ("1d", None, True, 0.0092945),
        ("1d", 0.0, True, 0.0087825),
        ("2d", None, False, [0.0093039, 0.0134363]),
        ("2d", 0.0, False, [0.0087324, 0.0128657]),
        ("2d", None, True, [0.0092945, 0.0133629]),
        ("2d", 0.0, True, [0.0087826, 0.0128216]),
        ("1d_nan", None, False, 0.2125),
        ("all_nan", None, False, np.nan),
        ("all_nan", None, True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_first_lower_partial_moment(
    returns, min_acceptable_return, sample_weight, expected
):
    np.testing.assert_almost_equal(
        skm.first_lower_partial_moment(
            returns,
            min_acceptable_return=min_acceptable_return,
            sample_weight=sample_weight,
        ),
        expected,
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
@pytest.mark.parametrize("min_acceptable_return", [None, 0.0])
def test_first_lower_partial_moment_sample_weight(returns, min_acceptable_return):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.first_lower_partial_moment(
            returns, min_acceptable_return=min_acceptable_return, sample_weight=q
        ),
        skm.first_lower_partial_moment(
            returns, min_acceptable_return=min_acceptable_return
        ),
        10,
    )


@pytest.mark.parametrize(
    "returns,sample_weight,biased,expected",
    [
        ("1d", False, True, 0.0007478807),
        ("1d", False, False, 0.0007479707),
        ("1d", True, True, 0.0007406331),
        ("1d", True, False, 0.0007407522),
        ("2d", False, True, [0.0007478807, 0.0015151899]),
        ("2d", False, False, [0.0007479707, 0.00151537226]),
        ("2d", True, True, [0.0007406331, 0.0015184352]),
        ("2d", True, False, [0.0007407523, 0.0015186795]),
        ("1d_nan", False, True, 0.246875),
        ("2d_nan", False, True, [0.2, 0.1517346939]),
        ("all_nan", False, True, np.nan),
        ("all_nan", True, True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_variance(returns, sample_weight, biased, expected):
    np.testing.assert_almost_equal(
        skm.variance(returns, sample_weight=sample_weight, biased=biased), expected, 10
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
@pytest.mark.parametrize("biased", [True, False])
def test_variance_sample_weight(returns, biased):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.variance(returns, sample_weight=q, biased=biased),
        skm.variance(returns, biased=biased),
        10,
    )


@pytest.mark.parametrize(
    "returns,min_acceptable_return,sample_weight,biased,expected",
    [
        ("1d", None, False, False, 0.0003683217),
        ("1d", None, False, True, 0.0003682774),
        ("1d", None, True, False, 0.0003650834),
        ("1d", None, True, True, 0.0003650247),
        ("1d", 0.0, False, False, 0.0003480616),
        ("1d", 0.0, False, True, 0.0003480197),
        ("2d", None, False, False, [0.0003683217, 0.0007148891]),
        ("2d", None, False, True, [0.0003682774, 0.0007148031]),
        ("2d", None, True, False, [0.0003650835, 0.0007130392]),
        ("2d", None, True, True, [0.0003650247, 0.0007129245]),
        ("2d", 0.0, False, False, [0.0003480616, 0.000686374]),
        ("2d", 0.0, False, True, [0.0003480198, 0.0006862914]),
        ("1d_nan", None, False, True, 0.0953125),
        ("1d_nan", None, False, False, 0.1270833333),
        ("2d_nan", None, False, True, [0.085, 0.0763483965]),
        ("2d_nan", None, False, False, [0.10625, 0.0890731293]),
        ("all_nan", None, False, True, np.nan),
        ("all_nan", None, False, False, np.nan),
        ("all_nan", None, True, True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_semi_variance(returns, min_acceptable_return, sample_weight, biased, expected):
    np.testing.assert_almost_equal(
        skm.semi_variance(
            returns,
            min_acceptable_return=min_acceptable_return,
            sample_weight=sample_weight,
            biased=biased,
        ),
        expected,
        10,
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
@pytest.mark.parametrize("biased", [True, False])
@pytest.mark.parametrize("min_acceptable_return", [None, 0.0])
def test_semi_variance_sample_weight(returns, biased, min_acceptable_return):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.semi_variance(
            returns,
            min_acceptable_return=min_acceptable_return,
            sample_weight=q,
            biased=biased,
        ),
        skm.semi_variance(
            returns, min_acceptable_return=min_acceptable_return, biased=biased
        ),
        10,
    )


@pytest.mark.parametrize(
    "returns,sample_weight,biased,expected",
    [
        ("1d", False, True, 0.0273474),
        ("1d", False, False, 0.0273490),
        ("1d", True, True, 0.0272145),
        ("1d", True, False, 0.0272167),
        ("2d", False, True, [0.0273474, 0.0389254]),
        ("2d", False, False, [0.0273490, 0.0389277]),
        ("2d", True, True, [0.0272146, 0.0389671]),
        ("2d", True, False, [0.0272168, 0.0389702]),
        ("1d_nan", False, True, 0.4968651728),
        ("all_nan", False, True, np.nan),
        ("all_nan", True, True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_standard_deviation(returns, sample_weight, biased, expected):
    np.testing.assert_almost_equal(
        skm.standard_deviation(returns, sample_weight=sample_weight, biased=biased),
        expected,
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
@pytest.mark.parametrize("biased", [True, False])
def test_standard_deviation_sample_weight(returns, biased):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.standard_deviation(returns, sample_weight=q, biased=biased),
        skm.standard_deviation(returns, biased=biased),
        10,
    )


@pytest.mark.parametrize(
    "returns,min_acceptable_return,sample_weight,biased,expected",
    [
        ("1d", None, False, False, 0.0191917),
        ("1d", None, False, True, 0.0191905),
        ("1d", None, True, False, 0.0191071),
        ("1d", None, True, True, 0.0191056),
        ("1d", 0.0, False, False, 0.0186564),
        ("1d", 0.0, False, True, 0.01865528),
        ("2d", None, False, False, [0.01919177, 0.02673741]),
        ("2d", None, False, True, [0.0191906, 0.0267358]),
        ("2d", None, True, False, [0.0191072, 0.0267028]),
        ("2d", None, True, True, [0.0191056, 0.0267006]),
        ("2d", 0.0, False, False, [0.0186564, 0.02619866]),
        ("2d", 0.0, False, True, [0.0186553, 0.0261972]),
        ("1d_nan", None, False, True, 0.308727225),
        ("1d_nan", None, False, False, 0.3564874939),
        ("2d_nan", None, False, True, [0.2915475947, 0.276312136]),
        ("2d_nan", None, False, False, [0.3259601203, 0.2984512175]),
        ("all_nan", None, False, True, np.nan),
        ("all_nan", None, False, False, np.nan),
        ("all_nan", None, True, True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_semi_deviation(
    returns, min_acceptable_return, sample_weight, biased, expected
):
    np.testing.assert_almost_equal(
        skm.semi_deviation(
            returns,
            min_acceptable_return=min_acceptable_return,
            sample_weight=sample_weight,
            biased=biased,
        ),
        expected,
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
@pytest.mark.parametrize("biased", [True, False])
@pytest.mark.parametrize("min_acceptable_return", [None, 0.0])
def test_semi_deviation_sample_weight(returns, biased, min_acceptable_return):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.semi_deviation(
            returns,
            min_acceptable_return=min_acceptable_return,
            sample_weight=q,
            biased=biased,
        ),
        skm.semi_deviation(
            returns, min_acceptable_return=min_acceptable_return, biased=biased
        ),
        10,
    )


@pytest.mark.parametrize("measure", [skm.semi_variance, skm.semi_deviation])
def test_semi_measures_nan_correction_matches_dropping_nans(measure):
    # Padding a series with NaNs must not change the result.
    returns = np.array([np.nan, 0.1, -0.5, np.nan, np.nan, -0.3, 0.8])
    np.testing.assert_almost_equal(
        measure(returns), measure(returns[~np.isnan(returns)]), 10
    )

    returns_2d = np.array(
        [
            [0.15, 0.1, -0.5, np.nan, np.nan, -0.3, 0.8],
            [0.15, 0.1, -0.5, 0.3, 0.2, -0.3, 0.8],
        ]
    ).T
    for i in range(returns_2d.shape[1]):
        column = returns_2d[:, i]
        np.testing.assert_almost_equal(
            measure(returns_2d)[i], measure(column[~np.isnan(column)]), 10
        )


@pytest.mark.parametrize("measure", [skm.semi_variance, skm.semi_deviation])
def test_semi_measures_insufficient_observations(measure):
    # Match variance's behavior for fewer than two valid observations.
    assert np.isnan(skm.variance(np.array([0.1])))
    assert np.isnan(measure(np.array([0.1])))
    assert np.isnan(measure(np.array([np.nan, 0.1, np.nan])))


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, -8.0259e-06),
        ("1d", True, -1.04409e-05),
        ("2d", False, [-8.0259e-06, 2.02371e-05]),
        ("2d", True, [-1.04409e-05, 2.18454e-05]),
        ("1d_nan", False, 0.07171875),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_third_central_moment(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.third_central_moment(returns, sample_weight=sample_weight), expected, 10
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_third_central_moment_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.third_central_moment(returns, sample_weight=q),
        skm.third_central_moment(returns),
        10,
    )


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, -0.3924154),
        ("1d", True, -0.5180085),
        ("2d", False, [-0.3924155, 0.3431228]),
        ("2d", True, [-0.5180086, 0.3692041]),
        ("1d_nan", False, 0.58467838959),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_skew(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.skew(returns, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_skew_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.skew(returns, sample_weight=q),
        skm.skew(returns),
        10,
    )


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, 1.47128822e-05),
        ("1d", True, 1.40494576e-05),
        ("2d", False, [1.47128822e-05, 2.95098431e-05]),
        ("2d", True, [1.40494576e-05, 2.93127320e-05]),
        ("1d_nan", False, 0.11197695312),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_fourth_central_moment(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.fourth_central_moment(returns, sample_weight=sample_weight), expected, 10
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_fourth_central_moment_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.fourth_central_moment(returns, sample_weight=q),
        skm.fourth_central_moment(returns),
        10,
    )


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, 26.3046784),
        ("1d", True, 25.6125784),
        ("2d", False, [26.3046784, 12.8538355]),
        ("2d", True, [25.6125784, 12.7134604]),
        ("1d_nan", False, 1.83727607755),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_kurtosis(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.kurtosis(returns, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_kurtosis_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.kurtosis(returns, sample_weight=q),
        skm.kurtosis(returns),
        10,
    )


@pytest.mark.parametrize(
    "returns,min_acceptable_return,expected",
    [
        ("1d", None, 1.0675109e-05),
        ("1d", 0.0, 1.0510848e-05),
        ("2d", None, [1.0675109e-05, 1.1070756e-05]),
        ("2d", 0.0, [1.0510848e-05, 1.0777481e-05]),
        # Mean = 0.025; only -0.5 and -0.3 contribute, over 4 valid returns.
        ("1d_nan", None, (0.525**4 + 0.325**4) / 4),
        ("all_nan", None, np.nan),
    ],
    indirect=["returns"],
)
def test_fourth_lower_partial_moment(returns, min_acceptable_return, expected):
    np.testing.assert_almost_equal(
        skm.fourth_lower_partial_moment(
            returns, min_acceptable_return=min_acceptable_return
        ),
        expected,
        decimal=10,
    )


@pytest.mark.parametrize(
    "returns,expected",
    [
        ("1d", 0.5184729),
        ("2d", [0.5184729, 0.3793103]),
    ],
    indirect=["returns"],
)
def test_worst_return(returns, expected):
    np.testing.assert_almost_equal(skm.worst_realization(returns), expected)


@pytest.mark.parametrize("value", [2**53 + 1, Decimal("0.01")])
def test_worst_realization_preserves_precision(value):
    returns = np.array([[value]])
    np.testing.assert_array_equal(
        skm.worst_realization(returns), np.array([-value]), strict=True
    )


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, 0.039568345),
        ("1d", True, 0.039682539),
        ("2d", False, [0.039568345, 0.05453306]),
        ("2d", True, [0.039682539, 0.05424528]),
        ("1d_nan", False, 0.5),
        ("2d_nan", False, [0.5, 0.5]),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_value_at_risk(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.value_at_risk(returns, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_value_at_risk_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.value_at_risk(returns, sample_weight=q),
        skm.value_at_risk(returns),
        10,
    )


@pytest.mark.parametrize(
    "n_observations,beta,rank",
    [
        (20, 0.95, 2),
        (100, 0.99, 2),
        (100, 0.95, 6),
        (200, 0.95, 11),
        (1000, 0.99, 11),
        (1000, 0.975, 26),
        (10, 0.9, 2),
        (100, 0.8, 21),
        (252, 0.95, 13),
        (100, 0.995, 1),
        (100, 0.95 + 1e-12, 5),
        (100, 0.95 - 1e-12, 6),
    ],
)
def test_value_at_risk_integer_tail_size(n_observations, beta, rank):
    # When (1 - beta) * n_observations is an integer k, the VaR is the (k + 1)-th
    # largest loss even though that product is inexact in floating point, e.g.
    # (1 - 0.95) * 100 == 5.000000000000004 and (1 - 0.9) * 10 == 0.9999999999999998.
    # Offsetting beta by 1e-12 moves the tail size across the boundary.
    losses = np.random.default_rng(42).permutation(
        np.arange(1, n_observations + 1, dtype=float)
    )
    expected = n_observations - rank + 1
    np.testing.assert_almost_equal(skm.value_at_risk(-losses, beta=beta), expected)
    q = np.ones(n_observations) / n_observations
    np.testing.assert_almost_equal(
        skm.value_at_risk(-losses, beta=beta, sample_weight=q), expected
    )
    np.testing.assert_almost_equal(skm.drawdown_at_risk(-losses, beta=beta), expected)


def test_value_at_risk_integer_tail_size_2d():
    rng = np.random.default_rng(42)
    losses = np.arange(1, 101, dtype=float)
    returns = np.column_stack([-rng.permutation(losses), -rng.permutation(losses)])
    np.testing.assert_almost_equal(skm.value_at_risk(returns, beta=0.95), [95, 95])
    q = np.ones(100) / 100
    np.testing.assert_almost_equal(
        skm.value_at_risk(returns, beta=0.95, sample_weight=q), [95, 95]
    )


def test_value_at_risk_integer_tail_size_nan():
    # NaN returns are excluded: the second column has 20 valid returns, so k = 1.
    rng = np.random.default_rng(42)
    col = np.full(100, np.nan)
    col[:20] = -rng.permutation(np.arange(1, 21, dtype=float))
    returns = np.column_stack([-rng.permutation(np.arange(1, 101, dtype=float)), col])
    np.testing.assert_almost_equal(skm.value_at_risk(col, beta=0.95), 19)
    np.testing.assert_almost_equal(skm.value_at_risk(returns, beta=0.95), [95, 19])
    q = np.ones(100) / 100
    np.testing.assert_almost_equal(
        skm.value_at_risk(returns, beta=0.95, sample_weight=q), [95, 19]
    )


@pytest.mark.parametrize(
    "beta,small_weight,large_weight",
    [(0.9, 0.02, 0.08), (0.95, 0.01, 0.09)],
)
def test_value_at_risk_sample_weight_integer_tail_mass(
    beta, small_weight, large_weight
):
    # The five largest losses carry a total weight of 1 - beta, so the VaR is the
    # sixth largest loss even though the cumulative weights are inexact.
    losses = np.arange(1, 21, dtype=float)
    sample_weight = np.where(losses > 10, small_weight, large_weight)
    np.testing.assert_almost_equal(
        skm.value_at_risk(-losses, beta=beta, sample_weight=sample_weight), 15
    )


@pytest.mark.parametrize(
    "first_weight,expected",
    [
        (1 / 16 - 2**-35, 0.01),
        (1 / 16, 0.01),
        (1 / 16 + 2**-35, 0.20),
    ],
)
def test_value_at_risk_sample_weight_tail_boundary(first_weight, expected):
    # The worst observation has a weight just below, equal to, or just above the
    # tail probability 1 - beta = 1/16. All values are exactly representable.
    returns = np.array([-0.20, -0.01])
    sample_weight = np.array([first_weight, 1 - first_weight])
    np.testing.assert_almost_equal(
        skm.value_at_risk(returns, beta=0.9375, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
@pytest.mark.parametrize("split", [1, 10, 1000])
def test_value_at_risk_tiny_tail_probability(scale, split):
    # This mass is small in absolute terms but covers the entire requested tail.
    returns = np.r_[-np.ones(split), 0.0]
    weights = np.r_[np.full(split, 5e-16 / split), 1 - 5e-16] * scale
    assert (
        skm.value_at_risk(returns, beta=np.nextafter(1.0, 0.0), sample_weight=weights)
        == 1.0
    )


@pytest.mark.parametrize("beta", [0.9, 0.9999])
@pytest.mark.parametrize("offset,expected", [(-1e-12, 0.0), (0.0, 0.0), (1e-12, 1.0)])
@pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
def test_value_at_risk_equivalent_distributions(beta, offset, expected, scale):
    n_observations = round(1 / (1 - beta))
    expanded = np.r_[-1.0, np.zeros(n_observations - 1)]
    aggregated = np.array([-1.0, 0.0])
    assert skm.value_at_risk(expanded, beta=beta + offset) == expected
    assert (
        skm.value_at_risk(
            expanded, beta=beta + offset, sample_weight=np.full(n_observations, scale)
        )
        == expected
    )
    assert (
        skm.value_at_risk(
            aggregated,
            beta=beta + offset,
            sample_weight=np.array([1.0, n_observations - 1]) * scale,
        )
        == expected
    )


@pytest.mark.parametrize("beta", [0.9375, 1 - 2**-40, np.nextafter(1.0, 0.0)])
@pytest.mark.parametrize("mass_ratio,expected", [(0.25, 0.0), (1.0, 0.0), (1.75, 1.0)])
def test_value_at_risk_representable_tail_boundaries(beta, mass_ratio, expected):
    tail_probability = 1 - beta
    probability = mass_ratio * tail_probability
    assert (
        skm.value_at_risk(
            np.array([-1.0, 0.0]),
            beta=beta,
            sample_weight=np.array([probability, 1 - probability]),
        )
        == expected
    )


@pytest.mark.parametrize("beta", [0.0, 0.5, 0.95, 0.9999, np.nextafter(1.0, 0.0), 1.0])
def test_value_at_risk_exact_probability_reference(beta):
    # These weights are represented exactly in binary. The interior confidence
    # levels stay outside the rounding tolerance of any quantile boundary.
    losses = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    weights = np.array([2**-54, 3 * 2**-54, 0.125, 0.25, 0.625 - 2**-52])
    cumulative = Fraction(0)
    for loss, weight in zip(losses[::-1], weights[::-1], strict=True):
        cumulative += Fraction(float(weight))
        if cumulative >= Fraction(float(beta)):
            expected = loss
            break

    # Missing returns and unsupported extreme losses must not enter the CDF.
    returns = np.r_[-losses, np.nan, -100.0]
    sample_weight = np.r_[weights, 10.0, 0.0]
    assert (
        skm.value_at_risk(returns, beta=beta, sample_weight=sample_weight) == expected
    )


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("1d", False, 0.059240073),
        ("1d", True, 0.058665975),
        ("2d", False, [0.0592401, 0.0852369]),
        ("2d", True, [0.0586659, 0.0852807]),
        ("1d_nan", False, 0.5),
        ("2d_nan", False, [0.5, 0.5]),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_cvar(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.cvar(returns, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_cvar_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.cvar(returns, sample_weight=q),
        skm.cvar(returns),
        10,
    )


@pytest.mark.parametrize("measure", [skm.value_at_risk, skm.cvar])
def test_tail_risk_2d_preserves_all_nan_columns(measure):
    returns = np.array([[np.nan, -0.2], [np.nan, 0.1]])

    result = measure(returns)

    assert np.isnan(result[0])
    np.testing.assert_allclose(result[1], 0.2)


def test_weighted_cvar_when_first_observation_exceeds_tail_probability():
    returns = np.array([-0.1, 0.2])
    sample_weight = np.array([0.9, 0.1])

    result = skm.cvar(returns, beta=0.95, sample_weight=sample_weight)

    np.testing.assert_allclose(result, 0.1)


@pytest.mark.parametrize(
    "returns,sample_weight,theta,beta,expected",
    [
        ("1d", False, 1.0, 0.95, 2.994984773),
        ("1d", False, 0.5, 0.5, 0.346208454),
        ("1d", True, 1.0, 0.95, 2.995102782),
        ("2d", False, 1.0, 0.95, [2.9949848, 2.9954033]),
        ("2d", True, 1.0, 0.95, [2.9951028, 2.9954657]),
        ("1d_nan", False, 1.0, 0.95, 3.080244928518),
        ("all_nan", False, 1.0, 0.95, np.nan),
        ("all_nan", True, 1.0, 0.95, np.nan),
    ],
    indirect=["returns", "sample_weight"],
)
def test_entropic_risk_measure(returns, sample_weight, theta, beta, expected):
    np.testing.assert_almost_equal(
        skm.entropic_risk_measure(
            returns, theta=theta, beta=beta, sample_weight=sample_weight
        ),
        expected,
    )


@pytest.mark.parametrize("returns", ["1d", "2d"], indirect=True)
def test_entropic_risk_measure_sample_weight(returns):
    q = np.ones(len(returns)) / len(returns)
    np.testing.assert_almost_equal(
        skm.entropic_risk_measure(returns, sample_weight=q),
        skm.entropic_risk_measure(returns),
        10,
    )


@pytest.mark.parametrize("returns", [[-0.02, 0.01, 0.03], [0.01, 0.02, 0.03]])
@pytest.mark.parametrize("sample_weight", [None, [1.0, 2.0, 3.0]])
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_entropic_risk_measure_small_theta(returns, sample_weight, two_dimensional):
    returns = np.array(returns)
    theta, beta = 1e-5, 0.95
    probability = 1 / 3 if sample_weight is None else 1 / 6
    # All other exponential terms are smaller by at least exp(-1000), so the
    # worst return's contribution gives the reference to floating-point precision.
    expected = -returns[0] + theta * np.log(probability / (1 - beta))
    if two_dimensional:
        returns = np.column_stack([returns, returns + 0.04])
        expected = np.array([expected, expected - 0.04])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        actual = skm.entropic_risk_measure(
            returns, theta=theta, beta=beta, sample_weight=sample_weight
        )

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("two_dimensional", [False, True])
def test_entropic_risk_measure_tiny_relative_weight(two_dimensional):
    returns = np.array([-0.02, 0.01])
    expected = -returns[1] - np.log1p(-0.95)
    if two_dimensional:
        returns = np.column_stack([returns, returns + 0.04])
        expected = np.array([expected, expected - 0.04])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        actual = skm.entropic_risk_measure(
            returns, sample_weight=np.array([1e-320, 1.0])
        )

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("sample_weight", [None, [1.0, 2.0]])
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_entropic_risk_measure_without_usable_returns(sample_weight, two_dimensional):
    returns = np.full(2, np.nan)
    expected = np.nan
    if two_dimensional:
        returns = np.column_stack([returns, np.full(2, 0.01)])
        expected = np.array([np.nan, -0.01 - np.log1p(-0.95)])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        actual = skm.entropic_risk_measure(returns, sample_weight=sample_weight)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    "returns,expected",
    [
        ("1d", 0.213993692),
        ("1d_nan", 0.5),
        ("all_nan", np.nan),
    ],
    indirect=["returns"],
)
def test_evar(returns, expected):
    np.testing.assert_almost_equal(skm.evar(returns), expected)


@pytest.mark.parametrize(
    "returns,beta,expected",
    [
        (np.full(50, 0.01), 0.95, -0.01),
        (np.full(50, -0.01), 0.95, 0.01),
        (np.linspace(0.01, 0.1, 10), 0.95, -0.01),
        (np.linspace(1e-5, 0.1, 10), 0.95, -1e-5),
        (np.array([-0.1, -0.1, 0.0, 0.2]), 0.5, 0.1),
        (np.array([0.02, -0.01, np.nan, 0.03]), 0.0, -0.04 / 3),
        (np.array([0.02, -0.01, np.nan, 0.03]), 1.0, 0.01),
        (np.array([]), 0.95, np.nan),
    ],
)
def test_evar_closed_form(returns, beta, expected):
    np.testing.assert_almost_equal(skm.evar(returns, beta=beta), expected, 12)


@pytest.mark.parametrize("beta", [0.5, 0.9, 0.95, 0.99])
@pytest.mark.parametrize(
    "returns",
    [
        np.random.default_rng(0).uniform(0.001, 0.02, 500),
        np.random.default_rng(1).standard_t(3, 300) * 0.01,
        -np.random.default_rng(2).exponential(0.01, 200),
    ],
)
def test_evar_properties(returns, beta):
    evar = skm.evar(returns, beta=beta)
    assert skm.cvar(returns, beta=beta) <= evar <= -returns.min()

    spread = np.ptp(returns)
    thetas = np.geomspace(spread / 500, spread * 100, 2000)
    erm = min(skm.entropic_risk_measure(returns, theta=t, beta=beta) for t in thetas)
    assert evar <= erm + 1e-12
    np.testing.assert_almost_equal(evar, erm, 6)

    np.testing.assert_almost_equal(skm.evar(returns + 0.01, beta=beta), evar - 0.01, 12)
    np.testing.assert_almost_equal(skm.evar(3 * returns, beta=beta), 3 * evar, 12)


@pytest.mark.parametrize("func", [skm.evar, skm.edar])
@pytest.mark.parametrize("weighted", [False, True])
def test_evar_2d_is_computed_per_column(func, weighted):
    """2D inputs return one value per column, like the other measures."""
    rng = np.random.default_rng(0)
    values = rng.normal(0.001, 0.02, size=(200, 3))
    values[5, 1] = np.nan
    if func is skm.edar:
        values = skm.get_drawdowns(values)
    sample_weight = rng.uniform(0.5, 1.5, 200) if weighted else None

    actual = func(values, beta=0.9, sample_weight=sample_weight)
    expected = [
        func(values[:, i], beta=0.9, sample_weight=sample_weight) for i in range(3)
    ]

    assert actual.shape == (3,)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "measure",
    [
        skm.value_at_risk,
        skm.cvar,
        skm.evar,
        skm.worst_realization,
        skm.drawdown_at_risk,
        skm.max_drawdown,
        skm.average_drawdown,
        skm.cdar,
        skm.edar,
    ],
)
@pytest.mark.parametrize("shape", [(4,), (4, 2)])
def test_zero_risk_is_positive_zero(measure, shape):
    values = np.zeros(shape)
    results = [measure(values)]
    if measure in WEIGHTED_RETURN_MEASURES:
        weights = np.array([0.01, 0.09, 0.3, 0.6])
        results.append(measure(values, sample_weight=weights))

    for result in results:
        np.testing.assert_array_equal(result, 0.0)
        assert not np.signbit(result).any()


@pytest.mark.parametrize(
    "returns,expected_ndim", [("1d", 1), ("2d", 2)], indirect=["returns"]
)
@pytest.mark.parametrize("compounded", [True, False])
def test_get_cumulative_returns(returns, expected_ndim, compounded):
    res = skm.get_cumulative_returns(returns, compounded)
    assert res.ndim == expected_ndim


def test_get_cumulative_returns_nan(returns_1d_nan):
    res = skm.get_cumulative_returns(returns_1d_nan, compounded=False)
    np.testing.assert_almost_equal(res, [np.nan, 0.1, -0.4, np.nan, np.nan, -0.7, 0.1])
    res = skm.get_cumulative_returns(returns_1d_nan, compounded=True)
    np.testing.assert_almost_equal(
        res, [np.nan, 1.1, 0.55, np.nan, np.nan, 0.385, 0.693]
    )


@pytest.mark.parametrize(
    "returns,expected_ndim", [("1d", 1), ("2d", 2)], indirect=["returns"]
)
@pytest.mark.parametrize("compounded", [True, False])
def test_get_drawdowns(returns, expected_ndim, compounded):
    res = skm.get_drawdowns(returns, compounded)
    assert res.ndim == expected_ndim


@pytest.mark.parametrize(
    "values,compounded,expected",
    [
        ([-0.1, 0.05, -0.03], False, [-0.1, -0.05, -0.08]),
        ([-0.1, 0.05, -0.03], True, [-0.1, -0.055, -0.08335]),
        ([np.nan, -0.1, 0.05], False, [np.nan, -0.1, -0.05]),
        ([np.nan, -0.1, 0.05], True, [np.nan, -0.1, -0.055]),
        ([-1.0, 0.5], False, [-1.0, -0.5]),
        ([-1.0, 0.5], True, [-1.0, -1.0]),
    ],
)
def test_get_drawdowns_counts_loss_from_start(values, compounded, expected):
    # The starting wealth is the first peak, so a loss on the first observation
    # is a drawdown.
    res = skm.get_drawdowns(np.array(values), compounded=compounded)
    np.testing.assert_almost_equal(res, expected)


def test_get_drawdowns_2d_nan_columns():
    returns = np.array(
        [[np.nan, np.nan, 0.1], [-0.1, np.nan, -0.2], [0.05, np.nan, 0.0]]
    )
    res = skm.get_drawdowns(returns, compounded=False)
    np.testing.assert_almost_equal(
        res, [[np.nan, np.nan, 0.0], [-0.1, np.nan, -0.2], [-0.05, np.nan, -0.2]]
    )


def test_get_drawdowns_nan(returns_1d_nan):
    res = skm.get_drawdowns(returns_1d_nan, compounded=False)
    np.testing.assert_almost_equal(res, [np.nan, 0.0, -0.5, np.nan, np.nan, -0.8, 0.0])
    res = skm.get_drawdowns(returns_1d_nan, compounded=True)
    np.testing.assert_almost_equal(
        res, [np.nan, 0.0, -0.5, np.nan, np.nan, -0.65, -0.37]
    )


@pytest.mark.parametrize(
    "returns,compounded,expected",
    [
        ("1d", False, 0.8498387),
        ("1d", True, 0.7522852),
        ("2d", False, [0.8498387, 1.5929109]),
        ("2d", True, [0.7522852, 0.9450526]),
        ("1d_nan", False, 0.8),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns"],
)
def test_drawdown_at_risk(returns, compounded, expected):
    np.testing.assert_almost_equal(
        skm.drawdown_at_risk(skm.get_drawdowns(returns, compounded=compounded)),
        expected,
    )


@pytest.mark.parametrize(
    "returns,compounded,expected",
    [
        ("1d", False, 1.24805324),
        ("1d", True, 0.81809872),
        ("2d", False, [1.2480532, 2.6545675]),
        ("2d", True, [0.8180987, 0.9658947]),
        ("1d_nan", False, 0.8),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns"],
)
def test_max_drawdown(returns, compounded, expected):
    np.testing.assert_almost_equal(
        skm.max_drawdown(skm.get_drawdowns(returns, compounded=compounded)), expected
    )


@pytest.mark.parametrize(
    "returns,compounded,expected",
    [
        ("1d", False, 0.24444925),
        ("1d", True, 0.28518241),
        ("2d", False, [0.2444493, 0.5653650]),
        ("2d", True, [0.2851824, 0.5608338]),
        ("1d_nan", False, 0.325),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns"],
)
def test_average_drawdown(returns, compounded, expected):
    np.testing.assert_almost_equal(
        skm.average_drawdown(skm.get_drawdowns(returns, compounded=compounded)),
        expected,
    )


@pytest.mark.parametrize(
    "returns,compounded,expected",
    [
        ("1d", False, 0.92763054),
        ("1d", True, 0.78282175),
        ("2d", False, [0.9276305, 1.8762444]),
        ("2d", True, [0.7828218, 0.9536034]),
        ("1d_nan", False, 0.8),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns"],
)
def test_cdar(returns, compounded, expected):
    np.testing.assert_almost_equal(
        skm.cdar(skm.get_drawdowns(returns, compounded=compounded)), expected
    )


@pytest.mark.parametrize(
    "returns,compounded,expected",
    [
        ("1d", False, 0.996230976),
        ("1d", True, 0.791260923),
        ("1d_nan", False, 0.8),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns"],
)
def test_edar(returns, compounded, expected):
    np.testing.assert_almost_equal(
        skm.edar(skm.get_drawdowns(returns, compounded=compounded)), expected
    )


@pytest.mark.parametrize(
    "returns,compounded,expected",
    [
        ("1d", False, 0.360642004),
        ("1d", True, 0.383078682),
        ("2d", False, [0.360642, 0.7670837]),
        ("2d", True, [0.3830787, 0.6368838]),
        ("1d_nan", False, 0.47169905),
        ("all_nan", False, np.nan),
        ("all_nan", True, np.nan),
    ],
    indirect=["returns"],
)
def test_ulcer_index(returns, compounded, expected):
    np.testing.assert_almost_equal(
        skm.ulcer_index(skm.get_drawdowns(returns, compounded=compounded)), expected
    )


@pytest.mark.parametrize("n_observations", [10, 150, 3520])
def test_owa_gmd_weights(n_observations):
    res = skm.owa_gmd_weights(n_observations)
    assert res.shape == (n_observations,)


@pytest.mark.parametrize(
    "returns,expected",
    [
        ("1d", 0.0278023),
        ("2d", [0.0278023, 0.0400147]),
        ("1d_nan", 0.7166666),
        ("all_nan", np.nan),
    ],
    indirect=["returns"],
)
def test_gini_mean_difference(returns, expected):
    np.testing.assert_almost_equal(skm.gini_mean_difference(returns), expected)


def test_gini_mean_difference_2d_handles_nan_columns_independently():
    returns = np.array(
        [
            [1.0, np.nan, 2.0],
            [3.0, np.nan, 4.0],
            [np.nan, np.nan, 6.0],
        ]
    )

    result = skm.gini_mean_difference(returns)

    np.testing.assert_allclose(
        result[[0, 2]],
        [
            skm.gini_mean_difference(returns[:, 0]),
            skm.gini_mean_difference(returns[:, 2]),
        ],
    )
    assert np.isnan(result[1])


def _pairwise_weighted_gmd(values, weights):
    i, j = np.triu_indices(len(values), k=1)
    return np.average(np.abs(values[i] - values[j]), weights=weights[i] * weights[j])


def test_gini_mean_difference_sample_weight_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    returns = np.round(rng.normal(size=(30, 3)), 1)  # rounding creates ties
    sample_weight = rng.random(30)
    sample_weight /= sample_weight.sum()

    np.testing.assert_allclose(
        skm.gini_mean_difference(returns, sample_weight=sample_weight),
        [_pairwise_weighted_gmd(col, sample_weight) for col in returns.T],
        rtol=1e-12,
    )


@pytest.mark.parametrize("tiny", [1e-12, 1e-16, 1e-320])
def test_gini_mean_difference_two_positive_weights(tiny):
    # With just one pair, its weight cancels even when one observation dominates.
    returns = np.array([[0.01, 0.02, 0.01, 0.01], [0.02, 0.01, 0.01, np.nan]])
    result = skm.gini_mean_difference(returns, sample_weight=np.array([1.0, tiny]))
    np.testing.assert_allclose(result, [0.01, 0.01, 0.0, np.nan], rtol=1e-14)


def test_gini_mean_difference_dominant_weight_between_other_returns():
    returns = np.array([0.03, -0.02, 0.01, 0.05])
    weights = np.array([2e-16, 1e-16, 1.0, 3e-16])
    np.testing.assert_allclose(
        skm.gini_mean_difference(returns, sample_weight=weights),
        _pairwise_weighted_gmd(returns, weights),
        rtol=1e-14,
    )


def test_weighted_gini_mean_difference_is_translation_invariant():
    # Powers of two keep the small gaps exactly representable after the shift.
    returns = np.array([0.0, 1.0, 3.0, 5.0]) * 2.0**-34
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        skm.gini_mean_difference(returns + 2.0**16, sample_weight=weights),
        skm.gini_mean_difference(returns, sample_weight=weights),
        rtol=1e-14,
    )


def test_gini_mean_difference_uniform_sample_weight_matches_unweighted():
    returns = prices_to_returns(load_sp500_dataset()).to_numpy()
    sample_weight = np.full(len(returns), 1 / len(returns))
    np.testing.assert_allclose(
        skm.gini_mean_difference(returns, sample_weight=sample_weight),
        skm.gini_mean_difference(returns),
        rtol=1e-10,
    )


def test_gini_mean_difference_sample_weight_excludes_zero_weights_and_nans():
    returns = np.array([0.01, -0.02, np.nan, 0.03, -0.5])
    sample_weight = np.array([0.2, 0.3, 0.1, 0.4, 0.0])
    kept = np.array([0, 1, 3])
    assert skm.gini_mean_difference(
        returns, sample_weight=sample_weight
    ) == pytest.approx(_pairwise_weighted_gmd(returns[kept], sample_weight[kept]))
    # A single observation with a positive weight has no pair.
    assert np.isnan(
        skm.gini_mean_difference(returns, sample_weight=np.array([0, 0, 0, 1.0, 0]))
    )


@pytest.mark.parametrize(
    "sample_weight,expected", [(True, 6216.7875118)], indirect=["sample_weight"]
)
def test_effective_number_assets(sample_weight, expected):
    np.testing.assert_almost_equal(skm.effective_number_assets(sample_weight), expected)


@pytest.mark.parametrize(
    "returns,sample_weight,expected",
    [
        ("2d", False, [[1.0, 0.32859534], [0.32859534, 1.0]]),
        ("2d", True, [[1.0, 0.328578], [0.328578, 1.0]]),
    ],
    indirect=["returns", "sample_weight"],
)
def test_correlation(returns, sample_weight, expected):
    np.testing.assert_almost_equal(
        skm.correlation(returns, sample_weight=sample_weight), expected
    )


@pytest.mark.parametrize("sample_weight", [None, np.array([1.0, 2.0, 3.0])])
def test_correlation_single_asset(sample_weight):
    returns = np.array([[0.01], [0.03], [-0.02]])
    result = skm.correlation(returns, sample_weight=sample_weight)

    assert result.shape == (1, 1)
    np.testing.assert_allclose(result, [[1.0]])


def test_correlation_with_dominant_sample_weight():
    returns = np.array([[0.0, 0.0], [0.01, 0.02], [0.01, -0.02]])
    weights = np.array([1.0, 1e-18, 3e-18])

    # The last two observations contribute opposite cross-products in a 1:3 ratio.
    result = skm.correlation(returns, sample_weight=weights)
    np.testing.assert_allclose(result, [[1.0, -0.5], [-0.5, 1.0]])


@pytest.mark.parametrize("sample_weight", [np.zeros(3), np.array([0.0, 1.0, 0.0])])
def test_correlation_with_too_few_positive_weights_is_nan(sample_weight):
    returns = np.array([[0.01, 0.02], [-0.01, 0.03], [0.02, -0.01]])
    result = skm.correlation(returns, sample_weight=sample_weight)
    assert result.shape == (2, 2)
    assert np.isnan(result).all()


def _synthetic_sharpe_returns():
    """Approximate the moments in Bailey and Lopez de Prado (2014), section 3.

    The paper uses a Sharpe ratio of 2.5 / sqrt(250) over 1250 observations,
    with a skew of -3 and a kurtosis of 10. Those two moments sit on the boundary
    `kurtosis = skew ** 2 + 1`, where the only distribution is two-point, so the
    series is built from two atoms: 105 of one and 1145 of the other come within
    0.004 of both at this sample size.
    """
    base = np.concatenate([np.zeros(105), np.ones(1145)])
    return (base - base.mean()) / base.std(ddof=1) + 2.5 / np.sqrt(250)


def test_expected_max_sharpe_ratio():
    # A single trial or no dispersion leaves no selection to correct for
    assert skm.expected_max_sharpe_ratio(1, 0.5) == 0.0
    assert skm.expected_max_sharpe_ratio(50, 0.0) == 0.0
    assert skm.expected_max_sharpe_ratio(1, 0.5, trial_sharpe_ratio_mean=0.2) == 0.2
    assert skm.expected_max_sharpe_ratio(50, 0.0, trial_sharpe_ratio_mean=0.2) == 0.2
    assert skm.expected_max_sharpe_ratio(np.int64(10), 0.5) == (
        skm.expected_max_sharpe_ratio(10, 0.5)
    )

    # The hurdle grows with the number of trials and scales with their dispersion
    assert skm.expected_max_sharpe_ratio(100, 0.5) > skm.expected_max_sharpe_ratio(
        10, 0.5
    )
    np.testing.assert_almost_equal(
        skm.expected_max_sharpe_ratio(10, 1.0) * 0.5,
        skm.expected_max_sharpe_ratio(10, 0.5),
    )
    # The trial mean shifts the hurdle one for one
    np.testing.assert_almost_equal(
        skm.expected_max_sharpe_ratio(10, 0.5, trial_sharpe_ratio_mean=0.3)
        - skm.expected_max_sharpe_ratio(10, 0.5),
        0.3,
    )

    # Bailey and Lopez de Prado (2014), section 3: 100 trials with an annualized
    # Sharpe ratio variance of 0.5
    np.testing.assert_almost_equal(skm.expected_max_sharpe_ratio(100, 1.0), 2.5306, 4)
    np.testing.assert_almost_equal(
        skm.expected_max_sharpe_ratio(100, np.sqrt(0.5 / 250)) * np.sqrt(250),
        1.7894,
        4,
    )


@pytest.mark.parametrize(
    "n_trials, expected",
    [
        (1e20, 4.786806441180937),
        (np.finfo(float).max, 18.910818416858202),
    ],
)
def test_expected_max_sharpe_ratio_preserves_small_tail_probabilities(
    n_trials, expected
):
    # Reference values computed using the inverse normal CDF in log-tail space.
    result = skm.expected_max_sharpe_ratio(
        n_trials, trial_sharpe_ratio_std=0.5, trial_sharpe_ratio_mean=0.125
    )

    np.testing.assert_allclose(result, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "n_trials", [0, -1, 0.5, np.nan, np.inf, -np.inf, True, np.bool_(True)]
)
def test_expected_max_sharpe_ratio_invalid_n_trials(n_trials):
    with pytest.raises(ValueError, match="n_trials must be"):
        skm.expected_max_sharpe_ratio(n_trials, 0.5)


@pytest.mark.parametrize("n_trials", [1.0, 2.0, np.float64(10)])
def test_expected_max_sharpe_ratio_float_n_trials(n_trials):
    assert skm.expected_max_sharpe_ratio(n_trials, 0.5) == (
        skm.expected_max_sharpe_ratio(int(n_trials), 0.5)
    )


@pytest.mark.parametrize("n_trials", [25.7, np.float64(25.7)])
def test_expected_max_sharpe_ratio_fractional_n_trials(n_trials):
    assert (
        skm.expected_max_sharpe_ratio(25, 0.5)
        < skm.expected_max_sharpe_ratio(n_trials, 0.5)
        < skm.expected_max_sharpe_ratio(26, 0.5)
    )


@pytest.mark.parametrize("n_trials", [1, 20])
@pytest.mark.parametrize(
    "trial_sharpe_ratio_std", [-0.1, np.nan, np.inf, -np.inf, True, np.bool_(True)]
)
def test_expected_max_sharpe_ratio_invalid_std(n_trials, trial_sharpe_ratio_std):
    with pytest.raises(ValueError, match="trial_sharpe_ratio_std"):
        skm.expected_max_sharpe_ratio(n_trials, trial_sharpe_ratio_std)


def test_probabilistic_sharpe_ratio():
    returns = _synthetic_sharpe_returns()
    np.testing.assert_almost_equal(skm.skew(returns), -3.0, 3)
    np.testing.assert_almost_equal(skm.kurtosis(returns), 10.0, 2)

    # Approximate the numerical example in Bailey and Lopez de Prado (2014),
    # section 3, using synthetic returns with nearly the same moments.
    benchmark = skm.expected_max_sharpe_ratio(100, np.sqrt(0.5 / 250))
    np.testing.assert_almost_equal(
        skm.probabilistic_sharpe_ratio(returns, benchmark_sharpe_ratio=benchmark),
        0.9004,
        4,
    )

    # Against a zero benchmark, a positive Sharpe ratio is more likely than not,
    # and a higher benchmark is harder to clear
    assert skm.probabilistic_sharpe_ratio(returns) > 0.5
    assert skm.probabilistic_sharpe_ratio(
        returns, benchmark_sharpe_ratio=benchmark
    ) < skm.probabilistic_sharpe_ratio(returns)

    # A zero Sharpe ratio is a valid input, not a missing value
    assert skm.probabilistic_sharpe_ratio([-0.01, 0.0, 0.01]) == 0.5

    # The risk-free rate enters through the excess mean
    np.testing.assert_allclose(
        skm.probabilistic_sharpe_ratio(returns, risk_free_rate=0.05),
        skm.probabilistic_sharpe_ratio(returns - 0.05),
    )


def test_probabilistic_sharpe_ratio_2d():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.001, 0.01, size=(500, 5))
    returns[::3, 0] = np.nan
    returns[:, 1] = np.nan
    returns[2:, 2] = np.nan
    returns[:, 3] = 0.001
    values = skm.probabilistic_sharpe_ratio(returns, benchmark_sharpe_ratio=0.05)
    assert values.shape == (5,)
    assert np.isfinite(values[[0, 4]]).all()
    assert np.isnan(values[1:4]).all()
    for i in range(5):
        valid_returns = returns[:, i][~np.isnan(returns[:, i])]
        np.testing.assert_almost_equal(
            values[i],
            skm.probabilistic_sharpe_ratio(valid_returns, benchmark_sharpe_ratio=0.05),
        )


@pytest.mark.parametrize(
    "returns",
    [
        [],
        [0.01],
        [0.01, 0.02],
        [np.nan, np.nan, np.nan],
        [np.nan, 0.01, np.nan],
        [0.01, np.nan, 0.02],
        [0.0, 0.0, 0.0],
        np.full(250, 0.001),
    ],
)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_probabilistic_sharpe_ratio_undefined(returns):
    value = skm.probabilistic_sharpe_ratio(returns)
    assert isinstance(value, float)
    assert np.isnan(value)


@pytest.mark.parametrize("n_observations", [0, 1, 2])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_probabilistic_sharpe_ratio_short_2d(n_observations):
    values = skm.probabilistic_sharpe_ratio(np.zeros((n_observations, 3)))
    assert values.shape == (3,)
    assert np.isnan(values).all()


def test_deflated_sharpe_ratio():
    rng = np.random.default_rng(0)
    n_trials, n_observations = 40, 1000
    # A search over trials that have no skill whatsoever
    trials = rng.normal(0, 0.01, size=(n_observations, n_trials))
    sharpe_ratios = skm.mean(trials) / skm.standard_deviation(trials)
    winner = trials[:, sharpe_ratios.argmax()]

    value = skm.deflated_sharpe_ratio(winner, sharpe_ratios)
    assert 0 <= value <= 1
    # The winner of a skill-less search does not survive deflation, though it
    # looks significant when the search behind it is ignored
    assert value < 0.95
    assert skm.deflated_sharpe_ratio(winner, [sharpe_ratios.max()]) > value

    # NaNs in the trial Sharpe ratios are dropped, not propagated
    np.testing.assert_almost_equal(
        skm.deflated_sharpe_ratio(winner, np.append(sharpe_ratios, np.nan)), value
    )


@pytest.mark.parametrize("risk_free_rate", [0.0, 0.0005])
def test_deflated_sharpe_ratio_is_psr_against_expected_max(risk_free_rate):
    rng = np.random.default_rng(1)
    returns = rng.normal(0.001, 0.01, 750)
    sharpe_ratios = rng.normal(0.02, 0.05, 60)

    benchmark = skm.expected_max_sharpe_ratio(
        n_trials=len(sharpe_ratios),
        trial_sharpe_ratio_std=skm.standard_deviation(sharpe_ratios),
    )
    np.testing.assert_almost_equal(
        skm.deflated_sharpe_ratio(
            returns, sharpe_ratios, risk_free_rate=risk_free_rate
        ),
        skm.probabilistic_sharpe_ratio(
            returns, benchmark_sharpe_ratio=benchmark, risk_free_rate=risk_free_rate
        ),
    )


@pytest.mark.parametrize("sharpe_ratios", [[0.3], [0.3, 0.3]])
def test_deflated_sharpe_ratio_without_selection_adjustment(sharpe_ratios):
    returns = np.random.default_rng(1).normal(0.001, 0.01, 750)
    # With a single trial or no dispersion, the DSR reduces to the PSR.
    np.testing.assert_almost_equal(
        skm.deflated_sharpe_ratio(returns, sharpe_ratios),
        skm.probabilistic_sharpe_ratio(returns),
    )


@pytest.mark.parametrize(
    "sharpe_ratios, message",
    [
        ([], "at least one finite value"),
        ([np.nan], "at least one finite value"),
        ([np.inf], "infinite values"),
        ([-np.inf], "infinite values"),
        ([0.05, 0.1, 0.2, np.inf], "infinite values"),
        (0.1, "a 1D array"),
        ([[0.1, 0.2], [0.3, 0.4]], "a 1D array"),
    ],
)
def test_deflated_sharpe_ratio_invalid_trials(sharpe_ratios, message):
    returns = np.random.default_rng(10).normal(0.001, 0.01, 250)
    with pytest.raises(ValueError, match=f"trial_sharpe_ratios must.*{message}"):
        skm.deflated_sharpe_ratio(returns, sharpe_ratios)


def test_deflated_sharpe_ratio_2d():
    returns = np.random.default_rng(0).normal(0.001, 0.01, (500, 3))
    returns[::3, 0] = np.nan
    sharpe_ratios = (skm.mean(returns) - 0.0005) / skm.standard_deviation(returns)
    values = skm.deflated_sharpe_ratio(returns, sharpe_ratios, risk_free_rate=0.0005)
    assert values.shape == (3,)
    for i in range(3):
        np.testing.assert_allclose(
            values[i],
            skm.deflated_sharpe_ratio(
                returns[:, i], sharpe_ratios, risk_free_rate=0.0005
            ),
        )


def test_deflated_sharpe_ratio_constant_series():
    sharpe_ratios = [0.5, 1.0, 1.5, 2.0]
    # Constant returns yield NaN even when floating-point residue gives their
    # standard deviation a small positive value.
    for value in (1e-7, 0.001, 1.0, 100.0):
        assert np.isnan(skm.deflated_sharpe_ratio(np.full(250, value), sharpe_ratios))
    assert np.isnan(skm.deflated_sharpe_ratio(np.zeros(250), sharpe_ratios))

    # A real but very quiet series still gets a number
    quiet = np.random.default_rng(1).normal(0, 1e-8, 250)
    assert 0 <= skm.deflated_sharpe_ratio(quiet, sharpe_ratios) <= 1


@pytest.mark.parametrize(
    "measure",
    [
        skm.value_at_risk,
        skm.cvar,
        skm.evar,
        skm.entropic_risk_measure,
        skm.drawdown_at_risk,
        skm.cdar,
        skm.edar,
    ],
)
@pytest.mark.parametrize("beta", [-0.1, 1.5, np.nan, np.inf])
def test_invalid_beta_raises(measure, beta):
    values = np.random.default_rng(0).normal(0.0, 0.01, size=50)
    with pytest.raises(
        ValueError, match="beta must be a finite number between 0 and 1"
    ):
        measure(values, beta=beta)


@pytest.mark.parametrize(
    "measure",
    [
        skm.value_at_risk,
        skm.cvar,
        skm.evar,
        skm.entropic_risk_measure,
        skm.drawdown_at_risk,
        skm.cdar,
        skm.edar,
    ],
)
@pytest.mark.parametrize("beta", [0, 1, 0.95, np.float64(0.5)])
def test_valid_beta_boundaries(measure, beta):
    values = np.random.default_rng(0).normal(0.0, 0.01, size=50)
    assert not np.isnan(measure(values, beta=beta))


@pytest.mark.parametrize(
    "returns",
    [
        [0.01, 0.02, 0.03, 0.02, -0.01, -0.02, -0.01, 0.0],
        [0.02, -0.01, 0.03, -0.02, 0.04, -0.01, 0.03, -0.02],
    ],
)
def test_autocorrelation_adjusted_sharpe_ratio(returns):
    returns = np.asarray(returns)
    q = 3
    risk_free_rate = 0.001
    n = len(returns)

    centered = returns - returns.mean()
    gamma_0 = np.dot(centered, centered) / (n - 1)

    variance = q * gamma_0

    for k in range(1, q):
        gamma_k = np.dot(centered[k:], centered[:-k]) / (n - 1)
        variance += 2 * (q - k) * gamma_k

    expected = q * (returns.mean() - risk_free_rate) / np.sqrt(variance)

    result = autocorrelation_adjusted_sharpe_ratio(
        returns,
        annualization_factor=q,
        risk_free_rate=risk_free_rate,
    )

    assert isinstance(result, float)
    np.testing.assert_allclose(result, expected)


def test_autocorrelation_adjusted_sharpe_ratio_serial_dependence():
    positive = np.array([0.01, 0.02, 0.03, 0.02, -0.01, -0.02, -0.01, 0.0])
    negative = np.array([0.02, -0.01, 0.03, -0.02, 0.04, -0.01, 0.03, -0.02])

    q = 3

    positive_naive = np.sqrt(q) * positive.mean() / positive.std(ddof=1)
    negative_naive = np.sqrt(q) * negative.mean() / negative.std(ddof=1)

    assert autocorrelation_adjusted_sharpe_ratio(positive, q) < positive_naive
    assert autocorrelation_adjusted_sharpe_ratio(negative, q) > negative_naive


def test_autocorrelation_adjusted_sharpe_ratio_single_period():
    returns = np.array([0.01, -0.02, 0.03, 0.04, -0.01])
    risk_free_rate = 0.001

    expected = (returns.mean() - risk_free_rate) / returns.std(ddof=1)

    result = autocorrelation_adjusted_sharpe_ratio(
        returns,
        annualization_factor=1,
        risk_free_rate=risk_free_rate,
    )

    np.testing.assert_allclose(result, expected)


def test_autocorrelation_adjusted_sharpe_ratio_uncorrelated():
    returns = np.array([0.03, 0.02, 0.01, 0.02])
    q = 2

    expected = np.sqrt(q) * returns.mean() / returns.std(ddof=1)

    np.testing.assert_allclose(
        autocorrelation_adjusted_sharpe_ratio(returns, q),
        expected,
    )


def test_autocorrelation_adjusted_sharpe_ratio_2d():
    returns = np.array(
        [
            [0.01, 0.02],
            [0.02, -0.01],
            [0.03, 0.03],
            [0.02, -0.02],
            [-0.01, 0.04],
            [-0.02, -0.01],
        ]
    )

    result = autocorrelation_adjusted_sharpe_ratio(
        returns,
        annualization_factor=3,
    )

    expected = np.array(
        [
            autocorrelation_adjusted_sharpe_ratio(
                returns[:, i],
                annualization_factor=3,
            )
            for i in range(returns.shape[1])
        ]
    )

    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "returns, annualization_factor",
    [
        ([], 1),
        ([0.01], 1),
        ([0.01, 0.02], 3),
        ([0.01, 0.01, 0.01], 2),
        ([0.0, 0.0, 0.0], 2),
        ([0.01, np.nan, 0.03], 2),
        ([0.01, np.inf, 0.03], 2),
        ([0.01, -np.inf, 0.03], 2),
    ],
)
def test_autocorrelation_adjusted_sharpe_ratio_edge_cases(
    returns, annualization_factor
):
    result = autocorrelation_adjusted_sharpe_ratio(
        returns,
        annualization_factor=annualization_factor,
    )

    assert np.isnan(result)


def test_autocorrelation_adjusted_sharpe_ratio_nan_columns():
    returns = np.array(
        [
            [0.01, 0.01, 0.01],
            [0.02, np.nan, 0.01],
            [-0.01, 0.02, 0.01],
            [0.03, 0.03, 0.01],
        ]
    )

    result = autocorrelation_adjusted_sharpe_ratio(
        returns,
        annualization_factor=2,
    )

    assert np.isfinite(result[0])
    assert np.isnan(result[1])
    assert np.isnan(result[2])


@pytest.mark.parametrize(
    "annualization_factor",
    [0, -1, 2.5, True, np.bool_(True)],
)
def test_autocorrelation_adjusted_sharpe_ratio_invalid_factor(
    annualization_factor,
):
    with pytest.raises(ValueError, match="annualization_factor"):
        autocorrelation_adjusted_sharpe_ratio(
            [0.01, 0.02, 0.03],
            annualization_factor=annualization_factor,
        )


@pytest.mark.parametrize("risk_free_rate", [np.nan, np.inf, -np.inf])
def test_autocorrelation_adjusted_sharpe_ratio_invalid_risk_free_rate(
    risk_free_rate,
):
    with pytest.raises(ValueError, match="risk_free_rate"):
        autocorrelation_adjusted_sharpe_ratio(
            [0.01, 0.02, 0.03],
            annualization_factor=2,
            risk_free_rate=risk_free_rate,
        )


@pytest.mark.parametrize("returns", [0.01, np.ones((3, 2, 2))])
def test_autocorrelation_adjusted_sharpe_ratio_invalid_dimensions(
    returns,
):
    with pytest.raises(ValueError, match="returns"):
        autocorrelation_adjusted_sharpe_ratio(
            returns,
            annualization_factor=2,
        )
