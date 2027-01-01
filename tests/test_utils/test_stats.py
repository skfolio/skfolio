from __future__ import annotations

import itertools
import math
import warnings
from unittest.mock import call, patch

import cvxpy as cp
import numpy as np
import pytest
import scipy.cluster.hierarchy as sch
import scipy.linalg as sla
import scipy.spatial.distance as scd
from numpy.testing import assert_allclose

from skfolio.cluster import LinkageMethod
from skfolio.datasets import load_nasdaq_dataset, load_sp500_dataset
from skfolio.distance import PearsonDistance
from skfolio.preprocessing import prices_to_returns
from skfolio.utils.stats import (
    _forward_mean_return,
    _market_returns,
    assert_is_distance,
    assert_is_square,
    assert_is_symmetric,
    combination_by_index,
    commutation_matrix,
    compute_optimal_n_clusters,
    corr_to_cov,
    cov_nearest,
    cov_to_corr,
    cs_pearson_correlation,
    cs_rank,
    cs_spearman_correlation,
    inverse_multiply,
    is_cholesky_dec,
    is_positive_definite,
    is_positive_semidefinite,
    minimize_relative_weight_deviation,
    multiply_by_inverse,
    n_bins_freedman,
    n_bins_knuth,
    rand_weights,
    rand_weights_dirichlet,
    safe_cholesky,
    safe_divide,
    sample_unique_subsets,
    squared_mahalanobis_dist,
    squared_standardized_euclidean_dist,
    symmetric_step_up_matrix,
    symmetrize,
)


def _norm_frobenious(x, y):
    return np.sqrt(((x - y) ** 2).sum())


@pytest.fixture(scope="module")
def X():
    prices = load_sp500_dataset()
    X = prices_to_returns(X=prices)
    return X


@pytest.fixture(scope="module")
def returns():
    prices = load_sp500_dataset()
    X = prices_to_returns(X=prices[["AAPL"]], log_returns=False)
    returns = X.to_numpy().reshape(-1)
    return returns


@pytest.fixture(scope="module")
def nasdaq_X(remote_dataset):
    prices = remote_dataset(load_nasdaq_dataset)
    nasdaq_X = prices_to_returns(prices)
    return nasdaq_X


@pytest.fixture(scope="module")
def distance(X):
    distance_estimator = PearsonDistance()
    distance_estimator.fit(X)
    distance = distance_estimator.distance_
    return distance


@pytest.fixture(scope="module")
def linkage_matrix(distance):
    condensed_distance = scd.squareform(distance, checks=False)
    linkage_matrix = sch.linkage(
        condensed_distance,
        method=LinkageMethod.SINGLE.value,
        optimal_ordering=False,
    )
    return linkage_matrix


@pytest.fixture()
def weights():
    weights = np.array(
        [
            0.15686274156862742,
            0.09803922098039221,
            0.07843137078431371,
            0.12500000125000002,
            0.20833333208333335,
            0.3333333333333333,
        ]
    )
    return weights


def test_n_bins_freedman(returns):
    n_bins = n_bins_freedman(returns)
    assert n_bins == 329


def test_n_bins_freedman_rejects_non_vector_input():
    with pytest.raises(ValueError, match="1d-array"):
        n_bins_freedman(np.ones((2, 2)))


def test_n_bins_freedman_returns_default_for_constant_input():
    assert n_bins_freedman(np.ones(10)) == 5


def test_n_bins_knuth(returns):
    n_bins = n_bins_knuth(returns)
    assert n_bins == 346


def test_n_bins_knuth_is_bounded_with_repeated_values():
    # Repeated values keep improving the Knuth objective as the bins narrow.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    x[rng.random(1000) < 0.8] = 0.0

    assert n_bins_knuth(x) <= len(x)


def test_n_bins_knuth_is_bounded_when_freedman_exceeds_n():
    # A narrow core with a few outliers puts the Freedman starting point above n.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    x[10:] *= 1e-3

    assert n_bins_freedman(x) > len(x)
    assert n_bins_knuth(x) <= len(x)


def test_n_bins_knuth_can_return_n_bins():
    assert n_bins_knuth(np.array([-2.6, -1.7, 1.5, 1.8, 2.2])) == 5


@pytest.mark.parametrize(
    ("x", "expected"),
    [(np.eye(2), True), (np.array([[1.0, 2.0], [2.0, 1.0]]), False)],
)
def test_is_positive_definite(x, expected):
    assert is_positive_definite(x) == expected


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (np.eye(2), True),
        (np.ones((2, 2)), True),
        (np.zeros((2, 2)), True),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), False),
        (np.diag([1.0, -1e-14]), False),
    ],
)
def test_is_positive_semidefinite(x, expected):
    assert is_positive_semidefinite(x) is expected


@pytest.mark.parametrize(
    ("eigenvalue", "expected"),
    [(-2e-12, False), (-1e-12, True), (-5e-13, True), (0.0, True)],
)
def test_is_positive_semidefinite_tolerance(eigenvalue, expected):
    x = np.diag([1.0, eigenvalue])
    assert is_positive_semidefinite(x, atol=1e-12) is expected


def test_cov_nearest(nasdaq_X):
    X = nasdaq_X.iloc[:100, :150]
    cov = np.cov(np.array(X).T)
    corr, _ = cov_to_corr(cov)
    _, _ = np.linalg.eigh(corr)
    assert not is_cholesky_dec(cov)
    cov2 = cov_nearest(cov, higham=False)
    assert is_cholesky_dec(cov2)


def test_corr_nearest_psd():
    x = np.array([[1, -0.2, -0.9], [-0.2, 1, -0.2], [-0.9, -0.2, 1]])
    y = cov_nearest(x, higham=True)
    np.testing.assert_almost_equal(x, y)
    y = cov_nearest(x, higham=False)
    np.testing.assert_almost_equal(x, y)


def test_corr_nearest_non_psd():
    x = np.array(
        [
            1,
            0.477,
            0.644,
            0.478,
            0.651,
            0.826,
            0.477,
            1,
            0.516,
            0.233,
            0.682,
            0.75,
            0.644,
            0.516,
            1,
            0.599,
            0.581,
            0.742,
            0.478,
            0.233,
            0.599,
            1,
            0.741,
            0.8,
            0.651,
            0.682,
            0.581,
            0.741,
            1,
            0.798,
            0.826,
            0.75,
            0.742,
            0.8,
            0.798,
            1,
        ]
    ).reshape(6, 6)
    assert not is_cholesky_dec(x)

    y = cov_nearest(x, higham=False)
    assert is_cholesky_dec(y)
    np.testing.assert_almost_equal(
        y,
        np.array(
            [
                1.0,
                0.4808738,
                0.64110485,
                0.48219267,
                0.64263258,
                0.80093596,
                0.4808738,
                1.0,
                0.51168908,
                0.2425915,
                0.66965194,
                0.71938778,
                0.64110485,
                0.51168908,
                1.0,
                0.59295412,
                0.58054676,
                0.73448752,
                0.48219267,
                0.2425915,
                0.59295412,
                1.0,
                0.72583221,
                0.76455881,
                0.64263258,
                0.66965194,
                0.58054676,
                0.72583221,
                1.0,
                0.79668556,
                0.80093596,
                0.71938778,
                0.73448752,
                0.76455881,
                0.79668556,
                1.0,
            ]
        ).reshape(6, 6),
    )
    np.testing.assert_almost_equal(_norm_frobenious(x, y), 0.08390962832371579)

    y = cov_nearest(x, higham=True)
    assert is_cholesky_dec(y)
    np.testing.assert_almost_equal(
        y,
        np.array(
            [
                1.0,
                0.48778612,
                0.64293091,
                0.49045543,
                0.64471508,
                0.80821008,
                0.48778612,
                1.0,
                0.51451154,
                0.25034126,
                0.67324973,
                0.72523171,
                0.64293091,
                0.51451154,
                1.0,
                0.59728118,
                0.5818673,
                0.74445497,
                0.49045543,
                0.25034126,
                0.59728118,
                1.0,
                0.7308955,
                0.77139846,
                0.64471508,
                0.67324973,
                0.5818673,
                0.7308955,
                1.0,
                0.81243213,
                0.80821008,
                0.72523171,
                0.74445497,
                0.77139846,
                0.81243213,
                1.0,
            ]
        ).reshape(6, 6),
    )
    np.testing.assert_almost_equal(_norm_frobenious(x, y), 0.07429322106703319)


def test_commutation_matrix():
    def vec(y):
        m, n = y.shape
        return y.reshape(m * n, order="F")

    x = np.random.rand(500, 500)
    k = commutation_matrix(x)

    assert np.all(k @ vec(x) == vec(x.T))


def test_compute_optimal_n_clusters(distance, linkage_matrix):
    n_clusters = compute_optimal_n_clusters(
        distance=distance, linkage_matrix=linkage_matrix
    )
    assert n_clusters == 4


def test_inverse_multiply(X):
    cov = np.cov(X.T)
    a = cov[12:, :][:, :-12]
    b = cov[:8, :][:, -12:]

    r1 = inverse_multiply(a, b)
    r2 = np.linalg.inv(a) @ b
    np.testing.assert_array_almost_equal(r1, r2)


def test_inverse_multiply_requires_compatible_dimensions():
    with pytest.raises(ValueError, match="Wrong dimension"):
        inverse_multiply(np.eye(2), np.ones(3))


def test_multiply_by_inverse(X):
    cov = np.cov(X.T)
    a = cov[:12, :][:, -8:]
    b = cov[12:, :][:, :-12]

    r1 = multiply_by_inverse(a, b)
    r2 = a @ np.linalg.inv(b)
    np.testing.assert_array_almost_equal(r1, r2)


@pytest.mark.parametrize("n1", [5])
@pytest.mark.parametrize("n2", [4, 5, 6])
def test_symmetric_step_up_matrix(n1, n2):
    m = symmetric_step_up_matrix(n1, n2)
    np.testing.assert_array_almost_equal(m @ np.ones(n2), np.ones(n1))


class TestSymmetrize:
    """Tests for the symmetrize utility."""

    def test_full_matrix(self):
        m = np.array([[1.0, 2.0], [4.0, 5.0]])
        symmetrize(m)
        np.testing.assert_array_equal(m, np.array([[1.0, 3.0], [3.0, 5.0]]))

    def test_with_where_mask(self):
        m = np.full((3, 3), np.nan)
        m[:2, :2] = [[1.0, 2.0], [4.0, 5.0]]
        where = np.array([True, True, False])
        symmetrize(m, where=where)
        np.testing.assert_array_equal(m[:2, :2], [[1.0, 3.0], [3.0, 5.0]])
        assert np.all(np.isnan(m[2, :]))

    def test_all_nan_is_noop(self):
        m = np.full((2, 2), np.nan)
        original = m.copy()
        symmetrize(m, where=np.array([False, False]))
        np.testing.assert_array_equal(np.isnan(m), np.isnan(original))

    def test_inplace(self):
        m = np.array([[1.0, 0.0], [2.0, 1.0]])
        original_id = id(m)
        result = symmetrize(m)
        assert result is None
        assert id(m) == original_id


class TestSafeCholesky:
    """Tests for the safe_cholesky utility."""

    def test_zero_matrix_fallback_adds_positive_ridge(self):
        cov = np.zeros((2, 2))
        chol = safe_cholesky(cov)
        reconstructed = chol @ chol.T
        np.testing.assert_allclose(reconstructed, np.diag(np.diag(reconstructed)))
        assert np.all(np.diag(reconstructed) > 0.0)

    def test_fallback_symmetrizes_near_spd_matrix(self):
        cov = np.array([[1.0, 1.0 + 1e-14], [1.0 - 1e-14, 1.0]])
        chol = safe_cholesky(cov)
        reconstructed = chol @ chol.T
        np.testing.assert_allclose(reconstructed, np.array([[1.0, 1.0], [1.0, 1.0]]))

    def test_does_not_mutate_input(self):
        cov = np.zeros((2, 2))
        cov_copy = cov.copy()
        _ = safe_cholesky(cov)
        np.testing.assert_array_equal(cov, cov_copy)

    def test_raises_on_strongly_indefinite_matrix(self):
        cov = np.array([[1.0, 2.0], [2.0, 1.0]])
        with pytest.raises(ValueError, match="Cholesky failed"):
            safe_cholesky(cov, max_tries=3)


# Generated by CodiumAI
class TestRandWeightsDirichlet:
    #  The function returns an array of n weights that sum to one.
    def test_weights_sum_to_one(self):
        weights = rand_weights_dirichlet(5)
        assert np.isclose(np.sum(weights), 1.0)

    #  The function returns an array of length n.
    def test_array_length(self):
        n = 10
        weights = rand_weights_dirichlet(n)
        assert len(weights) == n

    #  The function returns an array of floats.
    def test_array_type(self):
        weights = rand_weights_dirichlet(3)
        assert all(isinstance(w, float) for w in weights)


# Generated by CodiumAI
class TestRandWeights:
    #  Returns an array of n random weights that sum to 1.
    def test_weights_sum_to_one(self):
        weights = rand_weights(5)
        assert np.isclose(np.sum(weights), 1.0)

    #  Returns an array of n random weights that sum to 1, when n is 1.
    def test_weights_sum_to_one_n_1(self):
        weights = rand_weights(1)
        assert np.isclose(np.sum(weights), 1.0)

    #  Returns an array of n random weights that sum to 1, when n is 2.
    def test_weights_sum_to_one_n_2(self):
        weights = rand_weights(2)
        assert np.isclose(np.sum(weights), 1.0)


# Generated by CodiumAI
class TestIsDefPos:
    #  Returns True for a 2x2 definite-positive matrix
    def test_definite_positive_2x2(self):
        matrix = np.array([[2, 1], [1, 2]])
        assert is_cholesky_dec(matrix) is True

    #  Returns False for a 2x2 negative definite matrix
    def test_negative_definite_2x2(self):
        matrix = np.array([[-2, -1], [-1, -2]])
        assert is_cholesky_dec(matrix) is False

    #  Returns False for a 3x3 negative definite matrix
    def test_negative_definite_3x3(self):
        matrix = np.array([[-2, -1, 0], [-1, -2, -1], [0, -1, -2]])
        assert is_cholesky_dec(matrix) is False


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize(
    "off_diagonal, expected", [(1.0, True), (4.0, False), (5.0, False)]
)
def test_is_cholesky_dec_overwrite_input(order, off_diagonal, expected):
    """Success and failure both preserve the input unless overwrite is allowed."""
    x = np.array([[4.0, off_diagonal], [off_diagonal, 4.0]], order=order)
    original = x.copy()
    assert is_cholesky_dec(x) is expected
    np.testing.assert_array_equal(x, original)
    assert is_cholesky_dec(x, overwrite_input=True) is expected


def test_is_cholesky_dec_fortran_buffer():
    """A compatible buffer is passed directly to SciPy with permission to overwrite."""
    x = np.array([[4.0, 1.0], [1.0, 2.0]], order="F")
    with patch.object(sla, "cho_factor", wraps=sla.cho_factor) as cho_factor:
        assert is_cholesky_dec(x, overwrite_input=True)

    cho_factor.assert_called_once()
    assert cho_factor.call_args.args[0] is x
    assert cho_factor.call_args.kwargs["lower"] is True
    assert cho_factor.call_args.kwargs["overwrite_a"] is True


def test_is_cholesky_dec_read_only():
    """An overwrite request must respect a read-only buffer."""
    x = np.array([[4.0, 1.0], [1.0, 2.0]], order="F")
    original = x.copy()
    x.flags.writeable = False
    assert is_cholesky_dec(x, overwrite_input=True)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("overwrite_input", [False, True])
def test_is_cholesky_dec_lower_triangle(overwrite_input):
    """The unused upper triangle must have no effect on the decision."""
    x = np.array([[4.0, 9.0], [1.0, 2.0]], order="F")
    assert is_cholesky_dec(x, overwrite_input=overwrite_input)


@pytest.mark.parametrize(
    "x",
    [
        np.array([[1.0, 1.0j], [-1.0j, 0.5]], order="F"),
        np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32, order="F"),
        np.eye(4)[::2, ::2],
        np.ones((2, 3), order="F"),
        np.stack([np.eye(2), np.ones((2, 2))]),
    ],
)
def test_is_cholesky_dec_fallback(x):
    """Unsupported buffers retain the NumPy behavior and stay intact."""
    original = x.copy()
    expected = is_cholesky_dec(x)
    assert is_cholesky_dec(x, overwrite_input=True) is expected
    np.testing.assert_array_equal(x, original)


# Generated by CodiumAI
class TestAssertIsSquare:
    #  The function receives a square matrix and does not raise any error.
    def test_square_matrix_no_error(self):
        # Arrange
        x = np.array([[1, 2], [3, 4]])

        # Act and Assert
        assert_is_square(x)

    #  The function receives a non-square matrix with shape (n,m)
    #  where n != m and raises a ValueError.
    def test_non_square_matrix_value_error(self):
        # Arrange
        x = np.array([[1, 2, 3], [4, 5, 6]])

        # Act and Assert
        with pytest.raises(ValueError, match="The matrix must be square"):
            assert_is_square(x)

    #  The function receives a non-square matrix with shape (n,1)
    #  where n > 1 and raises a ValueError.
    def test_non_square_matrix_value_error_2(self):
        # Arrange
        x = np.array([[1], [2], [3]])

        # Act and Assert
        with pytest.raises(ValueError, match="The matrix must be square"):
            assert_is_square(x)


# Generated by CodiumAI
class TestAssertIsSymmetric:
    #  The function should not raise an error when given a symmetric matrix.
    def test_symmetric_matrix(self):
        matrix = np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]])
        try:
            assert_is_symmetric(matrix)
        except ValueError:
            pytest.fail("assert_is_symmetric raised ValueError unexpectedly")

    #  The function should raise a ValueError when given a non-square matrix.
    def test_non_square_matrix(self):
        matrix = np.array([[1, 2, 3], [4, 5, 6]])
        with pytest.raises(ValueError, match="The matrix must be square"):
            assert_is_symmetric(matrix)

    #  The function should raise a ValueError when given a non-symmetric matrix.
    def test_non_symmetric_matrix(self):
        matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        with pytest.raises(ValueError, match="The matrix must be symmetric"):
            assert_is_symmetric(matrix)


# Generated by CodiumAI
class TestAssertIsDistance:
    #  The function receives a valid distance matrix and does not raise any errors.
    def test_valid_distance_matrix(self):
        # Arrange
        x = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]])

        # Act and Assert
        assert_is_distance(x)

    #  The function receives a non-square matrix and raises a ValueError.
    def test_non_square_matrix(self):
        # Arrange
        x = np.array([[0, 1, 2], [1, 0, 3]])

        # Act and Assert
        with pytest.raises(ValueError, match="The matrix must be square"):
            assert_is_distance(x)

    #  The function receives a non-symmetric matrix and raises a ValueError.
    def test_non_symmetric_matrix(self):
        # Arrange
        x = np.array([[0, 1, 2], [1, 0, 3], [2, 4, 0]])

        # Act and Assert
        with pytest.raises(ValueError, match="The matrix must be symmetric"):
            assert_is_distance(x)

    def test_nonzero_diagonal(self):
        with pytest.raises(ValueError, match="diagonal elements"):
            assert_is_distance(np.eye(2))

    def test_near_symmetric_distance_matrix(self):
        x = np.array([[0.0, 0.3, 0.2], [0.3 + 5e-6, 0.0, 0.1], [0.2, 0.1, 0.0]])
        assert_is_distance(x)

    def test_near_symmetric_distance_matrix_above_tolerance(self):
        x = np.array([[0.0, 0.3, 0.2], [0.3 + 2e-5, 0.0, 0.1], [0.2, 0.1, 0.0]])
        with pytest.raises(ValueError, match="The matrix must be symmetric"):
            assert_is_distance(x)


# Generated by CodiumAI
class TestCovToCorr:
    #  Should return a tuple with two ndarrays when given a valid 2D ndarray
    #  as input
    def test_valid_input(self):
        # Arrange
        cov = np.array([[1, 2], [2, 4]])

        # Act
        corr, std = cov_to_corr(cov)

        # Assert
        assert isinstance(corr, np.ndarray)
        assert isinstance(std, np.ndarray)

    def test_zero_variance_returns_nan_off_diagonal_and_unit_diagonal(self):
        cov = np.array([[0.0, 0.0], [0.0, 4.0]])

        corr, std = cov_to_corr(cov)

        np.testing.assert_allclose(std, np.array([0.0, 2.0]))
        np.testing.assert_allclose(np.diag(corr), 1.0)
        assert np.isnan(corr[0, 1])
        assert np.isnan(corr[1, 0])

    #  Should raise a ValueError when given a 1D ndarray as input
    def test_1d_input(self):
        # Arrange
        cov = np.array([1, 2, 3])

        # Act and Assert
        with pytest.raises(
            ValueError, match="`cov` must be a 2D array, got a 1D array"
        ):
            cov_to_corr(cov)

    #  Should raise a ValueError when given a 3D ndarray as input
    def test_3d_input(self):
        # Arrange
        cov = np.array([[[1, 0], [0, 1]], [[2, 0], [0, 2]], [[3, 0], [0, 3]]])

        # Act and Assert
        with pytest.raises(
            ValueError, match="`cov` must be a 2D array, got a 3D array"
        ):
            cov_to_corr(cov)


# Generated by CodiumAI
class TestCorrToCov:
    #  Should return a covariance matrix with the same shape as the input
    #  correlation matrix and standard deviation vector
    def test_same_shape(self):
        corr = np.array([[1, 0.5], [0.5, 1]])
        std = np.array([1, 2])
        expected_cov = np.array([[1, 1], [1, 4]])

        cov = corr_to_cov(corr, std)

        assert cov.shape == corr.shape == expected_cov.shape

    #  Should raise a ValueError when the input standard deviation vector
    #  is not a 1D array
    def test_invalid_std(self):
        corr = np.array([[1, 0.5], [0.5, 1]])
        std = np.array([[1, 2], [3, 4]])

        with pytest.raises(
            ValueError, match="`std` must be a 1D array, got a 2D array"
        ):
            corr_to_cov(corr, std)


class TestSafeDivide:
    @pytest.mark.parametrize("dtype", [float, np.int64, np.float32])
    def test_scalar_division(self, dtype):
        result = safe_divide(dtype(6), dtype(2))
        assert isinstance(result, float)
        assert result == 3.0

    def test_zero_denominator_uses_fill_value(self):
        assert np.isnan(safe_divide(1.0, 0.0, np.nan))

    def test_near_zero_denominator_uses_fill_value(self):
        assert np.isnan(safe_divide(1.0, 1e-14, np.nan, atol=1e-12))

    def test_array_broadcasting(self):
        result = safe_divide(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 0.0, 2.0]),
            np.nan,
        )
        expected = np.array([1.0, np.nan, 1.5])
        np.testing.assert_allclose(result, expected, equal_nan=True)

    def test_non_finite_outputs_use_fill_value(self):
        result = safe_divide(
            np.array([np.nan, np.inf, 4.0]),
            np.array([2.0, 2.0, 0.0]),
            -1.0,
        )
        expected = np.array([-1.0, -1.0, -1.0])
        np.testing.assert_allclose(result, expected)

    def test_negative_atol_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            safe_divide(1.0, 1.0, atol=-1e-12)

    #  Should raise a ValueError when the input correlation matrix is not a
    #  2D array
    def test_invalid_corr(self):
        corr = np.array([1, 0.5, 0.5, 1])
        std = np.array([1, 2])

        with pytest.raises(
            ValueError, match="`corr` must be a 2D array, got a 1D array"
        ):
            corr_to_cov(corr, std)


# Generated by CodiumAI
class TestCovNearest:
    #  Should return the input covariance matrix if it is already
    #  positive semi-definite.
    def test_return_input_covariance_matrix_if_positive_semi_definite(self):
        cov = np.array([[1, 0], [0, 1]])
        result = cov_nearest(cov)
        np.testing.assert_array_equal(result, cov)

    #  Should raise a ValueError if the input covariance matrix is not
    #  square.
    def test_raise_value_error_if_input_covariance_matrix_not_square(self):
        cov = np.array([[1, 0, 0], [0, 1, 0]])
        with pytest.raises(ValueError, match="The matrix must be square"):
            cov_nearest(cov)

    #  Should raise a ValueError if the input covariance matrix is not
    #  symmetric.
    def test_raise_value_error_if_input_covariance_matrix_not_symmetric(self):
        cov = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match="The matrix must be symmetric"):
            cov_nearest(cov)

    @pytest.mark.parametrize("higham", [False, True])
    @pytest.mark.parametrize(
        "cov",
        [
            pytest.param(np.ones((2, 2)) * 1e-4, id="singular"),
            pytest.param(
                np.array([[1.0, 4.0], [4.0, 1.0]]) * 1e-4,
                id="materially-indefinite",
            ),
            pytest.param(
                np.array([[1, 1 - 1e-14], [1 - 1e-14, 1]]) * 1e-4,
                id="near-singular",
            ),
            pytest.param(
                np.cov(
                    np.random.default_rng(10).standard_normal((4, 6)) * 0.01,
                    rowvar=False,
                ),
                id="seed-10",
            ),
            pytest.param(
                np.cov(
                    np.random.default_rng(0).standard_normal((20, 50)) * 0.01,
                    rowvar=False,
                ),
                id="many-assets",
            ),
        ],
    )
    def test_repair_preserves_variances_and_is_idempotent(self, cov, higham):
        original = cov.copy()
        repaired = cov_nearest(cov, higham=higham)

        assert np.isfinite(repaired).all()
        np.testing.assert_array_equal(repaired, repaired.T)
        np.testing.assert_array_equal(np.diag(repaired), np.diag(original))
        np.testing.assert_array_equal(cov, original)
        assert is_cholesky_dec(repaired)
        assert np.linalg.eigh(repaired)[0][0] > 0
        assert np.linalg.eigvalsh(repaired)[0] > 0
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            assert cov_nearest(repaired, higham=higham, warn=True) is repaired
        assert not recorded

    @pytest.mark.parametrize("higham", [False, True])
    @pytest.mark.parametrize(
        "cov",
        [np.array([[2.0, 0.3], [0.3, 0.5]]), np.diag([1e-20, 1.0, 1e20])],
    )
    def test_healthy_covariance_is_returned_unchanged(self, cov, higham):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            assert cov_nearest(cov, higham=higham, warn=True) is cov
        assert not recorded

    @pytest.mark.parametrize("higham", [False, True])
    @pytest.mark.parametrize("scale", [1e-8, 1e8])
    def test_repair_is_scale_invariant(self, higham, scale):
        cov = np.outer([0.01, 0.02, 0.03], [0.01, 0.02, 0.03])
        repaired = cov_nearest(cov, higham=higham)
        scaled = cov_nearest(cov * scale, higham=higham)
        assert_allclose(scaled / scale, repaired, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("higham", [False, True])
    @pytest.mark.parametrize("matrix", [[[1, 2], [2, 4]], [[0.2, 0.6], [0.6, 1.8]]])
    def test_float32_repair(self, higham, matrix):
        cov = np.array(matrix, dtype=np.float32) * 1e-4
        original = cov.copy()
        repaired = cov_nearest(cov, higham=higham)
        assert is_cholesky_dec(repaired)
        assert np.linalg.eigh(repaired)[0][0] > 0
        np.testing.assert_array_equal(np.diag(repaired), np.diag(cov))
        np.testing.assert_array_equal(cov, original)

    @pytest.mark.parametrize("higham", [False, True])
    @pytest.mark.parametrize("warn", [False, True])
    def test_repair_warning_is_opt_in(self, higham, warn):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            cov_nearest(np.ones((2, 2)), higham=higham, warn=warn)
        assert len(recorded) == int(warn)
        if warn:
            assert recorded[0].category is UserWarning
            assert "nearest positive definite covariance" in str(recorded[0].message)

    @pytest.mark.parametrize("higham", [False, True])
    @pytest.mark.parametrize(
        "cov,match",
        [
            (
                np.diag([0.0, 1.0]),
                "The covariance matrix must contain only finite values",
            ),
            (
                np.diag([-1.0, 1.0]),
                "The covariance matrix must contain only finite values",
            ),
            (
                np.array([[1.0, np.inf], [np.inf, 1.0]]),
                "The covariance matrix must contain only finite values",
            ),
            # NaN != NaN, so the symmetry check rejects this matrix first.
            (np.array([[1.0, np.nan], [np.nan, 1.0]]), "The matrix must be symmetric"),
        ],
    )
    def test_invalid_variances_or_nonfinite_values_raise(self, cov, match, higham):
        with pytest.raises(ValueError, match=match):
            cov_nearest(cov, higham=higham)

    def test_higham_iteration_limit(self):
        with pytest.raises(ValueError, match="Unable to find"):
            cov_nearest(
                np.array([[1.0, 2.0], [2.0, 1.0]]), higham=True, higham_max_iteration=1
            )

    @pytest.mark.parametrize(
        "failures, negative_eigenvalue, raises",
        [(1, -1e-20, False), (2, -1e-20, False), (2, -1e-8, True)],
        ids=["retry", "roundoff-after-retry", "material-failure"],
    )
    def test_final_eigenvalue_check(
        self, monkeypatch, failures, negative_eigenvalue, raises
    ):
        # Inject solver disagreement deterministically instead of relying on
        # platform-dependent rounding near a zero eigenvalue.
        eigvalsh = np.linalg.eigvalsh
        checks = 0

        def eigenvalues(matrix):
            nonlocal checks
            values = eigvalsh(matrix)
            if np.all(np.diag(matrix) == 1e-4):
                checks += 1
                if checks <= failures:
                    values[0] = negative_eigenvalue
            return values

        monkeypatch.setattr(np.linalg, "eigvalsh", eigenvalues)
        cov = np.array([[1.0, 2.0], [2.0, 1.0]]) * 1e-4
        if raises:
            with pytest.raises(ValueError, match="Unable to find"):
                cov_nearest(cov)
        else:
            repaired = cov_nearest(cov)
            assert is_cholesky_dec(repaired)
            np.testing.assert_array_equal(np.diag(repaired), np.diag(cov))
        assert checks == 2

    def test_failed_cholesky_after_retry_raises(self, monkeypatch):
        monkeypatch.setattr("skfolio.utils.stats.is_cholesky_dec", lambda _: False)
        with pytest.raises(ValueError, match="Unable to find"):
            cov_nearest(np.ones((2, 2)))


class TestMinimizeRelativeWeightDeviation:
    def tests_no_constraints(self, weights):
        new_weights = minimize_relative_weight_deviation(
            weights=weights, min_weights=np.zeros(6), max_weights=np.ones(6)
        )

        np.testing.assert_array_almost_equal(weights, new_weights)

    def tests_constraints(self, weights):
        new_weights = minimize_relative_weight_deviation(
            weights=weights, min_weights=np.ones(6) * 0.1, max_weights=np.ones(6) * 0.18
        )

        assert np.isclose(sum(new_weights), 1.0)
        np.testing.assert_array_almost_equal(
            new_weights, np.array([0.18, 0.16116994, 0.11883005, 0.18, 0.18, 0.18])
        )

    def test_non_feasible(self, weights):
        with pytest.raises(cp.SolverError, match="Solver 'CLARABEL' failed"):
            _ = minimize_relative_weight_deviation(
                weights=weights, min_weights=np.zeros(6), max_weights=np.ones(6) * 0.1
            )

    @pytest.mark.parametrize(
        "weights,min_weights,max_weights,error",
        [
            (np.array([0.5, 0.5]), np.zeros(1), np.ones(2), "same size"),
            (
                np.array([-0.1, 1.1]),
                np.zeros(2),
                np.ones(2),
                "strictly positive",
            ),
            (
                np.array([0.0, 1.0]),
                np.zeros(2),
                np.ones(2),
                "strictly positive",
            ),
            (np.array([0.2, 0.2]), np.zeros(2), np.ones(2), "sum to one"),
            (
                np.array([0.5, 0.5]),
                np.array([0.6, 0.0]),
                np.array([0.5, 1.0]),
                "lower or equal",
            ),
        ],
    )
    def test_invalid_inputs(self, weights, min_weights, max_weights, error):
        with pytest.raises(ValueError, match=error):
            minimize_relative_weight_deviation(weights, min_weights, max_weights)


# Helper to generate all combinations for small N, k
def generate_all_combinations(N: int, k: int):
    return list(itertools.combinations(range(N), k))


@pytest.mark.parametrize(
    "N,k",
    [
        (5, 1),
        (5, 2),
        (5, 3),
        (5, 5),
        (6, 3),
    ],
)
def test_unrank_all_positions(N, k):
    """Test that it maps every possible index correctly for small N,k."""
    all_combos = generate_all_combinations(N, k)
    M = math.comb(N, k)
    for idx in range(M):
        expected = list(all_combos[idx])
        result = combination_by_index(idx, N, k)
        np.testing.assert_array_equal(expected, result)


def test_unrank_invalid_index():
    """Out-of-range indices should raise ValueError."""
    with pytest.raises(ValueError, match="Index -1 out of range"):
        combination_by_index(-1, 5, 2)
    with pytest.raises(ValueError, match="Index 10 out of range"):
        combination_by_index(math.comb(5, 2), 5, 2)


def test_unrank_combination_full_cycle():
    """Unranking all indices yields the full set of combinations exactly once."""
    N, k = 7, 3
    all_combos = generate_all_combinations(N, k)
    M = math.comb(N, k)
    results = [tuple(combination_by_index(i, N, k)) for i in range(M)]
    assert set(results) == set(all_combos)
    assert len(results) == len(all_combos)


def test_unrank_edge_cases():
    """Handle k=0 and k=N edge cases correctly."""
    # k = 0: only one empty combination
    np.testing.assert_array_equal(combination_by_index(0, 5, 0), [])
    with pytest.raises(ValueError, match="Index 1 out of range"):
        combination_by_index(1, 5, 0)

    # k = N: only one full combination
    np.testing.assert_array_equal(combination_by_index(0, 5, 5), [0, 1, 2, 3, 4])
    with pytest.raises(ValueError, match="Index 1 out of range"):
        combination_by_index(1, 5, 5)


def test_sample_unique_subsets_properties():
    n, k, n_subsets = 10, 4, 20
    subs = sample_unique_subsets(n, k, n_subsets, random_state=1)
    assert isinstance(subs, np.ndarray)
    assert subs.shape == (n_subsets, k)
    seen = set()
    for row in subs:
        lst = row.tolist()
        assert len(lst) == k
        assert lst == sorted(lst)
        assert all(0 <= x < n for x in lst)
        seen.add(tuple(lst))
    assert len(seen) == n_subsets


def test_sample_unique_subsets_full_cycle():
    n, k = 5, 3
    total = math.comb(n, k)
    subs = sample_unique_subsets(n, k, total, random_state=42)
    expected = set(generate_all_combinations(n, k))
    actual = set(tuple(row.tolist()) for row in subs)
    assert actual == expected
    assert subs.shape[0] == total


def test_sample_unique_subsets_big_comb():
    n, k = 100, 10
    total = math.comb(n, k)
    assert total > 1e9
    subs = sample_unique_subsets(n, k, 5, random_state=42)
    assert subs.shape == (5, 10)


def test_sample_unique_subsets_beyond_platform_size():
    # C(100, 20) exceeds the length limit of a Python range even on 64-bit.
    subsets = sample_unique_subsets(100, 20, 5, random_state=42)
    assert subsets.shape == (5, 20)
    assert np.all((0 <= subsets) & (subsets < 100))
    assert np.all(np.diff(subsets, axis=1) > 0)
    assert len(np.unique(subsets, axis=0)) == 5
    np.testing.assert_array_equal(
        subsets, sample_unique_subsets(100, 20, 5, random_state=42)
    )


def test_sample_unique_subsets_reuses_swapped_slots():
    total = math.comb(100, 20)
    with patch("random.Random.randrange", side_effect=[total - 2, 0, 0]) as draw:
        subsets = sample_unique_subsets(100, 20, 3, random_state=42)
    assert draw.call_args_list == [call(total - i) for i in range(3)]
    expected = [combination_by_index(i, 100, 20) for i in (total - 2, 0, total - 1)]
    np.testing.assert_array_equal(subsets, expected)


def test_sample_unique_subsets_errors():
    with pytest.raises(ValueError, match="n must be non-negative"):
        sample_unique_subsets(-1, 2, 1)
    with pytest.raises(ValueError, match="k=6 must satisfy 0 <= k <= n=5"):
        sample_unique_subsets(5, 6, 1)
    with pytest.raises(ValueError, match="n_subsets=11 must satisfy"):
        sample_unique_subsets(5, 2, math.comb(5, 2) + 1)


def test_edge_cases():
    # k=0
    arr0 = sample_unique_subsets(5, 0, 1, random_state=1)
    assert isinstance(arr0, np.ndarray)
    assert arr0.shape == (1, 0)
    with pytest.raises(ValueError, match="n_subsets=2 must satisfy"):
        sample_unique_subsets(5, 0, 2)
    # k=n
    arr1 = sample_unique_subsets(4, 4, 1, random_state=2)
    assert arr1.shape == (1, 4)
    assert arr1.tolist() == [list(range(4))]
    with pytest.raises(ValueError, match="n_subsets=2 must satisfy"):
        sample_unique_subsets(4, 4, 2)


class TestSquaredStandardizedEuclideanDist:
    """Tests for squared_standardized_euclidean_dist function."""

    def test_identity_covariance(self):
        """With identity covariance, result equals sum of squared returns."""
        returns = np.array([1.0, 2.0, 3.0])
        cov = np.eye(3)
        result = squared_standardized_euclidean_dist(returns, cov)
        expected = np.sum(returns**2)
        assert np.isclose(result, expected)

    def test_diagonal_covariance(self):
        """With diagonal covariance, result is sum of (r_i / sigma_i)^2."""
        returns = np.array([1.0, 2.0])
        cov = np.array([[4.0, 0.0], [0.0, 9.0]])  # std = [2, 3]
        result = squared_standardized_euclidean_dist(returns, cov)
        expected = (1.0 / 2.0) ** 2 + (2.0 / 3.0) ** 2
        assert np.isclose(result, expected)

    def test_zero_returns(self):
        """Zero returns should give zero distance."""
        returns = np.zeros(3)
        cov = np.eye(3)
        result = squared_standardized_euclidean_dist(returns, cov)
        assert result == 0.0

    def test_non_negative(self):
        """Result should always be non-negative."""
        rng = np.random.default_rng(42)
        returns = rng.standard_normal(5)
        cov = rng.random((5, 5))
        cov = cov @ cov.T + np.eye(5)  # Make positive definite
        result = squared_standardized_euclidean_dist(returns, cov)
        assert result >= 0.0


class TestSquaredMahalanobisDist:
    """Tests for squared_mahalanobis_dist function."""

    def test_identity_covariance(self):
        """With identity covariance, equals sum of squared returns."""
        returns = np.array([1.0, 2.0, 3.0])
        cov = np.eye(3)
        result = squared_mahalanobis_dist(returns, cov)
        expected = np.sum(returns**2)
        assert np.isclose(result, expected)

    def test_diagonal_covariance(self):
        """With diagonal covariance, equals sum of (r_i / sigma_i)^2."""
        returns = np.array([1.0, 2.0])
        cov = np.array([[4.0, 0.0], [0.0, 9.0]])
        result = squared_mahalanobis_dist(returns, cov)
        expected = (1.0 / 2.0) ** 2 + (2.0 / 3.0) ** 2
        assert np.isclose(result, expected)

    def test_zero_returns(self):
        """Zero returns should give zero distance."""
        returns = np.zeros(3)
        cov = np.eye(3)
        result = squared_mahalanobis_dist(returns, cov)
        assert result == 0.0

    def test_non_negative(self):
        """Result should always be non-negative."""
        rng = np.random.default_rng(42)
        returns = rng.standard_normal(5)
        cov = rng.random((5, 5))
        cov = cov @ cov.T + np.eye(5)
        result = squared_mahalanobis_dist(returns, cov)
        assert result >= 0.0

    def test_correlated_covariance(self):
        """Test with a correlated covariance matrix."""
        returns = np.array([1.0, 1.0])
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        result = squared_mahalanobis_dist(returns, cov)
        # Analytical: r^T @ inv(cov) @ r
        cov_inv = np.linalg.inv(cov)
        expected = returns @ cov_inv @ returns
        assert np.isclose(result, expected)

    def test_ridge_regularization(self):
        """Test that ridge regularization handles near-singular matrices."""
        # Create a nearly singular covariance matrix
        cov = np.array([[1.0, 0.9999], [0.9999, 1.0]])
        returns = np.array([1.0, 1.0])
        # Should not raise with ridge regularization
        result = squared_mahalanobis_dist(returns, cov, ridge_scale=1e-6)
        assert result >= 0.0

    def test_does_not_mutate_input(self):
        """Function should not mutate input covariance."""
        returns = np.array([1.0, 2.0])
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        cov_copy = cov.copy()
        _ = squared_mahalanobis_dist(returns, cov)
        np.testing.assert_array_equal(cov, cov_copy)

    def test_2d_returns_multiple_observations(self):
        """Test with 2D returns (multiple observations)."""
        returns = np.array([[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]])
        cov = np.eye(2)
        result = squared_mahalanobis_dist(returns, cov)
        # With identity covariance, d^2 = sum of squared returns per row
        expected = np.array([1**2 + 2**2, 3**2 + 4**2, 0.5**2 + 1.5**2])
        np.testing.assert_allclose(result, expected)
        assert result.shape == (3,)

    def test_2d_returns_single_observation(self):
        """Test with 2D returns (single observation, shape (1, n))."""
        returns = np.array([[1.0, 2.0, 3.0]])
        cov = np.eye(3)
        result = squared_mahalanobis_dist(returns, cov)
        expected = np.array([1**2 + 2**2 + 3**2])
        np.testing.assert_allclose(result, expected)
        assert result.shape == (1,)

    def test_1d_returns_scalar_output(self):
        """1D input should return a scalar float for backward compatibility."""
        returns = np.array([1.0, 2.0, 3.0])
        cov = np.eye(3)
        result = squared_mahalanobis_dist(returns, cov)
        assert isinstance(result, float)

    def test_2d_returns_array_output(self):
        """2D input should return an ndarray."""
        returns = np.array([[1.0, 2.0], [3.0, 4.0]])
        cov = np.eye(2)
        result = squared_mahalanobis_dist(returns, cov)
        assert isinstance(result, np.ndarray)

    def test_mean_subtraction(self):
        """Test mean parameter subtracts location from returns."""
        returns = np.array([3.0, 5.0])
        mean = np.array([1.0, 2.0])
        cov = np.eye(2)
        result = squared_mahalanobis_dist(returns, cov, mean=mean)
        # (r - mu) = [2.0, 3.0], d^2 = 4 + 9 = 13
        expected = (3.0 - 1.0) ** 2 + (5.0 - 2.0) ** 2
        assert np.isclose(result, expected)

    def test_mean_with_2d_returns(self):
        """Test mean parameter with matrix returns."""
        returns = np.array([[2.0, 4.0], [3.0, 5.0]])
        mean = np.array([1.0, 2.0])
        cov = np.eye(2)
        result = squared_mahalanobis_dist(returns, cov, mean=mean)
        # Row 0: (2-1)^2 + (4-2)^2 = 1 + 4 = 5
        # Row 1: (3-1)^2 + (5-2)^2 = 4 + 9 = 13
        expected = np.array([5.0, 13.0])
        np.testing.assert_allclose(result, expected)

    def test_mean_none_is_zero_centered(self):
        """mean=None should be equivalent to mean=zeros."""
        returns = np.array([1.0, 2.0])
        cov = np.eye(2)
        result_none = squared_mahalanobis_dist(returns, cov, mean=None)
        result_zero = squared_mahalanobis_dist(returns, cov, mean=np.zeros(2))
        assert np.isclose(result_none, result_zero)

    def test_incompatible_covariance_shape_raises(self):
        """Incompatible covariance shape should raise ValueError."""
        returns = np.array([[1.0, 2.0, 3.0]])
        cov = np.eye(2)  # Wrong size
        with pytest.raises(ValueError, match="cholesky shape"):
            squared_mahalanobis_dist(returns, cov)

    def test_incompatible_mean_shape_raises(self):
        """Incompatible mean shape should raise ValueError."""
        returns = np.array([1.0, 2.0])
        cov = np.eye(2)
        mean = np.array([1.0, 2.0, 3.0])  # Wrong size
        with pytest.raises(ValueError, match="mean must be 1D"):
            squared_mahalanobis_dist(returns, cov, mean=mean)

    def test_2d_mean_raises(self):
        """2D mean should raise ValueError."""
        returns = np.array([1.0, 2.0])
        cov = np.eye(2)
        mean = np.array([[1.0, 2.0]])  # 2D instead of 1D
        with pytest.raises(ValueError, match="mean must be 1D"):
            squared_mahalanobis_dist(returns, cov, mean=mean)


class TestCsPearsonCorrelation:
    """Tests for cs_pearson_correlation."""

    def test_perfect_correlation(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        assert_allclose(cs_pearson_correlation(a, b), 1.0)

    def test_perfect_negative_correlation(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([10.0, 8.0, 6.0, 4.0, 2.0])
        assert_allclose(cs_pearson_correlation(a, b), -1.0)

    def test_zero_correlation(self):
        a = np.array([1.0, -1.0, 1.0, -1.0])
        b = np.array([1.0, 1.0, -1.0, -1.0])
        assert_allclose(cs_pearson_correlation(a, b), 0.0, atol=1e-12)

    def test_matches_numpy_corrcoef(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal(100)
        b = rng.standard_normal(100)
        expected = np.corrcoef(a, b)[0, 1]
        assert_allclose(cs_pearson_correlation(a, b), expected)

    def test_equal_weights_matches_unweighted(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal(50)
        b = rng.standard_normal(50)
        w = np.ones(50) * 3.0
        assert_allclose(
            cs_pearson_correlation(a, b, weights=w),
            cs_pearson_correlation(a, b),
        )

    def test_weighted_shifts_result(self):
        a = np.array([1.0, 2.0, 3.0, 10.0])
        b = np.array([1.0, 2.0, 3.0, -5.0])
        corr_equal = cs_pearson_correlation(a, b)
        w_down_outlier = np.array([1.0, 1.0, 1.0, 0.01])
        corr_weighted = cs_pearson_correlation(a, b, weights=w_down_outlier)
        assert corr_weighted > corr_equal

    def test_nan_handling(self):
        a = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        b = np.array([2.0, np.nan, 6.0, 8.0, 10.0])
        result = cs_pearson_correlation(a, b)
        valid = np.array([True, False, False, True, True])
        expected = np.corrcoef(a[valid], b[valid])[0, 1]
        assert_allclose(result, expected)

    def test_min_count(self):
        a = np.array([1.0, 2.0])
        b = np.array([3.0, 4.0])
        assert np.isnan(cs_pearson_correlation(a, b, min_count=3))
        assert np.isfinite(cs_pearson_correlation(a, b, min_count=2))

    def test_constant_vector_returns_nan(self):
        a = np.array([5.0, 5.0, 5.0, 5.0])
        b = np.array([1.0, 2.0, 3.0, 4.0])
        assert np.isnan(cs_pearson_correlation(a, b))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="broadcastable"):
            cs_pearson_correlation(np.ones(3), np.ones(4))

    def test_2d_vectorized_over_factors(self):
        rng = np.random.default_rng(42)
        n_assets, n_factors = 50, 4
        a = rng.standard_normal((n_assets, n_factors))
        b = rng.standard_normal((n_assets, n_factors))
        result = cs_pearson_correlation(a, b, axis=0)
        assert result.shape == (n_factors,)
        for k in range(n_factors):
            expected = np.corrcoef(a[:, k], b[:, k])[0, 1]
            assert_allclose(result[k], expected, rtol=1e-10)

    def test_3d_vectorized_over_time_and_factors(self):
        rng = np.random.default_rng(42)
        n_time, n_assets, n_factors = 10, 50, 3
        a = rng.standard_normal((n_time, n_assets, n_factors))
        b = rng.standard_normal((n_time, n_assets, n_factors))
        result = cs_pearson_correlation(a, b, axis=1)
        assert result.shape == (n_time, n_factors)
        for t in range(n_time):
            for k in range(n_factors):
                expected = np.corrcoef(a[t, :, k], b[t, :, k])[0, 1]
                assert_allclose(result[t, k], expected, rtol=1e-10)

    def test_3d_with_weights(self):
        rng = np.random.default_rng(42)
        n_time, n_assets, n_factors = 5, 30, 2
        a = rng.standard_normal((n_time, n_assets, n_factors))
        b = rng.standard_normal((n_time, n_assets, n_factors))
        w = rng.uniform(0.1, 1.0, size=(n_time, n_assets))
        result = cs_pearson_correlation(a, b, weights=w, axis=1)
        assert result.shape == (n_time, n_factors)
        for val in result.ravel():
            assert -1.0 <= val <= 1.0 or np.isnan(val)

    def test_2d_axis1_with_1d_weights(self):
        a = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        b = np.array([[1.0, 4.0, 9.0], [9.0, 4.0, 1.0]])
        w = np.array([1.0, 2.0, 3.0])

        result = cs_pearson_correlation(a, b, weights=w, axis=1)

        expected = np.array(
            [
                cs_pearson_correlation(a[0], b[0], weights=w),
                cs_pearson_correlation(a[1], b[1], weights=w),
            ]
        )
        assert_allclose(result, expected)

    def test_scalar_output_for_1d(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        result = cs_pearson_correlation(a, b)
        assert isinstance(result, float)

    def test_nan_row_in_batch(self):
        a = np.array([[1.0, 2.0], [np.nan, np.nan], [3.0, 4.0]])
        b = np.array([[5.0, 6.0], [np.nan, np.nan], [7.0, 8.0]])
        result = cs_pearson_correlation(a, b, axis=0, min_count=3)
        assert result.shape == (2,)
        assert all(np.isnan(result))

    def test_2d_3d_fast_path_matches_1d_results(self):
        rng = np.random.default_rng(43)
        a = rng.normal(size=(7, 8))
        b = rng.normal(size=(7, 8, 4))
        weights = rng.random(size=(7, 8)) + 0.1
        a[rng.random(a.shape) < 0.1] = np.nan
        b[rng.random(b.shape) < 0.1] = np.nan

        result = cs_pearson_correlation(a, b, weights=weights, axis=1)
        expected = np.empty((a.shape[0], b.shape[2]))
        for t in range(a.shape[0]):
            for k in range(b.shape[2]):
                expected[t, k] = cs_pearson_correlation(
                    a[t], b[t, :, k], weights=weights[t]
                )

        assert_allclose(result, expected, equal_nan=True, atol=1e-12)

    def test_2d_3d_fast_path_is_stable_with_large_offsets(self):
        rng = np.random.default_rng(44)
        a = 1e12 + rng.normal(size=(3, 100))
        b = 1e12 + rng.normal(size=(3, 100, 2))
        weights = rng.random(size=(3, 100)) + 0.1

        result = cs_pearson_correlation(a, b, weights=weights, axis=1)
        expected = np.empty((a.shape[0], b.shape[2]))
        for t in range(a.shape[0]):
            for k in range(b.shape[2]):
                expected[t, k] = cs_pearson_correlation(
                    a[t], b[t, :, k], weights=weights[t]
                )

        assert np.nanmax(np.abs(result)) <= 1.0
        assert_allclose(result, expected, equal_nan=True, atol=1e-6)

    def test_2d_3d_fast_path_is_symmetric(self):
        rng = np.random.default_rng(45)
        a = rng.normal(size=(6, 9))
        b = rng.normal(size=(6, 9, 3))
        weights = rng.random(size=(6, 9)) + 0.1

        result = cs_pearson_correlation(a, b, weights=weights, axis=1)
        symmetric = cs_pearson_correlation(b, a, weights=weights, axis=1)

        assert_allclose(result, symmetric, equal_nan=True, atol=1e-12)

    def test_2d_3d_fast_path_accepts_1d_weights(self):
        rng = np.random.default_rng(46)
        a = rng.normal(size=(5, 7))
        b = rng.normal(size=(5, 7, 2))
        weights = rng.random(7) + 0.1

        result = cs_pearson_correlation(a, b, weights=weights, axis=1)
        expected = np.empty((a.shape[0], b.shape[2]))
        for t in range(a.shape[0]):
            for k in range(b.shape[2]):
                expected[t, k] = cs_pearson_correlation(
                    a[t], b[t, :, k], weights=weights
                )

        assert_allclose(result, expected, equal_nan=True, atol=1e-12)

    def test_3d_weights_use_generic_path(self):
        rng = np.random.default_rng(47)
        a_2d = rng.normal(size=(5, 7))
        a = np.broadcast_to(a_2d[:, :, np.newaxis], (5, 7, 3)).copy()
        b = rng.normal(size=(5, 7, 3))
        weights = rng.random(size=(5, 7, 3)) + 0.1

        result = cs_pearson_correlation(a, b, weights=weights, axis=1)
        expected = np.empty((a.shape[0], a.shape[2]))
        for t in range(a.shape[0]):
            for k in range(a.shape[2]):
                expected[t, k] = cs_pearson_correlation(
                    a[t, :, k], b[t, :, k], weights=weights[t, :, k]
                )

        assert_allclose(result, expected, equal_nan=True, atol=1e-12)

    def test_weighted_min_count_uses_positive_finite_weights(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([1.0, 2.0, 3.0, 4.0])
        weights = np.array([1.0, 1.0, 0.0, np.nan])

        assert np.isnan(cs_pearson_correlation(a, b, weights=weights, min_count=3))
        assert np.isfinite(cs_pearson_correlation(a, b, weights=weights, min_count=2))

    def test_negative_weights_raise(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, -1.0, 1.0])

        with pytest.raises(ValueError, match="non-negative"):
            cs_pearson_correlation(a, b, weights=weights)

    @pytest.mark.parametrize(
        "weights,error",
        [
            (np.array([1.0, -1.0, 1.0]), "non-negative"),
            (np.ones(2), "length must match"),
            (np.ones((2, 2)), "must have shape"),
        ],
    )
    def test_optimized_path_validates_weights(self, weights, error):
        a = np.ones((2, 3))
        b = np.ones((2, 3, 1))

        with pytest.raises(ValueError, match=error):
            cs_pearson_correlation(a, b, weights=weights, axis=1)

    def test_generic_path_validates_weight_length(self):
        with pytest.raises(ValueError, match="length must match"):
            cs_pearson_correlation(
                np.ones((2, 3)),
                np.ones((2, 3)),
                weights=np.ones(2),
                axis=1,
            )

    def test_invalid_axis_raises_index_error(self):
        with pytest.raises(IndexError, match="out of bounds"):
            cs_pearson_correlation(np.ones(3), np.ones(3), axis=1)


class TestCsRank:
    """Tests for cs_rank."""

    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.parametrize("value", [2.0, np.nan, np.inf, -np.inf])
    def test_scalar(self, value, axis):
        """Scalar inputs retain NumPy's one-element ranking behavior."""
        result = cs_rank(np.array(value), axis=axis)
        assert result.shape == (1,)
        assert result.dtype == np.float64
        assert_allclose(result, [1.0 if np.isfinite(value) else np.nan])

    @pytest.mark.parametrize("shape", [(0,), (0, 3), (2, 0)])
    def test_empty(self, shape):
        """Empty arrays preserve shape and still reject out-of-range axes."""
        a = np.empty(shape)
        for axis in range(-a.ndim, a.ndim):
            result = cs_rank(a, axis=axis)
            assert result.shape == shape
            assert result.dtype == np.float64
        with pytest.raises(IndexError, match="out of bounds"):
            cs_rank(a, axis=a.ndim)

    @pytest.mark.parametrize(
        "ndim, axis", [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (3, -1)]
    )
    def test_ties_and_nonfinite_values(self, ndim, axis):
        """Finite ties share midranks independently along the selected axis."""
        values = [4.0, 1.0, 1.0, np.nan, np.inf, -np.inf, 3.0, 4.0]
        expected = [4.5, 1.5, 1.5, np.nan, np.nan, np.nan, 3.0, 4.5]
        shape = (2,) * (ndim - 1) + (len(values),)
        a = np.moveaxis(np.broadcast_to(values, shape), -1, axis)
        expected = np.moveaxis(np.broadcast_to(expected, shape), -1, axis)

        assert_allclose(cs_rank(a, axis=axis), expected, equal_nan=True)

    def test_all_ties(self):
        """A constant finite cross-section receives its shared central rank."""
        assert_allclose(cs_rank(np.array([2.0, np.nan, 2.0, 2.0])), [2, np.nan, 2, 2])

    def test_basic_1d(self):
        a = np.array([30.0, 10.0, 20.0])
        expected = np.array([3.0, 1.0, 2.0])
        assert_allclose(cs_rank(a), expected)

    def test_nan_excluded(self):
        a = np.array([30.0, np.nan, 10.0])
        result = cs_rank(a)
        assert np.isnan(result[1])
        assert_allclose(result[0], 2.0)
        assert_allclose(result[2], 1.0)

    def test_2d_axis0(self):
        a = np.array([[3.0, 1.0], [1.0, 3.0], [2.0, 2.0]])
        result = cs_rank(a, axis=0)
        assert result.shape == (3, 2)
        assert_allclose(result[:, 0], [3.0, 1.0, 2.0])
        assert_allclose(result[:, 1], [1.0, 3.0, 2.0])

    def test_2d_axis1(self):
        a = np.array([[30.0, 10.0, 20.0], [1.0, 3.0, 2.0]])
        result = cs_rank(a, axis=1)
        assert result.shape == (2, 3)
        assert_allclose(result[0], [3.0, 1.0, 2.0])
        assert_allclose(result[1], [1.0, 3.0, 2.0])

    def test_3d(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal((5, 10, 3))
        result = cs_rank(a, axis=1)
        assert result.shape == (5, 10, 3)
        assert np.all(np.isfinite(result))

    def test_preserves_shape(self):
        a = np.ones((2, 3, 4))
        assert cs_rank(a, axis=1).shape == (2, 3, 4)

    def test_all_nan_row(self):
        a = np.array([np.nan, np.nan, np.nan])
        result = cs_rank(a)
        assert all(np.isnan(result))


class TestCsSpearmanCorrelation:
    """Tests for cs_spearman_correlation."""

    @pytest.mark.parametrize("axis", [1, -1])
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize("min_count", [3, 4])
    def test_broadcast_inputs_of_different_dimensions(self, axis, missing, min_count):
        """Broadcast ranks use each pair's finite observations and sample count."""
        a = np.array([1.0, 1.0, 2.0, 3.0])
        b = np.array([[1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
        if missing:
            b[1, 1] = np.nan
        before_a, before_b = a.copy(), b.copy()
        a.setflags(write=False)
        b.setflags(write=False)

        # Midranks give 5/6 and 3/sqrt(10); removing the second asset leaves
        # identical ranks [1, 2, 3] in the second pair, with only three samples.
        second = 1.0 if missing else 3.0 / np.sqrt(10.0)
        if missing and min_count == 4:
            second = np.nan
        assert_allclose(
            cs_spearman_correlation(a, b, axis=axis, min_count=min_count),
            [5.0 / 6.0, second],
        )
        np.testing.assert_array_equal(a, before_a)
        np.testing.assert_array_equal(b, before_b)

    def test_broadcast_constant_along_rank_axis(self):
        """A repeated scalar stays constant across the broadcast ranking axis."""
        a = np.ones((2, 1))
        b = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
        assert_allclose(cs_spearman_correlation(a, b, axis=1), [np.nan, np.nan])

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_ties_with_pairwise_mask_and_broadcasting(self, axis):
        """Joint masking precedes midranking across broadcast factor axes."""
        a = np.tile([1.0, 1.0, 2.0, 3.0, np.inf, 0.0], (2, 1))[:, :, None]
        b = np.array([1.0, 2.0, 2.0, 4.0, 9.0, np.nan])
        b = np.broadcast_to(np.stack([b, -b], axis=-1), (2, 6, 2))
        # The retained ranks are [1.5, 1.5, 3, 4] and [1, 2.5, 2.5, 4].
        expected = np.tile([5.0 / 6.0, -5.0 / 6.0], (2, 1))

        assert_allclose(
            cs_spearman_correlation(
                np.moveaxis(a, 1, axis), np.moveaxis(b, 1, axis), axis=axis
            ),
            expected,
        )

    def test_all_ties(self):
        """Constant ranks have undefined correlation rather than positional order."""
        assert np.isnan(
            cs_spearman_correlation(np.ones(4), np.array([1.0, 2.0, 3.0, 4.0]))
        )

    def test_matches_scipy_spearmanr_1d(self):
        from scipy.stats import spearmanr

        rng = np.random.default_rng(42)
        a = rng.standard_normal(100)
        b = rng.standard_normal(100)
        expected = spearmanr(a, b).statistic
        assert_allclose(cs_spearman_correlation(a, b), expected, rtol=1e-10)

    def test_perfect_monotonic(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        assert_allclose(cs_spearman_correlation(a, b), 1.0)

    def test_perfect_negative_monotonic(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([50.0, 40.0, 30.0, 20.0, 10.0])
        assert_allclose(cs_spearman_correlation(a, b), -1.0)

    def test_2d_vectorized(self):
        from scipy.stats import spearmanr

        rng = np.random.default_rng(42)
        n_assets, n_factors = 50, 3
        a = rng.standard_normal((n_assets, n_factors))
        b = rng.standard_normal((n_assets, n_factors))
        result = cs_spearman_correlation(a, b, axis=0)
        assert result.shape == (n_factors,)
        for k in range(n_factors):
            expected = spearmanr(a[:, k], b[:, k]).statistic
            assert_allclose(result[k], expected, rtol=1e-10)

    def test_3d_vectorized(self):
        from scipy.stats import spearmanr

        rng = np.random.default_rng(42)
        n_time, n_assets, n_factors = 5, 30, 2
        a = rng.standard_normal((n_time, n_assets, n_factors))
        b = rng.standard_normal((n_time, n_assets, n_factors))
        result = cs_spearman_correlation(a, b, axis=1)
        assert result.shape == (n_time, n_factors)
        for t in range(n_time):
            for k in range(n_factors):
                expected = spearmanr(a[t, :, k], b[t, :, k]).statistic
                assert_allclose(result[t, k], expected, rtol=1e-10)

    def test_scalar_output_for_1d(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        result = cs_spearman_correlation(a, b)
        assert isinstance(result, float)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="broadcastable"):
            cs_spearman_correlation(np.ones(3), np.ones(4))

    def test_pairwise_nan_matches_spearmanr(self):
        from scipy.stats import spearmanr

        a = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        b = np.array([5.0, np.nan, 3.0, 2.0, 1.0])

        valid = np.isfinite(a) & np.isfinite(b)
        expected = spearmanr(a[valid], b[valid]).statistic

        assert_allclose(cs_spearman_correlation(a, b), expected)


class TestForwardMeanReturn:
    def test_rejects_non_matrix_input(self):
        with pytest.raises(ValueError, match="must be 2D"):
            _forward_mean_return(np.ones(3))

    def test_empty_input_preserves_number_of_assets(self):
        result = _forward_mean_return(np.empty((0, 2)))

        assert result.shape == (0, 2)
        assert result.dtype == np.float64


class TestMarketReturns:
    def test_rejects_non_matrix_returns(self):
        with pytest.raises(ValueError, match="asset_returns must be a 2D"):
            _market_returns(np.ones(2), np.ones(2))

    def test_rejects_mismatched_estimation_mask(self):
        with pytest.raises(
            ValueError, match="estimation_mask must have the same shape"
        ):
            _market_returns(
                np.ones((2, 2)),
                np.ones((2, 2)),
                estimation_mask=np.ones((2, 1), dtype=bool),
            )
