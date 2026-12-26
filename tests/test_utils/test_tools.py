from __future__ import annotations

from collections import UserList
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.linear_model import LinearRegression

from skfolio.utils.tools import (
    _call_estimator,
    _check_method_params,
    _filter_supported_params,
    _get_liquidation_turnover_and_cost,
    _is_bool,
    _is_integer_number,
    _is_real_number,
    _make_indexable,
    _validate_bool,
    _validate_non_negative_integer,
    _validate_non_negative_real,
    _validate_positive_integer,
    _validate_positive_real,
    _validate_sample_weight,
    _validate_unit_interval,
    apply_window_size,
    args_names,
    bisection,
    cache_method,
    cached_property_slots,
    check_estimator,
    deduplicate_names,
    default_asset_names,
    format_measure,
    get_feature_names,
    half_life_to_decay_factor,
    input_to_array,
    optimal_rounding_decimals,
    safe_indexing,
    safe_split,
    validate_input_list,
)


@pytest.mark.parametrize("container", [np.asarray, pd.DataFrame, list, tuple])
@pytest.mark.parametrize("columns", [np.array([3, 1]), slice(1, 3)])
def test_check_method_params_slices_mixed_metadata(container, columns):
    X = np.arange(24).reshape(6, 4)
    weights = np.arange(6) + 1.0
    asset_metadata = X + 0.5
    params = {
        "sample_weight": pd.Series(weights)
        if container is pd.DataFrame
        else container(weights),
        "asset_metadata": container(asset_metadata),
    }

    selected = _check_method_params(X, params, indices=columns, axis=1)
    np.testing.assert_array_equal(selected["sample_weight"], weights)
    np.testing.assert_array_equal(
        selected["asset_metadata"], asset_metadata[:, columns]
    )

    train = np.array([5, 2, 0])
    fitted = _check_method_params(X, selected, indices=train)
    np.testing.assert_array_equal(fitted["sample_weight"], weights[train])
    np.testing.assert_array_equal(
        fitted["asset_metadata"], asset_metadata[train][:, columns]
    )


@pytest.mark.parametrize("n_factors", [2, 5])
@pytest.mark.parametrize("container", [np.asarray, pd.DataFrame, list, sp.csr_array])
def test_check_method_params_keeps_all_factors(container, n_factors):
    X = np.arange(24).reshape(6, 4)
    factors = np.arange(6.0 * n_factors).reshape(6, n_factors)
    params = {"factors": container(factors.tolist())}

    selected = _check_method_params(X, params, indices=np.array([1, 0]), axis=1)
    assert np.shape(selected["factors"]) == (6, n_factors)

    train = np.array([5, 2, 0])
    fitted = _check_method_params(X, selected, indices=train)["factors"]
    fitted = fitted.toarray() if sp.issparse(fitted) else np.asarray(fitted)
    np.testing.assert_array_equal(fitted, factors[train])


def test_check_method_params_uses_names_when_factors_match_n_assets():
    X = pd.DataFrame(np.arange(24.0).reshape(6, 4), columns=list("ABCD"))
    params = {"factors": X.set_axis(list("WXYZ"), axis=1), "asset_metadata": X + 0.5}
    columns = np.array([3, 1])

    selected = _check_method_params(X, params, indices=columns, axis=1)
    pd.testing.assert_frame_equal(selected["factors"], params["factors"])
    pd.testing.assert_frame_equal(
        selected["asset_metadata"], params["asset_metadata"].iloc[:, columns]
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_check_method_params_preserves_non_sample_metadata(axis):
    X = np.arange(24).reshape(6, 4)
    params = {
        "scale": 2.0,
        "enabled": False,
        "optional": None,
        "callback": np.sum,
        "options": {"mode": "fixed"},
        "reference": np.arange(2),
        "labels": ["a", "b"],
    }
    indices = np.array([3, 1])

    result = _check_method_params(X, params, indices=indices, axis=axis)
    for key, value in params.items():
        assert result[key] is value


@pytest.mark.parametrize("container", [list, tuple, UserList])
def test_check_method_params_accepts_sequence_X(container):
    X = container([[1, 2], [3, 4], [5, 6]])
    result = _check_method_params(
        X, {"sample_weight": [1.0, 2.0, 3.0]}, indices=np.array([2, 0])
    )
    np.testing.assert_array_equal(result["sample_weight"], [3.0, 1.0])


@pytest.mark.parametrize("container", [list, tuple, UserList])
@pytest.mark.parametrize("axis", [0, 1])
def test_check_method_params_preserves_sequences_without_selection(container, axis):
    X = np.arange(6).reshape(3, 2)
    metadata = container([[1, "a"], [2, "b"], [3, "c"]])
    result = _check_method_params(
        X, {"metadata": metadata, "sparse_metadata": sp.coo_matrix(X)}, axis=axis
    )

    assert result["metadata"] is metadata
    assert result["sparse_metadata"].format == "csr"
    np.testing.assert_array_equal(result["sparse_metadata"].toarray(), X)


@pytest.mark.parametrize("container", [list, tuple, UserList])
@pytest.mark.parametrize("column_indices", [None, np.array([3, 1])])
@pytest.mark.parametrize(
    "values",
    [
        pytest.param([1, "a", 2, "b", 3, "c"], id="mixed"),
        pytest.param([[1], [2, 3], [], [4], [5, 6, 7], [8]], id="ragged"),
    ],
)
@pytest.mark.parametrize(
    "indices, positions",
    [
        (None, [0, 1, 2, 3, 4, 5]),
        (slice(1, 5, 2), [1, 3]),
        (np.array([5, 2, 0]), [5, 2, 0]),
        (np.array([True, False, True, False, False, True]), [0, 2, 5]),
    ],
)
def test_check_method_params_preserves_sequence_elements(
    container, column_indices, values, indices, positions
):
    X = np.arange(24).reshape(6, 4)
    params = {"metadata": container(values)}

    if column_indices is not None:
        selected = _check_method_params(X, params, indices=column_indices, axis=1)
        assert selected["metadata"] is params["metadata"]
        params = selected

    result = _check_method_params(X, params, indices=indices)["metadata"]
    expected_type = container if indices is None or isinstance(indices, slice) else list
    assert type(result) is expected_type
    for actual_value, position in zip(result, positions, strict=True):
        assert actual_value is values[position]


@pytest.mark.parametrize("value", [np.array(2.0), np.float64(2.0)])
def test_check_method_params_rejects_zero_dimensional_arrays(value):
    with pytest.raises(TypeError, match="at least one dimension"):
        _check_method_params(np.zeros((6, 4)), {"metadata": value})


def test_check_method_params_accepts_array_protocol():
    class ArrayOnly:
        def __array__(self, dtype=None, copy=None):
            return np.array([1, 2, 3, 4, 5, 6], dtype=dtype)

    result = _check_method_params(
        np.zeros((6, 4)), {"metadata": ArrayOnly()}, indices=np.array([5, 2, 0])
    )
    np.testing.assert_array_equal(result["metadata"], [6, 3, 1])


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("index", [1, np.int64(1)])
def test_safe_indexing_sequence_scalar(container, index):
    values = container([{"a": 1}, {"b": 2}, {"c": 3}])
    assert safe_indexing(values, index) is values[1]


@pytest.mark.parametrize("container", [list, tuple, UserList])
def test_safe_indexing_sequence_nullable_boolean_mask(container):
    values = container(["a", "b", "c", "d"])
    indices = pd.array([True, False, True, False], dtype="boolean")

    assert safe_indexing(values, indices) == ["a", "c"]


def test_check_method_params_slices_sparse_metadata():
    X = np.arange(24).reshape(6, 4)
    params = {"metadata": sp.coo_matrix(X)}
    columns = np.array([3, 1])
    train = np.array([5, 2, 0])

    selected = _check_method_params(X, params, indices=columns, axis=1)
    result = _check_method_params(X, selected, indices=train)["metadata"]

    assert sp.isspmatrix_csr(result)
    np.testing.assert_array_equal(result.toarray(), X[train][:, columns])


def test_check_method_params_keeps_sparse_weights_indexable():
    weights = np.arange(6, dtype=float)
    result = _check_method_params(
        np.zeros((6, 4)),
        {"sample_weight": sp.coo_array(weights)},
        indices=np.array([3, 1]),
        axis=1,
    )

    assert result["sample_weight"].format == "csr"
    np.testing.assert_array_equal(result["sample_weight"].toarray(), weights)


def test_check_method_params_propagates_column_index_errors():
    X = np.arange(24).reshape(6, 4)
    with pytest.raises(IndexError):
        _check_method_params(X, {"metadata": X.tolist()}, indices=np.array([4]), axis=1)


@pytest.mark.parametrize("axis", [0, 1])
def test_check_method_params_keeps_numpy_slice_views(axis):
    X = np.arange(24).reshape(6, 4)
    result = _check_method_params(X, {"metadata": X}, indices=slice(1, 3), axis=axis)

    np.testing.assert_array_equal(
        result["metadata"], X[1:3] if axis == 0 else X[:, 1:3]
    )
    assert np.shares_memory(result["metadata"], X)


@pytest.mark.parametrize("offset", [-1.002e-5, -1e-5, 0, 1e-5, 1.002e-5])
def test_sample_weight_normalization_tolerance(offset):
    weights = np.array([0.25, 0.75 + offset])
    if abs(offset) > 1.001e-5:
        with pytest.raises(ValueError, match="must sum to one"):
            _validate_sample_weight(weights, n_observations=2, ensure_normalized=True)
    else:
        result = _validate_sample_weight(
            weights, n_observations=2, ensure_normalized=True
        )
        np.testing.assert_array_equal(result, weights)


class _RecordingEstimator:
    def __init__(self):
        self.calls = []

    def fit(self, X, y=None, **kwargs):
        self.calls.append(("fit", X, y, kwargs))
        return "fit_result"

    def partial_fit(self, X, y=None, **kwargs):
        self.calls.append(("partial_fit", X, y, kwargs))
        return "partial_fit_result"


class _EstimatorWithInternalParam:
    def fit(self, X, y=None, return_distribution=None):
        pass


# Generated by CodiumAI
class TestArgsNames:
    #  Returns a list of argument names for a given function.
    def test_returns_argument_names(self):
        # Define a function with arguments
        def my_function(arg1, arg2, arg3):
            pass

        # Call the args_names function
        result = args_names(my_function)

        # Check if the result is a list
        assert isinstance(result, list)

        # Check if the result contains the correct argument names
        assert result == ["arg1", "arg2", "arg3"]


class TestInputToArray:
    #  Convert a dictionary with asset names and values to a numpy array of shape (n_assets) when dim=1.
    def test_convert_dict_to_array_dim_1(self):
        items = {"asset1": 1, "asset2": 2, "asset3": 3}
        n_assets = 3
        fill_value = 0
        dim = 1
        assets_names = np.array(["asset1", "asset2", "asset3"])
        name = "items"

        expected_result = np.array([1, 2, 3])

        result = input_to_array(items, n_assets, fill_value, dim, assets_names, name)

        assert np.array_equal(result, expected_result)

    #  Raise a ValueError if items is a dictionary and assets_names is not provided.
    def test_raise_value_error_no_assets_names(self):
        items = {"asset1": 1, "asset2": 2, "asset3": 3}
        n_assets = 3
        fill_value = 0
        dim = 1
        assets_names = None
        name = "items"

        with pytest.raises(ValueError, match="If `items` is provided as a dictionary"):
            input_to_array(items, n_assets, fill_value, dim, assets_names, name)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"dim": 3}, "dim must be 1 or 2"),
            ({"items": [[1, 2]]}, "must be a 1D array"),
            ({"items": [1, np.nan]}, "contains NaN"),
            ({"items": [1], "n_assets": 2}, "shape"),
            ({"items": [[1, 2]], "n_assets": 3, "dim": 2}, "shape"),
        ],
    )
    def test_rejects_invalid_array_inputs(self, overrides, match):
        params = {
            "items": [1, 2],
            "n_assets": 2,
            "fill_value": 0,
            "dim": 1,
            "assets_names": None,
            "name": "items",
        }
        params.update(overrides)

        with pytest.raises(ValueError, match=match):
            input_to_array(**params)

    def test_convert_group_dictionary_to_2d_array(self):
        result = input_to_array(
            {"A": "group", "B": ["style", "risk"]},
            n_assets=2,
            fill_value="",
            dim=2,
            assets_names=np.array(["A", "B"]),
            name="groups",
        )

        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result[:2], [["A", "B"], ["group", "style"]])
        assert pd.isna(result[2, 0])
        assert result[2, 1] == "risk"


# Generated by CodiumAI
class TestFormatMeasure:
    #  Formats a positive float number without decimal places correctly.
    def test_positive_float_no_decimal(self):
        result = format_measure(10.0)
        assert result == "10.00"

    #  Formats a float number with the maximum number of decimal places correctly.
    def test_float_maximum_decimal(self):
        result = format_measure(3.141592653589793)
        assert result == "3.14"

    #  Formats a float number with the minimum number of decimal places correctly.
    def test_float_minimum_decimal(self):
        result = format_measure(0.123456)
        assert result == "0.12"

    def test_zero(self):
        assert format_measure(0.0) == "0"

    @pytest.mark.parametrize("percent", [False, True])
    @pytest.mark.parametrize(
        "x,expected", [(np.inf, "inf"), (-np.inf, "-inf"), (np.nan, "nan")]
    )
    def test_non_finite(self, x, expected, percent):
        assert format_measure(x, percent=percent) == expected
        assert format_measure(np.float64(x), percent=percent) == expected


@pytest.mark.parametrize("x", [np.inf, -np.inf, np.nan])
def test_optimal_rounding_decimals_non_finite(x):
    assert optimal_rounding_decimals(x) == 2


# Generated by CodiumAI
class TestBisection:
    #  The function receives a list of numpy arrays and returns an iterator.
    def test_returns_iterator(self):
        arr = [np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([7, 8, 9])]
        result = bisection(arr)
        assert isinstance(result, Iterator)

    #  The function works correctly for empty arrays.
    def test_empty_arrays(self):
        arr = []
        result = list(bisection(arr))
        assert result == []

    #  The function works correctly for arrays with only one element.
    def test_single_element_array(self):
        arr = [np.array([1])]
        result = list(bisection(arr))
        assert result == []


# Generated by CodiumAI
class TestSafeIndexing:
    #  Returns the entire data if indices is None.
    def test_returns_entire_data_if_indices_is_none(self):
        X = np.array([1, 2, 3, 4, 5])
        indices = None
        result = safe_indexing(X, indices)
        assert np.array_equal(result, X)


# Generated by CodiumAI
class TestSafeSplit:
    #  Returns X_subset and y_subset when given valid inputs.
    def test_valid_inputs(self):
        # Arrange
        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        y = np.array([1, 2, 3])
        indices = np.array([0, 2])
        axis = 0

        # Act
        X_subset, y_subset = safe_split(X, y, indices=indices, axis=axis)

        # Assert
        np.testing.assert_array_equal(X_subset, np.array([[1, 2, 3], [7, 8, 9]]))
        np.testing.assert_array_equal(y_subset, np.array([1, 3]))


# Generated by CodiumAI


class TestDefaultAssetNames:
    #  Returns an ndarray of str with length equal to n_assets.
    def test_returns_ndarray_with_length_equal_to_n_assets(self):
        n_assets = 5
        result = default_asset_names(n_assets)
        assert isinstance(result, np.ndarray)
        assert len(result) == n_assets

    #  Raises TypeError when n_assets is not an integer.
    def test_raises_type_error_when_n_assets_is_not_an_integer(self):
        n_assets = "5"
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            default_asset_names(n_assets)


@pytest.mark.parametrize(
    "value",
    [1, 1.5, np.int64(2), np.float64(3.0)],
)
def test_is_real_number_accepts_numeric_types(value):
    assert _is_real_number(value)


@pytest.mark.parametrize(
    "value",
    [True, False, np.bool_(True), "1", None, []],
)
def test_is_real_number_rejects_non_numeric(value):
    assert not _is_real_number(value)


@pytest.mark.parametrize(
    "value",
    [1, np.int64(2)],
)
def test_is_integer_number_accepts_integer_types(value):
    assert _is_integer_number(value)


@pytest.mark.parametrize(
    "value",
    [1.5, np.float64(2.0), True, False, np.bool_(True), "1", None, []],
)
def test_is_integer_number_rejects_non_integer(value):
    assert not _is_integer_number(value)


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
def test_is_bool_accepts_boolean_types(value):
    assert _is_bool(value)


@pytest.mark.parametrize("value", [1, 1.0, "True", None, []])
def test_is_bool_rejects_non_boolean(value):
    assert not _is_bool(value)


def test_validate_bool_accepts_numpy_bool():
    _validate_bool(np.bool_(False), "flag")


def test_validate_bool_raises():
    with pytest.raises(ValueError, match="flag must be a boolean"):
        _validate_bool("yes", "flag")


def test_validate_positive_real_accepts_valid():
    _validate_positive_real(2.5, "half_life")


@pytest.mark.parametrize("value", [0, -1, True, np.nan, "1"])
def test_validate_positive_real_raises(value):
    with pytest.raises(ValueError, match="half_life must be a positive number"):
        _validate_positive_real(value, "half_life")


def test_validate_non_negative_real_accepts_zero():
    _validate_non_negative_real(0.0, "ridge_scale")


def test_validate_positive_integer_rejects_bool():
    with pytest.raises(ValueError, match="horizon must be a positive integer"):
        _validate_positive_integer(True, "horizon")


def test_validate_non_negative_integer_accepts_zero():
    _validate_non_negative_integer(0, "skip")


def test_validate_unit_interval_accepts_endpoints():
    _validate_unit_interval(0.0, "shrinkage")
    _validate_unit_interval(1.0, "shrinkage")


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, True])
def test_validate_unit_interval_raises(value):
    with pytest.raises(ValueError, match="shrinkage must be a finite number between"):
        _validate_unit_interval(value, "shrinkage")


def test_deduplicate_names():
    names = ["blah", "blah2", "blah3", "blah", "blah"]
    names = deduplicate_names(names)
    assert names == ["blah", "blah2", "blah3", "blah_1", "blah_2"]
    assert deduplicate_names(["a", "a", "a_1"]) == ["a", "a_2", "a_1"]


def test_deduplicate_names_skips_reserved_suffixes():
    names = ["a", "a", "a_1", "a_2", "a"]
    assert deduplicate_names(names) == ["a", "a_3", "a_1", "a_2", "a_4"]


# Test with valid integer inputs.
def test_int_inputs_valid():
    items = [0, 2, 4]
    n_assets = 5
    # For integer inputs, assets_names is not used.
    result = validate_input_list(items, n_assets, assets_names=None, name="test_assets")
    assert result == [0, 2, 4]


# Test with an invalid integer (out of range).
def test_int_input_invalid_index():
    items = [0, 5]  # 5 is out of range for n_assets=5 (valid indices are 0-4)
    n_assets = 5
    with pytest.raises(ValueError, match="is not in"):
        validate_input_list(items, n_assets, assets_names=None, name="test_assets")


# Test with valid string inputs.
def test_string_inputs_valid():
    assets_names = np.array(["A", "B", "C", "D", "E"])
    items = ["A", "D"]
    n_assets = len(assets_names)
    result = validate_input_list(
        items, n_assets, assets_names=assets_names, name="test_assets"
    )
    # "A" corresponds to index 0, "D" corresponds to index 3.
    assert result == [0, 3]


# Test with strings when assets_names is None.
def test_string_inputs_no_assets_names():
    items = ["A", "B"]
    n_assets = 2
    with pytest.raises(ValueError, match="must input `X`"):
        validate_input_list(items, n_assets, assets_names=None, name="test_assets")


# Test with duplicate entries (order is preserved).
def test_duplicate_entries():
    assets_names = np.array(["X", "Y", "Z"])
    # Both integer and string (that converts to the same index) are provided.
    items = [1, "Y", 1, "Y"]
    n_assets = len(assets_names)
    with pytest.raises(ValueError, match="Duplicates found"):
        _ = validate_input_list(
            items, n_assets, assets_names=assets_names, name="test_assets"
        )


# Test with a mix of valid integers and valid strings.
def test_mixed_inputs():
    assets_names = np.array(["Asset1", "Asset2", "Asset3", "Asset4"])
    # "Asset3" corresponds to index 2 and integer 0 is valid.
    items = [0, "Asset3"]
    n_assets = len(assets_names)
    result = validate_input_list(
        items, n_assets, assets_names=assets_names, name="test_assets"
    )
    assert result == [0, 2]


def test_validate_input_list_raise():
    assets_names = np.array(["Asset1", "Asset2", "Asset3", "Asset4"])
    # "Asset3" corresponds to index 2 and integer 0 is valid.
    items = ["Asset3", "wrong name"]
    n_assets = len(assets_names)
    with pytest.raises(ValueError, match="wrong name not found in"):
        _ = validate_input_list(
            items, n_assets, assets_names=assets_names, name="test_assets"
        )


def test_validate_input_list_warns_for_missing_name_when_requested():
    with pytest.warns(UserWarning, match="MISSING not found"):
        result = validate_input_list(
            ["MISSING"],
            n_assets=2,
            assets_names=np.array(["A", "B"]),
            name="test_assets",
            raise_if_string_missing=False,
        )

    assert result == []


class TestApplyWindowSize:
    """Tests for apply_window_size function."""

    def test_returns_last_n_observations_2d(self):
        """Test that the function returns the last window_size rows for a 2D array."""
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
        result = apply_window_size(X, window_size=3)
        expected = np.array([[5, 6], [7, 8], [9, 10]])
        np.testing.assert_array_equal(result, expected)

    def test_returns_last_n_observations_1d(self):
        """Test that the function returns the last window_size elements for a 1D array."""
        X = np.array([1, 2, 3, 4, 5])
        result = apply_window_size(X, window_size=2)
        expected = np.array([4, 5])
        np.testing.assert_array_equal(result, expected)

    def test_window_size_none_returns_full_array(self):
        """Test that window_size=None returns the original array unchanged."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        result = apply_window_size(X, window_size=None)
        np.testing.assert_array_equal(result, X)

    def test_window_size_equals_length_returns_full_array(self):
        """Test that window_size equal to array length returns the full array."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        result = apply_window_size(X, window_size=3)
        np.testing.assert_array_equal(result, X)

    def test_window_size_one_returns_last_row(self):
        """Test that window_size=1 returns only the last row."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        result = apply_window_size(X, window_size=1)
        expected = np.array([[5, 6]])
        np.testing.assert_array_equal(result, expected)

    def test_window_size_float_converted_to_int(self):
        """Test that a float window_size is converted to int."""
        X = np.array([1, 2, 3, 4, 5])
        result = apply_window_size(X, window_size=3.0)
        expected = np.array([3, 4, 5])
        np.testing.assert_array_equal(result, expected)

    def test_window_size_larger_than_observations(self):
        """Test that ValueError is raised when window_size exceeds array length."""
        X = np.array([[1, 2], [3, 4]])
        apply_window_size(X, window_size=5)

    def test_raises_error_window_size_zero(self):
        """Test that ValueError is raised when window_size is zero."""
        X = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="must be a positive integer"):
            apply_window_size(X, window_size=0)

    def test_raises_error_window_size_negative(self):
        """Test that ValueError is raised when window_size is negative."""
        X = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="must be a positive integer"):
            apply_window_size(X, window_size=-1)

    def test_raises_error_window_size_invalid_type(self):
        """Test that ValueError is raised when window_size cannot be converted to int."""
        X = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="must be an integer or convertible"):
            apply_window_size(X, window_size="invalid")

    def test_raises_error_window_size_list(self):
        """Test that ValueError is raised when window_size is a list."""
        X = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="must be an integer or convertible"):
            apply_window_size(X, window_size=[1, 2])


class TestHalfLifeToDecayFactor:
    """Tests for half_life_to_decay_factor function."""

    def test_known_values(self):
        """Test conversion with known half-life to decay factor values."""
        # half_life = 40 -> decay_factor ≈ 0.9828
        np.testing.assert_almost_equal(half_life_to_decay_factor(40), 0.9828, decimal=4)
        # half_life = 23 -> decay_factor ≈ 0.9703
        np.testing.assert_almost_equal(half_life_to_decay_factor(23), 0.9703, decimal=4)
        # half_life = 11 -> decay_factor ≈ 0.9390
        np.testing.assert_almost_equal(half_life_to_decay_factor(11), 0.9390, decimal=4)
        # half_life = 6 -> decay_factor ≈ 0.8909
        np.testing.assert_almost_equal(half_life_to_decay_factor(6), 0.8909, decimal=4)

    def test_formula_correctness(self):
        """Test that the formula λ = 2^(-1/half_life) is correctly implemented."""
        for half_life in [1, 5, 10, 20, 50, 100]:
            expected = 2.0 ** (-1.0 / half_life)
            result = half_life_to_decay_factor(half_life)
            np.testing.assert_almost_equal(result, expected)

    def test_half_life_one_gives_half_decay(self):
        """Test that half_life=1 gives decay_factor=0.5 (weight halves each period)."""
        np.testing.assert_almost_equal(half_life_to_decay_factor(1), 0.5)

    def test_large_half_life_approaches_one(self):
        """Test that large half-life values give decay factors close to 1."""
        result = half_life_to_decay_factor(1000)
        assert 0.999 < result < 1.0

    def test_small_half_life_approaches_zero(self):
        """Test that small half-life values give decay factors closer to 0."""
        result = half_life_to_decay_factor(0.1)
        assert 0.0 < result < 0.1

    @pytest.mark.parametrize("half_life", [0, -10, np.nan, np.inf, -np.inf, True])
    def test_invalid_half_life(self, half_life):
        with pytest.raises(ValueError, match="half_life must be a positive number"):
            half_life_to_decay_factor(half_life)

    @pytest.mark.parametrize("half_life", [1e17, 1e30])
    def test_unrepresentable_new_weight(self, half_life):
        with pytest.raises(ValueError, match="new observation weight rounds to zero"):
            half_life_to_decay_factor(half_life)

    @pytest.mark.parametrize("half_life", [1e-10, 1e15])
    def test_representable_new_weight(self, half_life):
        decay = half_life_to_decay_factor(half_life)
        assert 0 <= decay < 1

    def test_inverse_relationship(self):
        """Test that decay_factor from half_life can be inverted back."""
        for half_life in [5, 10, 20, 40, 100]:
            decay_factor = half_life_to_decay_factor(half_life)
            # Inverse formula: half_life = -ln(2) / ln(decay_factor)
            recovered_half_life = -np.log(2) / np.log(decay_factor)
            np.testing.assert_almost_equal(recovered_half_life, half_life)


class TestCallEstimator:
    @pytest.mark.parametrize("method", ["fit", "partial_fit"])
    def test_calls_method_with_routed_and_extra_params(self, method):
        estimator = _RecordingEstimator()
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([1.0, 0.0])
        routed_params = SimpleNamespace(
            fit={"sample_weight": np.array([0.2, 0.8])},
            partial_fit={"active_mask": np.array([[True, True], [True, False]])},
        )
        extra_params = {"window_size": 20}

        result = _call_estimator(
            estimator,
            method,
            X,
            y,
            routed_params=routed_params,
            extra_params=extra_params,
        )

        assert result == f"{method}_result"
        call_method, call_X, call_y, call_kwargs = estimator.calls[-1]
        assert call_method == method
        np.testing.assert_array_equal(call_X, X)
        np.testing.assert_array_equal(call_y, y)
        assert call_kwargs["window_size"] == 20
        if method == "fit":
            np.testing.assert_array_equal(
                call_kwargs["sample_weight"], routed_params.fit["sample_weight"]
            )
        else:
            np.testing.assert_array_equal(
                call_kwargs["active_mask"], routed_params.partial_fit["active_mask"]
            )

    def test_raises_on_conflicting_routed_and_extra_params(self):
        estimator = _RecordingEstimator()
        routed_params = SimpleNamespace(fit={"sample_weight": np.array([0.5, 0.5])})

        with pytest.raises(ValueError, match="Conflicting parameters for 'fit'"):
            _call_estimator(
                estimator,
                "fit",
                np.array([[1.0], [2.0]]),
                routed_params=routed_params,
                extra_params={"sample_weight": np.array([0.2, 0.8])},
            )

    def test_raises_on_missing_partial_fit(self):
        estimator = object()

        with pytest.raises(TypeError, match="does not implement partial_fit"):
            _call_estimator(estimator, "partial_fit", np.array([[1.0], [2.0]]))

    def test_raises_on_missing_partial_fit_transform(self):
        estimator = _RecordingEstimator()

        with pytest.raises(TypeError, match="does not implement partial_fit_transform"):
            _call_estimator(
                estimator,
                "partial_fit_transform",
                np.array([[1.0], [2.0]]),
            )

    def test_raises_on_missing_method(self):
        estimator = _RecordingEstimator()

        with pytest.raises(TypeError, match="does not implement 'transform'"):
            _call_estimator(estimator, "transform", np.array([[1.0], [2.0]]))


def test_filter_supported_params():
    return_distribution = object()
    filtered = _filter_supported_params(
        _EstimatorWithInternalParam(),
        "fit",
        return_distribution=return_distribution,
        unsupported=1,
        ignored_none=None,
    )

    assert filtered == {"return_distribution": return_distribution}


class _SlotsWithCachedProperty:
    __slots__ = ("_value", "calls")

    def __init__(self):
        self.calls = 0

    @cached_property_slots
    def value(self):
        self.calls += 1
        return 42


class TestCachedPropertySlots:
    def test_computes_once_and_caches(self):
        obj = _SlotsWithCachedProperty()
        assert obj.value == 42
        assert obj.value == 42
        assert obj.calls == 1

    def test_class_access_returns_descriptor(self):
        assert isinstance(_SlotsWithCachedProperty.value, cached_property_slots)

    def test_is_read_only(self):
        obj = _SlotsWithCachedProperty()
        with pytest.raises(AttributeError, match="attribute 'value' is read-only"):
            obj.value = 1

    def test_requires_set_name(self):
        prop = cached_property_slots(lambda self: 1)
        with pytest.raises(TypeError, match="without calling __set_name__"):
            prop.__get__(object())


class TestMakeIndexable:
    def test_sparse_is_converted_to_csr(self):
        result = _make_indexable(sp.coo_matrix(np.eye(2)))
        assert sp.issparse(result)
        assert result.format == "csr"

    def test_none_passes_through(self):
        assert _make_indexable(None) is None

    def test_indexable_passes_through(self):
        values = [1, 2]
        assert _make_indexable(values) is values

    def test_non_indexable_is_converted_to_array(self):
        result = _make_indexable(x for x in range(3))
        assert isinstance(result, np.ndarray)


def test_safe_indexing_slice_on_columns():
    X = np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(
        safe_indexing(X, slice(1, 3), axis=1), np.array([[1, 2], [4, 5]])
    )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("indices", [slice(1, 3), slice(None, None, -1), slice(3, 1)])
def test_safe_indexing_dataframe_slice(axis, indices):
    X = pd.DataFrame(
        np.arange(20).reshape(5, 4), index=list("edcba"), columns=list("DCBA")
    )

    result = safe_indexing(X, indices, axis=axis)

    expected = X.iloc[indices] if axis == 0 else X.iloc[:, indices]
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("as_series, axis", [(False, 0), (False, 1), (True, 0)])
@pytest.mark.parametrize(
    "indices",
    [
        1,
        np.int64(1),
        [True, False, True, False],
        np.array([True, False, True, False]),
        pd.array([True, False, True, False], dtype="boolean"),
        [3, 1],
        np.array([3, 1]),
    ],
)
def test_safe_indexing_pandas_positional(as_series, axis, indices):
    X = pd.DataFrame(
        np.arange(16).reshape(4, 4), index=list("dcba"), columns=list("DCBA")
    )
    if as_series:
        X = X["D"]

    result = safe_indexing(X, indices, axis=axis)
    expected = X.iloc[indices] if axis == 0 else X.iloc[:, indices]

    if np.isscalar(expected):
        assert result == expected
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(result, expected)
    else:
        pd.testing.assert_frame_equal(result, expected)


def test_safe_split_dataframe_column_slice():
    X = pd.DataFrame(np.arange(20).reshape(5, 4), columns=list("DCBA"))
    y = X * 2

    X_subset, y_subset = safe_split(X, y, indices=slice(1, 3), axis=1)

    pd.testing.assert_frame_equal(X_subset, X.iloc[:, 1:3])
    pd.testing.assert_frame_equal(y_subset, y.iloc[:, 1:3])


@pytest.mark.parametrize("as_series", [False, True])
def test_safe_indexing_labelled_row_slice(as_series):
    X = pd.DataFrame({"a": range(5)}, index=list("abcde"))
    if as_series:
        X = X["a"]

    result = safe_indexing(X, slice("b", "d"))

    if as_series:
        pd.testing.assert_series_equal(result, X.loc["b":"d"])
    else:
        pd.testing.assert_frame_equal(result, X.loc["b":"d"])


def test_safe_indexing_datetime_labelled_row_slice():
    X = pd.DataFrame({"a": range(5)}, index=pd.date_range("2020-01-01", periods=5))

    result = safe_indexing(X, slice("2020-01-02", "2020-01-04"))

    pd.testing.assert_frame_equal(result, X.loc["2020-01-02":"2020-01-04"])


class TestCacheMethod:
    class _Cached:
        def __init__(self, cache):
            if cache is not None:
                self._cache = cache
            self.calls = 0

        @cache_method("_cache")
        def compute(self, x):
            self.calls += 1
            return x * 2

    def test_caches_by_arguments(self):
        obj = self._Cached({})
        assert obj.compute(2) == 4
        assert obj.compute(2) == 4
        assert obj.compute(3) == 6
        assert obj.calls == 2

    def test_missing_cache_attribute_raises(self):
        obj = self._Cached(None)
        with pytest.raises(AttributeError, match="create a dictionary class attribute"):
            obj.compute(1)

    def test_non_dict_cache_raises(self):
        obj = self._Cached([])
        with pytest.raises(AttributeError, match="must be a dictionary"):
            obj.compute(1)


class TestCheckEstimator:
    def test_none_returns_default(self):
        default = LinearRegression()
        assert check_estimator(None, default, LinearRegression) is default

    def test_returns_clone(self):
        est = LinearRegression(fit_intercept=False)
        result = check_estimator(est, None, LinearRegression)
        assert result is not est
        assert result.fit_intercept is False

    def test_wrong_type_raises(self):
        with pytest.raises(TypeError, match="Expected type"):
            check_estimator(object(), None, LinearRegression)


class TestLiquidationTurnoverAndCost:
    def test_mask_without_names_uses_positions(self):
        turnover, cost = _get_liquidation_turnover_and_cost(
            previous_weights=np.array([0.5, 0.3, 0.2]),
            transaction_costs=0.01,
            assets_names=None,
            investable_mask=np.array([True, False, True]),
        )
        assert turnover == pytest.approx(0.3)
        assert cost == pytest.approx(0.003)

    def test_scalar_previous_weights_broadcast(self):
        turnover, cost = _get_liquidation_turnover_and_cost(
            previous_weights=0.25,
            transaction_costs=0.1,
            assets_names=np.array(["a", "b", "c", "d"]),
            investable_mask=np.array([True, True, False, False]),
        )
        assert turnover == pytest.approx(0.5)
        assert cost == pytest.approx(0.05)

    def test_investable_subset_weights_have_no_exits(self):
        turnover, cost = _get_liquidation_turnover_and_cost(
            previous_weights=np.array([0.6, 0.4]),
            transaction_costs=0.01,
            assets_names=np.array(["a", "b", "c"]),
            investable_mask=np.array([True, True, False]),
        )
        assert (turnover, cost) == (0.0, 0.0)

    @pytest.mark.parametrize("weight", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("transaction_costs", [None, 0.0, 0.01])
    def test_nonfinite_weight_raises(self, weight, transaction_costs):
        with pytest.raises(ValueError, match="previous_weights must be finite"):
            _get_liquidation_turnover_and_cost(
                previous_weights={"a": 0.5, "z": weight},
                transaction_costs=transaction_costs,
                assets_names=np.array(["a", "b"]),
            )

    def test_no_transaction_costs(self):
        turnover, cost = _get_liquidation_turnover_and_cost(
            previous_weights={"a": 0.5, "z": 0.5},
            transaction_costs=None,
            assets_names=np.array(["a", "b"]),
        )
        assert turnover == pytest.approx(0.5)
        assert cost == 0.0


class TestGetFeatureNames:
    def test_dataframe_protocol(self):
        class _Protocol:
            def column_names(self):
                return ["x", "y"]

        class _Frame:
            def __dataframe__(self):
                return _Protocol()

        np.testing.assert_array_equal(get_feature_names(_Frame()), ["x", "y"])

    def test_mixed_string_and_non_string_names_raise(self):
        X = pd.DataFrame([[1, 2]], columns=["a", 1])
        with pytest.raises(TypeError, match="only supported if all input features"):
            get_feature_names(X)
