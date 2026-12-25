"""Unit tests for AssetPanel, AssetPanelView, and field classes."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.utils import _safe_indexing

from skfolio.containers import (
    MISSING_CATEGORY_CODE,
    AssetPanel,
    AssetPanelView,
    Field2D,
    Field3D,
    FieldCategorical,
    InactivePolicy,
    concat,
)
from skfolio.containers._asset_panel._utils import (
    _compose_observation_selectors,
    _fill_2d,
    _format_observation_range,
)
from skfolio.containers._utils import (
    _normalize_positional_selector,
    _try_as_contiguous_slice,
)

N_OBS = 20
N_ASSETS = 4
OBSERVATIONS = np.arange(N_OBS)
ASSETS = np.array(["AAPL", "MSFT", "GOOG", "AMZN"])


def _conform_to_universe(fields, active_mask):
    if active_mask is None:
        return fields

    out = ~active_mask
    result = {}
    for name, field in fields.items():
        if isinstance(field, FieldCategorical):
            result[name] = field.copy(deep=True)
            if field.inactive_policy == InactivePolicy.MISSING:
                result[name].values[out] = MISSING_CATEGORY_CODE
            elif field.inactive_policy == InactivePolicy.IGNORE:
                pass
            continue

        if isinstance(field, Field3D):
            values = field.values.copy()
            if field.inactive_policy == InactivePolicy.ZERO:
                values[out, :] = 0
            elif field.inactive_policy == InactivePolicy.MISSING and np.issubdtype(
                values.dtype, np.floating
            ):
                values[out, :] = np.nan
            result[name] = field.with_values(values)
            continue

        if isinstance(field, Field2D):
            values = field.values.copy()
            if field.inactive_policy == InactivePolicy.ZERO:
                values[out] = 0
            elif field.inactive_policy == InactivePolicy.MISSING and np.issubdtype(
                values.dtype, np.floating
            ):
                values[out] = np.nan
            result[name] = field.with_values(values)
            continue

        values = np.asarray(field).copy()
        if np.issubdtype(values.dtype, np.floating):
            if values.ndim == 3:
                values[out, :] = np.nan
            else:
                values[out] = np.nan
        result[name] = values
    return result


def _make_panel(**overrides) -> AssetPanel:
    defaults = {
        "fields": {
            "x": np.arange(N_OBS * N_ASSETS, dtype=float).reshape(N_OBS, N_ASSETS)
        },
        "observations": OBSERVATIONS.copy(),
        "assets": ASSETS.copy(),
    }
    defaults.update(overrides)
    defaults["asset_names"] = defaults.pop("assets")
    defaults["fields"] = _conform_to_universe(
        defaults["fields"],
        defaults.get("active_mask"),
    )
    return AssetPanel(**defaults)


def _make_full_panel(*, observations=None) -> AssetPanel:
    rng = np.random.default_rng(42)
    active_mask = np.ones((N_OBS, N_ASSETS), dtype=np.bool_)
    active_mask[:2, :3] = False

    estimation_mask = np.ones((N_OBS, N_ASSETS), dtype=np.bool_)
    estimation_mask[-2:, :3] = False

    fields = {
        "momentum": rng.standard_normal((N_OBS, N_ASSETS)),
        "sector": FieldCategorical(
            rng.integers(0, 3, size=(N_OBS, N_ASSETS), dtype=np.int32),
            levels=np.array(["Tech", "Health", "Finance"], dtype=object),
        ),
        "exposures": Field3D(
            rng.standard_normal((N_OBS, N_ASSETS, 3)),
            third_axis_name="factor",
            third_axis_labels=np.array(["mkt", "size", "value"], dtype=object),
            third_axis_groups=np.array(["market", "style", "style"], dtype=object),
        ),
    }

    return AssetPanel(
        fields=_conform_to_universe(fields, active_mask),
        observations=OBSERVATIONS.copy() if observations is None else observations,
        asset_names=ASSETS.copy(),
        active_mask=active_mask,
        estimation_mask=estimation_mask,
    )


def _assert_panels_equal(left: AssetPanel, right: AssetPanel) -> None:
    assert left.n_observations == right.n_observations
    assert left.n_assets == right.n_assets
    assert left.n_fields == right.n_fields
    np.testing.assert_array_equal(left.observations, right.observations)
    np.testing.assert_array_equal(left.asset_names, right.asset_names)
    np.testing.assert_array_equal(left.active_mask, right.active_mask)
    np.testing.assert_array_equal(left.estimation_mask, right.estimation_mask)

    assert list(left.fields) == list(right.fields)
    for name, right_field in right.fields.items():
        left_field = left.fields[name]
        assert type(left_field) is type(right_field)
        assert left_field.inactive_policy == right_field.inactive_policy
        np.testing.assert_array_equal(left_field.values, right_field.values)
        assert left_field.values.dtype == right_field.values.dtype

        if isinstance(right_field, FieldCategorical):
            np.testing.assert_array_equal(left_field.levels, right_field.levels)
            assert left_field.levels.dtype == right_field.levels.dtype

        if isinstance(right_field, Field3D):
            assert left_field.third_axis_name == right_field.third_axis_name
            np.testing.assert_array_equal(
                left_field.third_axis_labels,
                right_field.third_axis_labels,
            )
            if right_field.third_axis_groups is None:
                assert left_field.third_axis_groups is None
            else:
                np.testing.assert_array_equal(
                    left_field.third_axis_groups,
                    right_field.third_axis_groups,
                )


class TestFields:
    def test_inactive_policy_defaults_to_missing(self):
        field = Field2D(np.ones((2, 3)))

        assert field.inactive_policy == InactivePolicy.MISSING

    def test_inactive_policy_must_use_enum(self):
        with pytest.raises(TypeError, match="InactivePolicy"):
            Field2D(np.ones((2, 3)), inactive_policy="missing")

    def test_field_2d_rejects_wrong_ndim(self):
        with pytest.raises(ValueError, match="2D"):
            Field2D(np.ones((2, 3, 4)))

    def test_fields_require_at_least_two_dimensions(self):
        with pytest.raises(ValueError, match="at least two dimensions"):
            Field2D(np.ones(2))

    def test_field_properties_for_integer_values(self):
        field = Field2D(np.ones((2, 3), dtype=np.int64))

        assert field.shape == (2, 3)
        assert field.dtype == np.dtype(np.int64)
        assert field.ndim == 2
        assert field.n_observations == 2
        assert field.n_assets == 3
        assert not field.is_categorical
        assert not field.is_3d
        np.testing.assert_array_equal(field.missing_mask, np.zeros((2, 3), dtype=bool))

    def test_field_2d_rejects_object_dtype(self):
        with pytest.raises(ValueError, match="dtype=object"):
            Field2D(np.array([["a", "b"]], dtype=object))

    def test_categorical_decodes_codes_and_missing_values(self):
        field = FieldCategorical(
            np.array([[0, 1, MISSING_CATEGORY_CODE]], dtype=np.int32),
            levels=["Tech", "Health"],
        )

        decoded = field.decode()

        np.testing.assert_array_equal(decoded, [["Tech", "Health", "MISSING"]])
        np.testing.assert_array_equal(field.missing_mask, [[False, False, True]])
        assert isinstance(field, FieldCategorical)

    def test_categorical_validates_codes(self):
        with pytest.raises(ValueError, match="out of bounds"):
            FieldCategorical(np.array([[2]], dtype=np.int32), levels=["A", "B"])

        with pytest.raises(ValueError, match="integer dtype"):
            FieldCategorical(np.array([[0.0]]), levels=["A"])

        with pytest.raises(ValueError, match=">= -1"):
            FieldCategorical(np.array([[-2]], dtype=np.int32), levels=["A"])

    def test_categorical_levels_must_be_one_dimensional(self):
        with pytest.raises(ValueError, match="levels must be a 1D"):
            FieldCategorical(
                np.array([[0]], dtype=np.int32),
                levels=np.array([["A"]]),
            )

    def test_categorical_requires_unique_levels(self):
        with pytest.raises(ValueError, match="unique"):
            FieldCategorical(np.array([[0, 1]], dtype=np.int32), levels=["A", "A"])

    def test_categorical_rejects_zero_inactive_policy(self):
        with pytest.raises(ValueError, match="ZERO"):
            FieldCategorical(
                np.array([[0, 1]], dtype=np.int32),
                levels=["A", "B"],
                inactive_policy=InactivePolicy.ZERO,
            )

    def test_categorical_decode_always_preserves_missing_codes(self):
        field = FieldCategorical(
            np.array([[0, MISSING_CATEGORY_CODE]], dtype=np.int32),
            levels=["A", "B"],
        )

        decoded = field.decode()

        np.testing.assert_array_equal(decoded, [["A", "MISSING"]])

    @pytest.mark.parametrize("missing_label", [None, MISSING_CATEGORY_CODE])
    def test_categorical_decode_distinguishes_missing_from_string_labels(
        self, missing_label
    ):
        field = FieldCategorical(
            np.array([[0, 1, MISSING_CATEGORY_CODE]]), levels=["None", "-1"]
        )

        decoded = field.decode(missing_label=missing_label)

        assert decoded.dtype == object
        assert decoded.tolist() == [["None", "-1", missing_label]]

    def test_categorical_decode_numeric_levels(self):
        field = FieldCategorical(np.array([[0, MISSING_CATEGORY_CODE]]), levels=[42])

        np.testing.assert_array_equal(field.decode(missing_label="?"), [["42", "?"]])
        assert field.decode(missing_label=None).tolist() == [[42, None]]

    def test_categorical_decode_unsigned_codes(self):
        field = FieldCategorical(np.array([[1, 0]], dtype=np.uint64), levels=["A", "B"])

        np.testing.assert_array_equal(field.decode(), [["B", "A"]])

    def test_categorical_decode_empty_levels(self):
        field = FieldCategorical(np.full((1, 2), MISSING_CATEGORY_CODE), levels=[])

        assert field.decode(missing_label=None).tolist() == [[None, None]]

    def test_categorical_decode_out_of_bounds_preserves_codes(self):
        field = FieldCategorical(np.array([[0, 1, 0]]), levels=["A", "B"])
        field.values[0, :2] = [-2, 2]

        assert field.decode(missing_label=None).tolist() == [[None, None, "A"]]
        np.testing.assert_array_equal(field.values, [[-2, 2, 0]])

    def test_categorical_decode_empty_array_preserves_shape(self):
        field = FieldCategorical(
            np.empty((0, 2), dtype=np.int32),
            levels=["A", "B"],
        )

        decoded = field.decode()

        assert decoded.shape == (0, 2)

    def test_field_3d_metadata_and_with_values(self):
        field = Field3D(
            np.ones((2, 3, 2)),
            third_axis_name="factor",
            third_axis_labels=["mkt", "size"],
            third_axis_groups=["market", "style"],
        )

        new_field = field.with_values(np.zeros((2, 3, 2)))

        assert isinstance(new_field, Field3D)
        assert new_field.third_axis_name == "factor"
        np.testing.assert_array_equal(new_field.third_axis_labels, ["mkt", "size"])
        np.testing.assert_array_equal(new_field.third_axis_groups, ["market", "style"])
        np.testing.assert_array_equal(new_field.values, 0.0)

    def test_object_metadata_labels_are_converted_to_strings(self):
        categorical = FieldCategorical(
            np.array([[0, 1]], dtype=np.int32),
            levels=np.array(["Tech", "Health"], dtype=object),
        )
        field_3d = Field3D(
            np.ones((1, 2, 2)),
            third_axis_name="factor",
            third_axis_labels=np.array(["mkt", "size"], dtype=object),
            third_axis_groups=np.array(["market", "style"], dtype=object),
        )

        assert categorical.levels.dtype != object
        assert field_3d.third_axis_labels.dtype != object
        assert field_3d.third_axis_groups.dtype != object

    def test_field_3d_validates_third_axis_metadata(self):
        with pytest.raises(ValueError, match="third_axis_labels"):
            Field3D(
                np.ones((2, 3, 2)),
                third_axis_name="factor",
                third_axis_labels=["mkt"],
            )

        with pytest.raises(ValueError, match="third_axis_groups"):
            Field3D(
                np.ones((2, 3, 2)),
                third_axis_name="factor",
                third_axis_labels=["mkt", "size"],
                third_axis_groups=["style"],
            )

        with pytest.raises(ValueError, match="non-empty string"):
            Field3D(
                np.ones((2, 3, 2)),
                third_axis_name="",
                third_axis_labels=["mkt", "size"],
            )

        with pytest.raises(ValueError, match="unique"):
            Field3D(
                np.ones((2, 3, 2)),
                third_axis_name="factor",
                third_axis_labels=["mkt", "mkt"],
            )

    @pytest.mark.parametrize(
        "overrides,error",
        [
            ({"values": np.ones((1, 1))}, "must be 3D"),
            ({"values": np.full((1, 1, 1), "value", dtype=object)}, "dtype=object"),
            ({"third_axis_labels": [["value"]]}, "labels must be a 1D"),
            ({"third_axis_groups": [["group"]]}, "groups must be a 1D"),
        ],
    )
    def test_field_3d_rejects_invalid_values_and_metadata(self, overrides, error):
        parameters = {
            "values": np.ones((1, 1, 1)),
            "third_axis_name": "factor",
            "third_axis_labels": ["value"],
        }
        parameters.update(overrides)

        with pytest.raises(ValueError, match=error):
            Field3D(**parameters)


class TestPanelConstruction:
    @pytest.mark.parametrize(
        "asset_names",
        [
            [101, 102],
            np.array([101, 102], dtype=object),
            [101, "B"],
            ["A", None],
            ["A", np.nan],
            pd.Index(["A", pd.NA], dtype="string"),
        ],
    )
    @pytest.mark.parametrize("validate_on_init", [False, True])
    def test_invalid_asset_names(self, asset_names, validate_on_init):
        with pytest.raises(ValueError, match="assets must contain only strings"):
            AssetPanel(
                fields={"x": np.ones((2, 2))},
                observations=np.arange(2),
                asset_names=asset_names,
                _validate_on_init=validate_on_init,
            )

    @pytest.mark.parametrize(
        "asset_names",
        [
            ["00101", "101"],
            np.array(["00101", "101"]),
            np.array(["00101", "101"], dtype=object),
            pd.Index(["00101", "101"], dtype="string"),
            np.array([np.str_("00101"), np.str_("101")], dtype=object),
        ],
    )
    def test_string_asset_names_preserve_identifiers(self, asset_names):
        panel = AssetPanel(
            fields={"x": np.ones((2, 2))},
            observations=np.arange(2),
            asset_names=asset_names,
        )
        np.testing.assert_array_equal(panel.asset_names, ["00101", "101"])
        assert panel.asset_names.dtype.kind == "U"

    def test_integer_object_observations_are_converted(self):
        observations = np.array([1, np.int64(2)], dtype=object)

        panel = AssetPanel(
            fields={"x": np.ones((2, 1))},
            observations=observations,
            asset_names=["A"],
        )

        assert panel.observations.dtype != object
        np.testing.assert_array_equal(panel.observations, [1, 2])

    @pytest.mark.parametrize(
        "observations",
        [
            np.array([1.0, np.nan]),
            np.array(["2024-01-01", "NaT"], dtype="datetime64[D]"),
            np.array([2**63, 2**63 + 1], dtype=np.uint64),
            np.array(["first", "second"]),
        ],
    )
    def test_observation_uniqueness(self, observations):
        panel = AssetPanel(
            fields={"x": np.ones((2, 1))},
            observations=observations,
            asset_names=["A"],
        )
        np.testing.assert_array_equal(panel.observations, observations)
        with pytest.raises(ValueError, match="observations must be unique"):
            AssetPanel(
                fields={"x": np.ones((2, 1))},
                observations=observations[[1, 1]],
                asset_names=["A"],
            )

    def test_custom_object_observations_are_rejected(self):
        with pytest.raises(ValueError, match="object dtype must contain"):
            AssetPanel(
                fields={"x": np.ones((2, 1))},
                observations=np.array([object(), object()], dtype=object),
                asset_names=["A"],
            )

    def test_basic_construction_coerces_raw_arrays_to_field_2d(self):
        panel = _make_panel()

        assert panel.n_observations == N_OBS
        assert panel.n_assets == N_ASSETS
        assert panel.n_fields == 1
        assert isinstance(panel.fields["x"], Field2D)
        assert panel.shape == (N_OBS,)
        assert panel.ndim == 1

    def test_object_axis_labels_are_converted_to_strings(self):
        panel = AssetPanel(
            fields={"x": np.ones((2, 2))},
            observations=np.array(["t0", "t1"], dtype=object),
            asset_names=np.array(["A", "B"], dtype=object),
        )

        assert panel.observations.dtype != object
        assert panel.asset_names.dtype != object
        np.testing.assert_array_equal(panel.observations, ["t0", "t1"])
        np.testing.assert_array_equal(panel.asset_names, ["A", "B"])

    def test_numpy_observation_dtype_is_preserved(self):
        observations = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")

        panel = AssetPanel(
            fields={"x": np.ones((2, 2))},
            observations=observations,
            asset_names=np.array(["A", "B"]),
        )

        assert panel.observations.dtype == observations.dtype
        np.testing.assert_array_equal(panel.observations, observations)

    def test_python_date_observations_are_converted_to_numpy_datetime(self):
        panel = AssetPanel(
            fields={"x": np.ones((2, 2))},
            observations=[date(2024, 1, 1), date(2024, 1, 2)],
            asset_names=np.array(["A", "B"]),
        )

        assert np.issubdtype(panel.observations.dtype, np.datetime64)
        np.testing.assert_array_equal(
            panel.observations,
            np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"),
        )

    def test_mixed_object_observations_raise(self):
        with pytest.raises(ValueError, match="object dtype"):
            AssetPanel(
                fields={"x": np.ones((2, 2))},
                observations=np.array([date(2024, 1, 1), "2024-01-02"], dtype=object),
                asset_names=np.array(["A", "B"]),
            )

    def test_duplicate_observations_and_assets_raise(self):
        with pytest.raises(ValueError, match="observations must be unique"):
            AssetPanel(
                fields={"x": np.ones((2, 2))},
                observations=np.array(["t0", "t0"]),
                asset_names=np.array(["A", "B"]),
            )

        with pytest.raises(ValueError, match="assets must be unique"):
            AssetPanel(
                fields={"x": np.ones((2, 2))},
                observations=np.array(["t0", "t1"]),
                asset_names=np.array(["A", "A"]),
            )

    def test_typed_fields_keep_metadata(self):
        panel = _make_full_panel()

        assert isinstance(panel.fields["sector"], FieldCategorical)
        assert isinstance(panel.fields["exposures"], Field3D)
        np.testing.assert_array_equal(
            panel.fields["sector"].levels,
            ["Tech", "Health", "Finance"],
        )
        assert panel.fields["exposures"].third_axis_name == "factor"

    def test_default_masks_are_all_true_and_read_only(self):
        panel = _make_panel()

        assert panel.active_mask.all()
        assert panel.estimation_mask.all()
        assert not panel.active_mask.flags.writeable
        assert not panel.estimation_mask.flags.writeable

    def test_custom_active_mask_is_preserved(self):
        active_mask = np.ones((N_OBS, N_ASSETS), dtype=np.bool_)
        active_mask[:, 0] = False

        panel = _make_panel(active_mask=active_mask)

        assert not panel.active_mask[:, 0].any()
        assert panel.active_mask[:, 1:].all()

    def test_repr_includes_panel_shape(self):
        panel = _make_panel()

        result = repr(panel)

        assert "AssetPanel" in result
        assert f"n_observations={N_OBS}" in result
        assert f"n_assets={N_ASSETS}" in result

    def test_estimation_mask_is_enforced_as_subset_of_active_mask(self):
        active_mask = np.ones((3, 2), dtype=np.bool_)
        active_mask[0, 0] = False
        estimation_mask = np.ones((3, 2), dtype=np.bool_)

        panel = _make_panel(
            fields={"x": np.ones((3, 2))},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
            estimation_mask=estimation_mask,
        )

        assert not panel.estimation_mask[0, 0]
        assert panel.estimation_mask[0, 1]

    def test_estimation_mask_empty_after_active_intersection_raises(self):
        active_mask = np.array([[False, True], [True, True], [True, True]])
        estimation_mask = np.array([[True, False], [True, True], [True, True]])

        with pytest.raises(ValueError, match="after intersection with `active_mask`"):
            _make_panel(
                fields={"x": np.ones((3, 2))},
                observations=np.arange(3),
                assets=np.array(["A", "B"]),
                active_mask=active_mask,
                estimation_mask=estimation_mask,
            )

    def test_empty_fields_raise(self):
        with pytest.raises(ValueError, match="fields"):
            AssetPanel(
                fields={}, observations=np.arange(2), asset_names=np.array(["A"])
            )

    def test_axis_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="observations"):
            AssetPanel(
                fields={"x": np.ones((3, 2))},
                observations=np.arange(4),
                asset_names=np.array(["A", "B"]),
            )

        with pytest.raises(ValueError, match="assets"):
            AssetPanel(
                fields={"x": np.ones((3, 2))},
                observations=np.arange(3),
                asset_names=np.array(["A"]),
            )

    def test_mask_shape_and_dtype_mismatch_raise(self):
        with pytest.raises(ValueError, match="active_mask"):
            AssetPanel(
                fields={"x": np.ones((3, 2))},
                observations=np.arange(3),
                asset_names=np.array(["A", "B"]),
                active_mask=np.ones((3, 3), dtype=np.bool_),
            )

        with pytest.raises(ValueError, match="estimation_mask"):
            AssetPanel(
                fields={"x": np.ones((3, 2))},
                observations=np.arange(3),
                asset_names=np.array(["A", "B"]),
                estimation_mask=np.ones((3, 2), dtype=int),
            )

    def test_empty_mask_rows_raise_at_construction(self):
        active_mask = np.ones((3, 2), dtype=np.bool_)
        active_mask[1, :] = False
        estimation_mask = np.ones((3, 2), dtype=np.bool_)
        estimation_mask[1, :] = False

        with pytest.raises(ValueError, match="active_mask"):
            AssetPanel(
                fields={
                    "x": _conform_to_universe({"x": np.ones((3, 2))}, active_mask)["x"]
                },
                observations=np.arange(3),
                asset_names=np.array(["A", "B"]),
                active_mask=active_mask,
            )

        with pytest.raises(ValueError, match="estimation_mask"):
            AssetPanel(
                fields={"x": np.ones((3, 2))},
                observations=np.arange(3),
                asset_names=np.array(["A", "B"]),
                estimation_mask=estimation_mask,
            )

    def test_field_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape"):
            AssetPanel(
                fields={"x": np.ones((3, 2)), "y": np.ones((3, 3))},
                observations=np.arange(3),
                asset_names=np.array(["A", "B"]),
            )

    @pytest.mark.parametrize(
        "name,match",
        [
            ("", "must be a non-empty string"),
            ("has space", "contains invalid characters"),
            ("path/sep", "contains invalid characters"),
            ("back\\slash", "contains invalid characters"),
            ("1starts_with_num", "contains invalid characters"),
            ("CON", "conflicts with Windows reserved name"),
            ("x" * 201, "Field name too long"),
        ],
    )
    def test_invalid_field_names_raise_at_construction(self, name, match):
        with pytest.raises(ValueError, match=match):
            AssetPanel(
                fields={name: np.ones((3, 2))},
                observations=np.arange(3),
                asset_names=np.array(["A", "B"]),
            )

    def test_float_values_outside_active_universe_raise(self):
        active_mask = np.array([[False, True], [True, True]])

        with pytest.raises(ValueError, match="finite value"):
            AssetPanel(
                fields={"x": np.array([[1.0, 2.0], [3.0, 4.0]])},
                observations=np.arange(2),
                asset_names=np.array(["A", "B"]),
                active_mask=active_mask,
            )

    def test_nan_values_outside_active_universe_are_accepted(self):
        active_mask = np.array([[False, True], [True, True]])

        panel = AssetPanel(
            fields={"x": np.array([[np.nan, 2.0], [3.0, 4.0]])},
            observations=np.arange(2),
            asset_names=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        assert np.isnan(panel["x"][0, 0])

    def test_zero_policy_accepts_zero_values_outside_active_universe(self):
        active_mask = np.array([[False, True], [True, True]])

        panel = AssetPanel(
            fields={
                "weights": Field2D(
                    np.array([[0.0, 2.0], [3.0, 4.0]]),
                    inactive_policy=InactivePolicy.ZERO,
                )
            },
            observations=np.arange(2),
            asset_names=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        assert panel.fields["weights"].inactive_policy == InactivePolicy.ZERO
        assert panel["weights"][0, 0] == 0.0

    def test_zero_policy_rejects_non_zero_values_outside_active_universe(self):
        active_mask = np.array([[False, True], [True, True]])

        with pytest.raises(ValueError, match="non-zero"):
            AssetPanel(
                fields={
                    "weights": Field2D(
                        np.array([[1.0, 2.0], [3.0, 4.0]]),
                        inactive_policy=InactivePolicy.ZERO,
                    )
                },
                observations=np.arange(2),
                asset_names=np.array(["A", "B"]),
                active_mask=active_mask,
            )

    def test_ignore_policy_skips_inactive_value_validation(self):
        active_mask = np.array([[False, True], [True, True]])

        panel = AssetPanel(
            fields={
                "raw": Field2D(
                    np.array([[1.0, 2.0], [3.0, 4.0]]),
                    inactive_policy=InactivePolicy.IGNORE,
                )
            },
            observations=np.arange(2),
            asset_names=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        assert panel["raw"][0, 0] == 1.0

    def test_3d_zero_policy_accepts_zero_values_outside_active_universe(self):
        active_mask = np.array([[False, True], [True, True]])
        values = np.ones((2, 2, 2))
        values[0, 0, :] = 0.0

        panel = AssetPanel(
            fields={
                "weights": Field3D(
                    values,
                    third_axis_name="factor",
                    third_axis_labels=["a", "b"],
                    inactive_policy=InactivePolicy.ZERO,
                )
            },
            observations=np.arange(2),
            asset_names=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        np.testing.assert_array_equal(panel["weights"][0, 0, :], 0.0)

    def test_categorical_missing_codes_outside_active_universe_are_accepted(self):
        active_mask = np.array([[False, True], [True, True]])

        panel = AssetPanel(
            fields={
                "sector": FieldCategorical(
                    np.array([[MISSING_CATEGORY_CODE, 1], [1, 0]], dtype=np.int32),
                    levels=["A", "B"],
                ),
            },
            observations=np.arange(2),
            asset_names=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        assert panel["sector"][0, 0] == MISSING_CATEGORY_CODE

    def test_categorical_values_outside_active_universe_raise_by_default(self):
        active_mask = np.array([[False, True], [True, True]])

        with pytest.raises(ValueError, match="non-missing code"):
            AssetPanel(
                fields={
                    "sector": FieldCategorical(
                        np.array([[0, 1], [1, 0]], dtype=np.int32),
                        levels=["A", "B"],
                    ),
                },
                observations=np.arange(2),
                asset_names=np.array(["A", "B"]),
                active_mask=active_mask,
            )

    @pytest.mark.parametrize(
        "field",
        [
            Field2D(np.ones((2, 2), dtype=int)),
            Field3D(
                np.ones((2, 2, 1), dtype=int),
                third_axis_name="factor",
                third_axis_labels=["value"],
            ),
        ],
    )
    def test_missing_policy_requires_floating_values(self, field):
        active_mask = np.array([[False, True], [True, True]])

        with pytest.raises(ValueError, match="floating dtype"):
            AssetPanel(
                fields={"field": field},
                observations=np.arange(2),
                asset_names=np.array(["A", "B"]),
                active_mask=active_mask,
            )


class TestPanelAccessAndMutation:
    def test_getitem_returns_field_array_without_copy(self):
        values = np.ones((N_OBS, N_ASSETS))
        panel = _make_panel(fields={"x": values})

        result = panel["x"]

        assert result is panel.fields["x"].values
        np.testing.assert_array_equal(result, values)

    def test_getitem_observation_slice_returns_view(self):
        panel = _make_panel()

        view = panel[5:15]

        assert isinstance(view, AssetPanelView)
        assert view.n_observations == 10
        np.testing.assert_array_equal(view["x"], panel["x"][5:15])
        assert np.shares_memory(view["x"], panel["x"])

    def test_getitem_integer_and_array_selectors_return_views(self):
        panel = _make_panel()

        single = panel[3]
        non_contiguous = panel[np.array([0, 5, 10])]

        assert isinstance(single, AssetPanelView)
        assert single.n_observations == 1
        np.testing.assert_array_equal(single["x"], panel["x"][3:4])
        np.testing.assert_array_equal(non_contiguous["x"], panel["x"][[0, 5, 10]])

    def test_getitem_missing_field_raises(self):
        panel = _make_panel()

        with pytest.raises(KeyError, match="missing"):
            panel["missing"]

    def test_getitem_tuple_selector_raises(self):
        panel = _make_panel()

        with pytest.raises(TypeError, match="one-dimensional observation selectors"):
            panel[:, :]

    def test_setitem_raw_array_adds_field_2d(self):
        panel = _make_panel()
        values = np.zeros((N_OBS, N_ASSETS))

        panel["y"] = values

        assert isinstance(panel.fields["y"], Field2D)
        np.testing.assert_array_equal(panel["y"], values)

    def test_setitem_accepts_typed_field_3d(self):
        panel = _make_panel()
        values = np.ones((N_OBS, N_ASSETS, 2))

        panel["exposures"] = Field3D(
            values,
            third_axis_name="factor",
            third_axis_labels=["mkt", "size"],
        )

        assert panel["exposures"].shape == (N_OBS, N_ASSETS, 2)
        assert panel.fields["exposures"].third_axis_name == "factor"

    def test_add_2d_field_convenience(self):
        panel = _make_panel()
        values = np.zeros((N_OBS, N_ASSETS))

        result = panel.add_2d_field(
            "weights",
            values,
            inactive_policy=InactivePolicy.ZERO,
        )

        assert result is panel
        assert isinstance(panel.fields["weights"], Field2D)
        assert panel.fields["weights"].inactive_policy == InactivePolicy.ZERO
        np.testing.assert_array_equal(panel["weights"], values)

    def test_add_categorical_field_convenience(self):
        panel = _make_panel()
        codes = np.zeros((N_OBS, N_ASSETS), dtype=np.int32)

        result = panel.add_categorical_field(
            "industry",
            codes,
            levels=["energy"],
            inactive_policy=InactivePolicy.IGNORE,
        )

        assert result is panel
        assert isinstance(panel.fields["industry"], FieldCategorical)
        assert panel.fields["industry"].inactive_policy == InactivePolicy.IGNORE
        np.testing.assert_array_equal(panel["industry"], codes)
        np.testing.assert_array_equal(panel.fields["industry"].levels, ["energy"])

    @pytest.mark.parametrize("missing_label", [None, MISSING_CATEGORY_CODE])
    def test_decode_categorical_field_preserves_missing_label(self, missing_label):
        panel = _make_full_panel()

        for data in (panel, panel[:2]):
            decoded = data.decode_categorical_field(
                "sector", missing_label=missing_label
            )
            assert decoded[0, 0] == missing_label
            assert decoded[0, 3] in ("Tech", "Health", "Finance")

    def test_add_3d_field_convenience(self):
        panel = _make_panel()
        values = np.ones((N_OBS, N_ASSETS, 2))

        result = panel.add_3d_field(
            "factor_exposure",
            values,
            third_axis_name="factor",
            third_axis_labels=["size", "momentum"],
            third_axis_groups=["style", "style"],
            inactive_policy=InactivePolicy.IGNORE,
        )

        assert result is panel
        assert isinstance(panel.fields["factor_exposure"], Field3D)
        assert panel.fields["factor_exposure"].inactive_policy == InactivePolicy.IGNORE
        np.testing.assert_array_equal(panel["factor_exposure"], values)
        assert panel.fields["factor_exposure"].third_axis_name == "factor"
        np.testing.assert_array_equal(
            panel.fields["factor_exposure"].third_axis_labels,
            ["size", "momentum"],
        )
        np.testing.assert_array_equal(
            panel.fields["factor_exposure"].third_axis_groups,
            ["style", "style"],
        )

    def test_add_typed_field_conveniences_use_assignment_validation(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="integer dtype"):
            panel.add_categorical_field(
                "industry",
                np.zeros((N_OBS, N_ASSETS)),
                levels=["energy"],
            )

        with pytest.raises(ValueError, match="third_axis_labels"):
            panel.add_3d_field(
                "factor_exposure",
                np.ones((N_OBS, N_ASSETS, 2)),
                third_axis_name="factor",
                third_axis_labels=["size"],
            )

    def test_setitem_rejects_raw_replacement_of_typed_field(self):
        panel = _make_full_panel()

        with pytest.raises(TypeError, match="FieldCategorical"):
            panel["sector"] = panel["sector"]

        with pytest.raises(TypeError, match="Field3D"):
            panel["exposures"] = panel["exposures"]

    def test_setitem_allows_explicit_typed_replacement(self):
        panel = _make_full_panel()
        codes = np.zeros((N_OBS, N_ASSETS), dtype=np.int32)
        codes[~panel.active_mask] = MISSING_CATEGORY_CODE

        panel["sector"] = FieldCategorical(codes, levels=["Only"])

        np.testing.assert_array_equal(panel.fields["sector"].levels, ["Only"])

    def test_setitem_rejects_wrong_shape(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="shape"):
            panel["bad"] = np.ones((N_OBS, N_ASSETS + 1))

    def test_setitem_rejects_float_values_outside_active_universe(self):
        active_mask = np.array([[False, True], [True, True]])
        panel = _make_panel(
            fields={"x": np.array([[np.nan, 1.0], [2.0, 3.0]])},
            observations=np.arange(2),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        with pytest.raises(ValueError, match="finite value"):
            panel["y"] = np.array([[99.0, 1.0], [2.0, 3.0]])

    def test_setitem_invalid_field_name_raises(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="contains invalid characters"):
            panel["has space"] = np.ones((N_OBS, N_ASSETS))

    def test_delete_field_and_last_field_guard(self):
        panel = _make_full_panel()

        del panel["momentum"]

        assert "momentum" not in panel
        with pytest.raises(ValueError, match="last field"):
            only = _make_panel()
            del only["x"]

    def test_rename_fields_in_place(self):
        panel = _make_full_panel()

        result = panel.rename({"momentum": "returns"})

        assert result is panel
        assert "returns" in panel
        assert "momentum" not in panel

    def test_rename_conflicts_raise_unless_overwrite_is_true(self):
        panel = _make_full_panel()

        with pytest.raises(KeyError, match="already exist"):
            panel.rename({"momentum": "sector"})

        panel.rename({"momentum": "sector"}, overwrite=True)

        assert set(panel.fields) == {"sector", "exposures"}
        assert isinstance(panel.fields["sector"], Field2D)

    def test_rename_missing_duplicate_and_invalid_targets_raise(self):
        panel = _make_full_panel()

        with pytest.raises(KeyError, match="not found"):
            panel.rename({"missing": "x"})

        with pytest.raises(ValueError, match="Duplicate"):
            panel.rename({"momentum": "x", "sector": "x"})

        with pytest.raises(ValueError, match="contains invalid characters"):
            panel.rename({"momentum": "has space"})


class TestSelectionAndDrop:
    def test_isel_observation_only_returns_view(self):
        panel = _make_full_panel()

        view = panel.isel(observations=slice(2, 8))

        assert isinstance(view, AssetPanelView)
        np.testing.assert_array_equal(view.observations, OBSERVATIONS[2:8])
        np.testing.assert_array_equal(view["momentum"], panel["momentum"][2:8])

    def test_isel_with_assets_returns_new_panel_and_preserves_metadata(self):
        panel = _make_full_panel()

        selected = panel.isel(observations=slice(2, 8), assets=[1, 3])

        assert isinstance(selected, AssetPanel)
        np.testing.assert_array_equal(selected.asset_names, ASSETS[[1, 3]])
        assert selected["momentum"].shape == (6, 2)
        assert selected["exposures"].shape == (6, 2, 3)
        np.testing.assert_array_equal(
            selected.fields["exposures"].third_axis_labels,
            panel.fields["exposures"].third_axis_labels,
        )

    def test_isel_rejects_invalid_boolean_selector_shape(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="Boolean selector"):
            panel.isel(observations=np.array([True, False]))

        with pytest.raises(ValueError, match="Selector must be 1D"):
            panel.isel(observations=[[0, 1]])

        with pytest.raises(TypeError, match="integers or booleans"):
            panel.isel(observations=[0.5, 1.5])

    def test_isel_rejects_out_of_bounds_positions(self):
        panel = _make_panel()

        with pytest.raises(IndexError, match="out of bounds"):
            panel.isel(observations=N_OBS)

        with pytest.raises(IndexError, match="out of bounds"):
            panel.isel(assets=[0, N_ASSETS])

    def test_sel_uses_observation_and_asset_labels(self):
        observations = pd.date_range("2024-01-01", periods=N_OBS, freq="B").to_numpy()
        panel = _make_full_panel(observations=observations)

        selected = panel.sel(
            observations=slice(observations[2], observations[5]),
            assets=["MSFT", "AMZN"],
        )

        np.testing.assert_array_equal(selected.asset_names, ["MSFT", "AMZN"])
        np.testing.assert_array_equal(selected.observations, observations[2:6])

    def test_sel_fields_returns_panel_with_selected_fields(self):
        panel = _make_full_panel()

        selected = panel.sel(fields=["exposures", "momentum"])

        assert isinstance(selected, AssetPanel)
        assert list(selected.fields) == ["exposures", "momentum"]
        np.testing.assert_array_equal(selected.observations, panel.observations)
        np.testing.assert_array_equal(selected.asset_names, panel.asset_names)
        np.testing.assert_array_equal(selected["momentum"], panel["momentum"])
        np.testing.assert_array_equal(selected["exposures"], panel["exposures"])
        np.testing.assert_array_equal(
            selected.fields["exposures"].third_axis_labels,
            panel.fields["exposures"].third_axis_labels,
        )

    def test_sel_fields_combines_with_observation_and_asset_selection(self):
        panel = _make_full_panel()

        selected = panel.sel(
            observations=slice(OBSERVATIONS[2], OBSERVATIONS[5]),
            assets=["MSFT", "AMZN"],
            fields="sector",
        )

        assert isinstance(selected, AssetPanel)
        assert list(selected.fields) == ["sector"]
        np.testing.assert_array_equal(selected.observations, OBSERVATIONS[2:6])
        np.testing.assert_array_equal(selected.asset_names, ["MSFT", "AMZN"])
        np.testing.assert_array_equal(
            selected["sector"],
            panel["sector"][2:6, :][:, [1, 3]],
        )

    def test_sel_unknown_labels_raise(self):
        panel = _make_panel()

        with pytest.raises(KeyError, match="Labels not found"):
            panel.sel(assets=["MISSING"])

        with pytest.raises(KeyError, match="Fields not found"):
            panel.sel(fields=["missing"])

        with pytest.raises(ValueError, match="zero fields"):
            panel.sel(fields=[])

        with pytest.raises(ValueError, match="Duplicate field names"):
            panel.sel(fields=["x", "x"])

    def test_sel_3d_scalar_label_returns_2d_values(self):
        panel = _make_full_panel()

        values = panel.sel_3d("exposures", labels="size")

        assert values.shape == (N_OBS, N_ASSETS)
        np.testing.assert_array_equal(values, panel["exposures"][:, :, 1])

    def test_sel_3d_multiple_labels_returns_3d_values(self):
        panel = _make_full_panel()

        values = panel.sel_3d("exposures", labels=["mkt", "value"])

        assert values.shape == (N_OBS, N_ASSETS, 2)
        np.testing.assert_array_equal(values, panel["exposures"][:, :, [0, 2]])

    def test_sel_3d_group_returns_3d_values(self):
        panel = _make_full_panel()

        values = panel.sel_3d("exposures", groups="style")

        assert values.shape == (N_OBS, N_ASSETS, 2)
        np.testing.assert_array_equal(values, panel["exposures"][:, :, [1, 2]])

    def test_sel_3d_repeated_groups_preserve_requested_order(self):
        panel = _make_panel()
        values = np.arange(N_OBS * N_ASSETS * 3, dtype=float).reshape(
            N_OBS, N_ASSETS, 3
        )
        panel.add_3d_field(
            "exposures",
            values,
            third_axis_name="factor",
            third_axis_labels=["value", "market", "quality"],
            third_axis_groups=["style", "risk", "style"],
        )

        np.testing.assert_array_equal(
            panel.sel_3d("exposures", groups="style"), values[:, :, [0, 2]]
        )
        np.testing.assert_array_equal(
            panel.sel_3d("exposures", groups=["risk", "style"]),
            values[:, :, [1, 0, 2]],
        )

    def test_sel_3d_validates_arguments_and_field_type(self):
        panel = _make_full_panel()

        with pytest.raises(ValueError, match="Exactly one"):
            panel.sel_3d("exposures")

        with pytest.raises(ValueError, match="Exactly one"):
            panel.sel_3d("exposures", labels="size", groups="style")

        with pytest.raises(TypeError, match="Field3D"):
            panel.sel_3d("momentum", labels="size")

        with pytest.raises(KeyError, match="missing"):
            panel.sel_3d("exposures", labels="missing")

        with pytest.raises(KeyError, match="missing"):
            panel.sel_3d("exposures", groups="missing")

        with pytest.raises(KeyError, match="Labels not found"):
            panel.sel_3d("exposures", groups=["style", "missing"])

    def test_sel_3d_groups_require_group_metadata(self):
        panel = _make_panel()
        panel.add_3d_field(
            "scenarios",
            np.ones((N_OBS, N_ASSETS, 2)),
            third_axis_name="scenario",
            third_axis_labels=["base", "stress"],
        )

        with pytest.raises(ValueError, match="does not define"):
            panel.sel_3d("scenarios", groups="macro")

    def test_drop_removes_observation_and_asset_labels(self):
        panel = _make_full_panel()

        dropped = panel.drop(observations=[0, 1], assets=["AAPL"])

        np.testing.assert_array_equal(dropped.observations, OBSERVATIONS[2:])
        np.testing.assert_array_equal(dropped.asset_names, ASSETS[1:])
        assert dropped["exposures"].shape == (N_OBS - 2, N_ASSETS - 1, 3)

    def test_drop_cannot_remove_all_observations_or_assets(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="all observations"):
            panel.drop(observations=OBSERVATIONS)

        with pytest.raises(ValueError, match="all assets"):
            panel.drop(assets=ASSETS)


class TestMasksAndUniverse:
    def test_edit_masks_allows_mutation_and_relocks(self):
        panel = _make_panel()

        with panel.edit_masks():
            panel.active_mask[0, 0] = False

        assert not panel.active_mask[0, 0]
        assert not panel.estimation_mask[0, 0]
        assert np.isnan(panel["x"][0, 0])
        assert not panel.active_mask.flags.writeable
        assert not panel.estimation_mask.flags.writeable

    def test_edit_masks_applies_zero_and_ignore_inactive_policies(self):
        panel = _make_panel(
            fields={
                "missing": np.ones((3, 2)),
                "zero": Field2D(
                    np.ones((3, 2)),
                    inactive_policy=InactivePolicy.ZERO,
                ),
                "ignored": Field2D(
                    np.ones((3, 2)),
                    inactive_policy=InactivePolicy.IGNORE,
                ),
                "sector": FieldCategorical(
                    np.zeros((3, 2), dtype=np.int32),
                    levels=["A"],
                ),
            },
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
        )

        with panel.edit_masks():
            panel.active_mask[0, 0] = False

        assert np.isnan(panel["missing"][0, 0])
        assert panel["zero"][0, 0] == 0.0
        assert panel["ignored"][0, 0] == 1.0
        assert panel["sector"][0, 0] == MISSING_CATEGORY_CODE

    def test_direct_mask_mutation_raises(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="read-only"):
            panel.active_mask[0, 0] = False

        with pytest.raises(ValueError, match="read-only"):
            panel.estimation_mask[0, 0] = False

    def test_estimation_only_exclusions_are_preserved(self):
        active_mask = np.ones((3, 2), dtype=np.bool_)
        estimation_mask = np.ones((3, 2), dtype=np.bool_)
        estimation_mask[1, 0] = False

        panel = _make_panel(
            fields={"x": np.ones((3, 2))},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
            estimation_mask=estimation_mask,
        )

        assert panel.active_mask[1, 0]
        assert not panel.estimation_mask[1, 0]

    def test_edit_masks_relocks_on_exception(self):
        panel = _make_panel()

        with pytest.raises(RuntimeError, match="boom"):
            with panel.edit_masks():
                panel.active_mask[0, 0] = False
                raise RuntimeError("boom")

        assert not panel.active_mask.flags.writeable
        assert not panel.estimation_mask.flags.writeable

    def test_edit_masks_does_not_mask_user_exception_with_validation_error(self):
        panel = _make_panel(
            fields={"x": np.ones((3, 2))},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
        )

        with pytest.raises(RuntimeError, match="user error"):
            with panel.edit_masks():
                panel.active_mask[1, :] = False
                raise RuntimeError("user error")

        assert not panel.active_mask.flags.writeable
        assert not panel.estimation_mask.flags.writeable

    def test_edit_masks_validates_nonempty_rows_on_clean_exit(self):
        panel = _make_panel(
            fields={"x": np.ones((3, 2))},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
        )

        with pytest.raises(ValueError, match="active_mask"):
            with panel.edit_masks():
                panel.active_mask[1, :] = False

    def test_edit_masks_validates_nonempty_estimation_rows(self):
        panel = _make_panel(
            fields={"x": np.ones((3, 2))},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
        )

        with pytest.raises(ValueError, match="estimation_mask"):
            with panel.edit_masks():
                panel.estimation_mask[1, :] = False

    def test_align_universe_to_delays_entry_until_field_is_valid(self):
        values = np.array(
            [
                [np.nan, 1.0],
                [np.nan, 2.0],
                [3.0, 3.0],
                [4.0, 4.0],
            ],
        )
        panel = _make_panel(
            fields={"x": values.copy(), "y": np.arange(8, dtype=float).reshape(4, 2)},
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
        )

        removed = panel.align_active_mask_to("x")

        assert removed == 2
        assert not panel.active_mask[0, 0]
        assert not panel.active_mask[1, 0]
        assert not panel.estimation_mask[0, 0]
        assert np.isnan(panel["y"][0, 0])
        assert panel["y"][2, 0] == 4.0

    def test_align_universe_to_uses_categorical_missing_code(self):
        codes = np.array(
            [
                [MISSING_CATEGORY_CODE, 0],
                [MISSING_CATEGORY_CODE, 1],
                [1, 0],
            ],
            dtype=np.int32,
        )
        panel = AssetPanel(
            fields={"sector": FieldCategorical(codes, levels=["A", "B"])},
            observations=np.arange(3),
            asset_names=np.array(["A", "B"]),
        )

        removed = panel.align_active_mask_to("sector")

        assert removed == 2
        assert not panel.active_mask[0, 0]
        assert not panel.active_mask[1, 0]

    def test_align_universe_to_no_change_when_already_valid(self):
        panel = _make_panel(
            fields={"x": np.array([[1.0, 2.0], [3.0, 4.0]])},
            observations=np.arange(2),
            assets=np.array(["A", "B"]),
        )

        removed = panel.align_active_mask_to("x")

        assert removed == 0
        assert panel.active_mask.all()

    def test_align_universe_to_all_missing_asset_removes_entire_asset_history(self):
        panel = _make_panel(
            fields={"x": np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0]])},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
        )

        removed = panel.align_active_mask_to("x")

        assert removed == 3
        assert not panel.active_mask[:, 0].any()
        assert panel.active_mask[:, 1].all()

    def test_align_universe_to_does_not_remove_interior_missing_values(self):
        panel = _make_panel(
            fields={"x": np.array([[1.0], [2.0], [np.nan], [4.0]])},
            observations=np.arange(4),
            assets=np.array(["A"]),
        )

        removed = panel.align_active_mask_to("x")

        assert removed == 0
        assert panel.active_mask.all()

    def test_align_universe_to_multiple_fields_uses_latest_valid_start(self):
        panel = _make_panel(
            fields={
                "x": np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]),
                "y": np.array(
                    [[np.nan, 1.0], [np.nan, 2.0], [30.0, 30.0], [40.0, 40.0]]
                ),
            },
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
        )

        removed = panel.align_active_mask_to(["x", "y"])

        assert removed == 2
        assert not panel.active_mask[0, 0]
        assert not panel.active_mask[1, 0]
        assert panel.active_mask[2, 0]
        assert panel.active_mask[:, 1].all()

    def test_align_universe_to_respects_existing_universe_start(self):
        active_mask = np.array([[False, True], [False, True], [True, True]])
        panel = _make_panel(
            fields={"x": np.array([[np.nan, 1.0], [np.nan, 2.0], [3.0, 3.0]])},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        removed = panel.align_active_mask_to("x")

        assert removed == 0

    def test_align_universe_to_rejects_empty_observations(self):
        panel = _make_panel(
            fields={"x": np.array([[np.nan], [1.0]])},
            observations=np.arange(2),
            assets=np.array(["A"]),
        )

        with pytest.raises(ValueError, match="active_mask"):
            panel.align_active_mask_to("x")

        assert panel.active_mask.all()

    def test_align_universe_to_missing_field_raises(self):
        panel = _make_panel()

        with pytest.raises(KeyError, match="not found"):
            panel.align_active_mask_to("missing")


class TestFill:
    @pytest.mark.parametrize("method", ["ffill", "bfill"])
    @pytest.mark.parametrize("limit", [None, 1])
    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_fill_preserves_inactive_values_for_each_policy(
        self, method, limit, inplace, dtype
    ):
        """Fill active gaps without changing inactive values under any policy."""
        active = np.array(
            [
                [False, True, True],
                [True, True, True],
                [True, True, True],
                [False, True, False],
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, False, True],
            ]
        )
        values = np.array(
            [
                [np.nan, 1, np.nan],
                [np.nan, np.nan, 10],
                [2, np.nan, np.nan],
                [np.nan, 4, np.nan],
                [np.nan, np.nan, np.nan],
                [np.nan, 6, 40],
                [7, np.nan, np.nan],
                [np.nan, np.nan, 80],
            ],
            dtype=dtype,
        )
        # Literal expectations keep inactive entry/exit and internal gaps as barriers.
        expected = np.array(
            {
                "ffill": [
                    [np.nan, 1, np.nan],
                    [np.nan, 1, 10],
                    [2, 1, 10],
                    [np.nan, 4, np.nan],
                    [np.nan, 4, np.nan],
                    [np.nan, 6, 40],
                    [7, 6, 40],
                    [7, np.nan, 80],
                ],
                "bfill": [
                    [np.nan, 1, 10],
                    [2, 4, 10],
                    [2, 4, np.nan],
                    [np.nan, 4, np.nan],
                    [7, 6, 40],
                    [7, 6, 40],
                    [7, np.nan, 80],
                    [np.nan, np.nan, 80],
                ],
            }[method],
            dtype=dtype,
        )
        if limit == 1:
            if method == "ffill":
                expected[2, 1] = np.nan
            else:
                expected[4, 0] = expected[1, 1] = np.nan

        fields = {}
        for policy in InactivePolicy:
            payload = values.copy()
            if policy is InactivePolicy.ZERO:
                payload[~active] = 0
            elif policy is InactivePolicy.IGNORE:
                payload[~active] = [101, np.nan, np.inf, -np.inf]
            else:
                # MISSING validation also accepts infinities; filling must preserve
                # these inactive values as well.
                payload[~active] = [np.nan, np.inf, -np.inf, np.nan]
            payload.setflags(write=False)
            fields[policy.name] = Field2D(payload, inactive_policy=policy)
        untouched = np.arange(24, dtype=dtype).reshape(8, 3)
        untouched.setflags(write=False)
        fields["untouched"] = Field2D(untouched, inactive_policy=InactivePolicy.IGNORE)
        estimation = active.copy()
        estimation[2, 0] = False
        panel = AssetPanel(
            fields=fields,
            observations=np.arange(8),
            asset_names=["C", "A", "B"],
            active_mask=active.copy(),
            estimation_mask=estimation.copy(),
        )
        originals = {name: field.values for name, field in panel.fields.items()}
        snapshots = {name: array.copy() for name, array in originals.items()}

        result = getattr(panel, method)(
            [policy.name for policy in InactivePolicy], limit=limit, inplace=inplace
        )

        assert (result is panel) == inplace
        for policy in InactivePolicy:
            wanted = expected.copy()
            wanted[~active] = snapshots[policy.name][~active]
            np.testing.assert_array_equal(result[policy.name], wanted)
            assert result[policy.name].dtype == np.dtype(dtype)
            assert result.fields[policy.name].inactive_policy is policy
            assert not np.shares_memory(result[policy.name], originals[policy.name])
        # Even inplace fill replaces selected buffers instead of modifying the caller's
        # read-only arrays; unselected values retain their existing sharing behavior.
        for name, array in originals.items():
            np.testing.assert_array_equal(array, snapshots[name])
            assert not array.flags.writeable
            if not inplace:
                assert panel[name] is array
        assert result["untouched"] is untouched
        np.testing.assert_array_equal(result.observations, np.arange(8))
        np.testing.assert_array_equal(result.asset_names, ["C", "A", "B"])
        np.testing.assert_array_equal(result.active_mask, active)
        np.testing.assert_array_equal(result.estimation_mask, estimation)
        assert not result.active_mask.flags.writeable
        assert not result.estimation_mask.flags.writeable
        # Reconstruct through normal public validation, rather than copy(), which
        # deliberately skips revalidating existing field values.
        rebuilt = AssetPanel(
            fields={
                name: field.copy(deep=True) for name, field in result.fields.items()
            },
            observations=result.observations.copy(),
            asset_names=result.asset_names.copy(),
            active_mask=result.active_mask.copy(),
            estimation_mask=result.estimation_mask.copy(),
        )
        _assert_panels_equal(result, rebuilt)

    def test_ffill_and_bfill_modify_in_place_by_default(self):
        panel = _make_panel(
            fields={
                "x": np.array(
                    [[1.0, np.nan], [np.nan, 2.0], [np.nan, np.nan], [4.0, 5.0]],
                ),
            },
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
        )

        result = panel.ffill("x", limit=1)

        assert result is panel
        assert panel["x"][1, 0] == 1.0
        assert np.isnan(panel["x"][2, 0])

        panel.bfill("x")
        assert panel["x"][0, 1] == 2.0

    def test_fill_inplace_false_returns_copy(self):
        panel = _make_panel(
            fields={"x": np.array([[1.0], [np.nan], [3.0]])},
            observations=np.arange(3),
            assets=np.array(["A"]),
        )

        filled = panel.ffill("x", inplace=False)

        assert filled is not panel
        assert filled["x"][1, 0] == 1.0
        assert np.isnan(panel["x"][1, 0])

    def test_fill_multiple_fields(self):
        values = np.array(
            [[1.0, np.nan], [np.nan, 2.0], [np.nan, np.nan], [4.0, 5.0]],
        )
        panel = _make_panel(
            fields={"a": values.copy(), "b": values.copy()},
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
        )

        panel.ffill(["a", "b"]).bfill(["a", "b"])

        assert not np.isnan(panel["a"]).any()
        assert not np.isnan(panel["b"]).any()

    @pytest.mark.parametrize("method", ["ffill", "bfill"])
    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("invalid", ["missing", "categorical", "tensor", "integer"])
    def test_fill_rejected_selection_preserves_fields(self, method, inplace, invalid):
        """A corrected retry must not extend a partially filled gap."""
        values = np.array([[1.0], [np.nan], [np.nan], [np.nan]])
        expected = np.array([[1.0], [1.0], [np.nan], [np.nan]])
        if method == "bfill":
            values = values[::-1].copy()
            expected = expected[::-1].copy()
        panel = _make_panel(
            fields={
                "x": values.copy(),
                "y": values.copy(),
                "categorical": FieldCategorical(
                    np.zeros((4, 1), dtype=int), levels=np.array(["A"])
                ),
                "tensor": Field3D(
                    np.ones((4, 1, 1)),
                    third_axis_name="factor",
                    third_axis_labels=np.array(["value"]),
                ),
                "integer": np.ones((4, 1), dtype=int),
            },
            observations=np.arange(4),
            assets=np.array(["A"]),
        )
        original_fields = panel.fields.copy()
        original_values = {
            name: field.values.copy() for name, field in panel.fields.items()
        }
        error = KeyError if invalid == "missing" else TypeError
        with pytest.raises(error):
            getattr(panel, method)(["x", "y", invalid], limit=1, inplace=inplace)

        for name, field in original_fields.items():
            assert panel.fields[name] is field
            np.testing.assert_array_equal(field.values, original_values[name])
        # Retrying from the original data fills exactly one cell, not two.
        result = getattr(panel, method)("x", limit=1, inplace=inplace)
        np.testing.assert_array_equal(result["x"], expected)

    @pytest.mark.parametrize("method", ["ffill", "bfill"])
    def test_fill_preparation_failure_preserves_fields(self, method, monkeypatch):
        """Delegate errors must occur before any prepared field is installed."""
        panel = _make_panel(
            fields={"x": np.array([[1.0], [np.nan]]), "y": np.ones((2, 1))},
            observations=np.arange(2),
            assets=np.array(["A"]),
        )
        original_fields = panel.fields.copy()
        original_values = {
            name: field.values.copy() for name, field in panel.fields.items()
        }
        fill = _fill_2d
        calls = 0

        def fail_second_fill(*args, **kwargs):
            """Reject a later field after the first result has been prepared."""
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("later field cannot be filled")
            return fill(*args, **kwargs)

        monkeypatch.setattr(
            "skfolio.containers._asset_panel._panel._fill_2d", fail_second_fill
        )
        with pytest.raises(ValueError, match="later field cannot be filled"):
            getattr(panel, method)(["x", "y"])
        assert calls == 2
        for name, field in original_fields.items():
            assert panel.fields[name] is field
            np.testing.assert_array_equal(field.values, original_values[name])

    @pytest.mark.parametrize("method", ["ffill", "bfill"])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_fill_duplicate_selection_preserves_sequential_limits(
        self, method, inplace
    ):
        """Repeated field names apply the limit separately in selection order."""
        values = np.array([[1.0], [np.nan], [np.nan], [np.nan]])
        expected = np.array([[1.0], [1.0], [1.0], [np.nan]])
        if method == "bfill":
            values = values[::-1].copy()
            expected = expected[::-1].copy()
        values.flags.writeable = False
        original_values = values.copy()
        panel = _make_panel(
            fields={"x": values, "untouched": np.ones((4, 1))},
            observations=np.arange(4),
            assets=np.array(["A"]),
        )
        untouched = panel["untouched"]
        # A generator also proves selection is materialized once, without deduplication.
        result = getattr(panel, method)(
            (name for name in ["x", "x"]), limit=1, inplace=inplace
        )
        assert (result is panel) == inplace
        np.testing.assert_array_equal(result["x"], expected)
        assert result["untouched"] is untouched
        assert not np.shares_memory(result["x"], values)
        np.testing.assert_array_equal(values, original_values)

    def test_fill_rejects_non_numeric_2d_fields(self):
        panel = _make_panel()
        panel["sector"] = FieldCategorical(
            np.zeros((N_OBS, N_ASSETS), dtype=np.int32),
            levels=["A"],
        )

        with pytest.raises(TypeError, match="numeric Field2D"):
            panel.ffill("sector")

    def test_fill_rejects_missing_and_3d_fields(self):
        panel = _make_full_panel()

        with pytest.raises(KeyError, match="not found"):
            panel.ffill("missing")

        with pytest.raises(TypeError, match="numeric Field2D"):
            panel.ffill("exposures")

    def test_ffill_does_not_fill_before_universe_entry(self):
        active_mask = np.array(
            [[False, True], [True, True], [True, True], [True, True]]
        )
        panel = _make_panel(
            fields={
                "x": np.array(
                    [
                        [np.nan, np.nan],
                        [np.nan, 2.0],
                        [np.nan, np.nan],
                        [4.0, 5.0],
                    ],
                ),
            },
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        panel.ffill("x")

        assert np.isnan(panel["x"][0, 0])
        assert np.isnan(panel["x"][1, 0])
        assert np.isnan(panel["x"][2, 0])
        assert np.isnan(panel["x"][0, 1])
        assert panel["x"][2, 1] == 2.0

    def test_bfill_does_not_fill_from_inactive_future(self):
        active_mask = np.array(
            [[True, True], [True, True], [True, True], [True, False]]
        )
        panel = _make_panel(
            fields={
                "x": np.array(
                    [[1.0, np.nan], [np.nan, 2.0], [np.nan, np.nan], [4.0, np.nan]],
                ),
            },
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        panel.bfill("x")

        assert panel["x"][1, 0] == 4.0
        assert panel["x"][0, 1] == 2.0
        assert np.isnan(panel["x"][2, 1])
        assert np.isnan(panel["x"][3, 1])

    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            ("ffill", [[np.inf, -np.inf], [np.inf, np.nan], [np.inf, np.nan]]),
            ("bfill", [[-np.inf, np.nan], [-np.inf, np.nan], [-np.inf, np.inf]]),
        ],
    )
    @pytest.mark.parametrize("dtype", [np.float16, np.float64, np.dtype(">f8")])
    def test_fill_carries_infinite_values_until_inactive_observation(
        self, method, expected, dtype
    ):
        values = np.full((5, 2), np.nan, dtype=dtype)
        values[0] = [np.inf, -np.inf]
        values[-1] = [-np.inf, np.inf]
        active_mask = np.ones(values.shape, dtype=bool)
        active_mask[2, 1] = False
        panel = _make_panel(
            fields={"x": values},
            observations=np.arange(5),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        getattr(panel, method)("x")

        np.testing.assert_array_equal(panel["x"][1:-1], expected)
        assert panel["x"].dtype == values.dtype

    @pytest.mark.parametrize("method", ["ffill", "bfill"])
    @pytest.mark.parametrize("limit", [None, 1, 2, 5])
    def test_fill_with_default_mask_matches_pandas(self, method, limit):
        values = np.array(
            [
                [1.0, np.nan],
                [np.inf, np.nan],
                [np.nan, np.nan],
                [np.nan, np.nan],
                [3.0, -np.inf],
            ]
        )
        panel = _make_panel(
            fields={"x": values.copy()},
            observations=np.arange(5),
            assets=np.array(["A", "B"]),
        )

        getattr(panel, method)("x", limit=limit)

        expected = getattr(pd.DataFrame(values), method)(limit=limit)
        np.testing.assert_array_equal(panel["x"], expected.to_numpy())

    @pytest.mark.parametrize("method", ["ffill", "bfill"])
    @pytest.mark.parametrize("limit", [0, -1, 1.5, True])
    def test_fill_rejects_invalid_limit(self, method, limit):
        panel = _make_panel()
        with pytest.raises(ValueError, match="limit must be a positive integer"):
            getattr(panel, method)("x", limit=limit)

    def test_ffill_treats_inactive_gap_as_barrier(self):
        active_mask = np.array(
            [[True, True], [False, True], [False, True], [True, True]]
        )
        panel = _make_panel(
            fields={
                "x": np.array([[1.0, 0.0], [np.nan, 0.0], [np.nan, 0.0], [np.nan, 0.0]])
            },
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )

        panel.ffill("x")

        assert np.isnan(panel["x"][3, 0])
        assert np.isnan(panel["x"][1, 0])
        assert np.isnan(panel["x"][2, 0])

    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            ("ffill", [1.0, 1.0, np.nan, np.nan, 5.0]),
            ("bfill", [1.0, np.nan, np.nan, 5.0, 5.0]),
        ],
    )
    def test_fill_respects_numpy_integer_limit(self, method, expected):
        panel = _make_panel(
            fields={"x": np.array([[1.0], [np.nan], [np.nan], [np.nan], [5.0]])},
            observations=np.arange(5),
            assets=np.array(["A"]),
        )

        getattr(panel, method)("x", limit=np.int64(1))

        np.testing.assert_array_equal(panel["x"][:, 0], expected)


class TestDataFrameDescribeInfo:
    def test_to_dataframe_single_field(self):
        panel = _make_full_panel()

        df = panel.to_dataframe(fields="momentum")

        assert isinstance(df, pd.DataFrame)
        assert df.shape == (N_OBS, N_ASSETS)
        assert list(df.index) == list(OBSERVATIONS)
        assert list(df.columns) == list(ASSETS)

    def test_to_dataframe_single_categorical_decodes_by_default(self):
        panel = _make_full_panel()

        df = panel.to_dataframe(fields="sector")

        assert df.iloc[2, 0] in {"Tech", "Health", "Finance"}

    def test_to_dataframe_single_categorical_can_return_raw_codes(self):
        panel = _make_full_panel()

        df = panel.to_dataframe(fields="sector", decode_categoricals=False)

        assert df.dtypes.iloc[0] == np.dtype("int32")

    def test_to_dataframe_single_3d_raises(self):
        panel = _make_full_panel()

        with pytest.raises(ValueError, match="only 2D fields"):
            panel.to_dataframe(fields="exposures")

    def test_to_dataframe_long_filters_active_mask_and_skips_3d(self):
        panel = _make_full_panel()

        with pytest.warns(UserWarning, match="Skipping Field3D"):
            df = panel.to_dataframe(output_format="long")

        assert isinstance(df.index, pd.MultiIndex)
        assert df.index.names == ["observation", "asset"]
        assert "momentum" in df.columns
        assert "sector" in df.columns
        assert "exposures" not in df.columns
        assert "active_mask" not in df.columns
        assert "estimation_mask" in df.columns
        assert len(df) == int(panel.active_mask.sum())

    def test_to_dataframe_long_keeps_active_estimation_exclusions(self):
        active_mask = np.ones((3, 2), dtype=np.bool_)
        estimation_mask = np.ones((3, 2), dtype=np.bool_)
        estimation_mask[1, 0] = False
        panel = _make_panel(
            fields={"x": np.ones((3, 2))},
            observations=np.arange(3),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
            estimation_mask=estimation_mask,
        )

        df = panel.to_dataframe(output_format="long")

        assert (1, "A") in df.index
        assert "active_mask" not in df.columns
        assert not df.loc[(1, "A"), "estimation_mask"]

    def test_to_dataframe_wide_has_field_asset_columns(self):
        panel = _make_full_panel()

        with pytest.warns(UserWarning, match="Skipping Field3D"):
            df = panel.to_dataframe(output_format="wide")

        assert isinstance(df.columns, pd.MultiIndex)
        assert df.columns.names == ["field", "asset"]
        assert ("momentum", "AAPL") in df.columns
        assert ("active_mask", "AAPL") in df.columns

    def test_to_dataframe_invalid_format_raises(self):
        panel = _make_panel()

        with pytest.raises(ValueError, match="output_format"):
            panel.to_dataframe(output_format="invalid")

    @pytest.mark.parametrize(
        ("output_format", "name"),
        [
            ("long", "estimation_mask"),
            ("wide", "estimation_mask"),
            ("wide", "active_mask"),
        ],
    )
    def test_to_dataframe_rejects_mask_field_collision(self, output_format, name):
        panel = _make_panel()
        panel[name] = panel["x"] + 42
        with pytest.raises(ValueError, match=name):
            panel.to_dataframe(output_format=output_format)

        # The single-field export has no generated mask columns.
        np.testing.assert_array_equal(panel.to_dataframe(fields=name), panel["x"] + 42)

    def test_to_dataframe_view_mask_namespace(self):
        panel = _make_panel()
        view = panel[1:4]
        view["active_mask"] = view["x"] + 42
        assets = ASSETS[[2, 0]]
        long = view.to_dataframe(fields=["active_mask"], assets=assets)
        expected = pd.DataFrame(
            {
                "active_mask": (panel["x"][1:4, [2, 0]] + 42).ravel(),
                "estimation_mask": True,
            },
            index=pd.MultiIndex.from_product(
                [OBSERVATIONS[1:4], assets], names=["observation", "asset"]
            ),
        )
        pd.testing.assert_frame_equal(long, expected)
        with pytest.raises(ValueError, match="active_mask"):
            view.to_dataframe(
                fields=iter(["active_mask"]), assets=assets, output_format="wide"
            )
        assert view.to_dataframe(assets=[], output_format="wide").shape == (3, 0)

    def test_to_dataframe_unknown_field_and_asset_raise(self):
        panel = _make_panel()

        with pytest.raises(KeyError, match="Fields not found"):
            panel.to_dataframe(fields=["missing"])

        with pytest.raises(KeyError, match="Labels not found"):
            panel.to_dataframe(assets=["MISSING"])

    def test_describe_summarizes_field_types(self):
        panel = _make_full_panel()

        summary = panel.describe()

        assert summary.loc["momentum", "type"] == "2D"
        assert summary.loc["sector", "type"] == "categorical"
        assert summary.loc["exposures", "type"] == "3D"

    def test_describe_by_categorical_field(self):
        panel = _make_full_panel()

        summary = panel.describe(by="sector")

        assert isinstance(summary.index, pd.MultiIndex)
        assert "momentum" in summary.index.get_level_values("field")

    def test_describe_by_non_categorical_field_raises(self):
        panel = _make_full_panel()

        with pytest.raises(TypeError, match="not categorical"):
            panel.describe(by="momentum")

    def test_info_reports_shape_masks_and_fields(self):
        panel = _make_full_panel()

        report = panel.info()

        assert "AssetPanel Info" in report
        assert f"Observations  : {N_OBS:,}" in report
        assert f"Assets        : {N_ASSETS:,}" in report
        assert "Active Mask" in report
        assert "Estimation Mask" in report
        assert "Field Coverage" in report
        assert "Categorical Fields" in report
        assert "exposures" in report


class TestView:
    def test_view_properties_are_sliced_to_observations(self):
        panel = _make_full_panel()

        view = panel[2:8]

        np.testing.assert_array_equal(view.observations, OBSERVATIONS[2:8])
        np.testing.assert_array_equal(view.asset_names, ASSETS)
        np.testing.assert_array_equal(view.active_mask, panel.active_mask[2:8])
        np.testing.assert_array_equal(view.estimation_mask, panel.estimation_mask[2:8])
        assert len(view) == 6
        assert view.shape == (6,)
        assert view.ndim == 1

    def test_view_repr_includes_shape(self):
        panel = _make_panel()
        view = panel[5:10]

        result = repr(view)

        assert "AssetPanelView" in result
        assert "n_observations=5" in result
        assert f"n_assets={N_ASSETS}" in result

    def test_view_fields_mapping_returns_view_sized_field_objects(self):
        panel = _make_full_panel()

        view = panel[2:8]
        field = view.fields["exposures"]

        assert isinstance(field, Field3D)
        assert field.values.shape == (6, N_ASSETS, 3)
        np.testing.assert_array_equal(
            field.third_axis_labels,
            panel.fields["exposures"].third_axis_labels,
        )

    def test_view_sel_3d_uses_sliced_field_values(self):
        panel = _make_full_panel()
        view = panel[2:8]

        values = view.sel_3d("exposures", labels="size")

        assert values.shape == (6, N_ASSETS)
        np.testing.assert_array_equal(values, panel["exposures"][2:8, :, 1])

    def test_view_to_panel_materializes_slice_and_selected_fields(self):
        panel = _make_full_panel()
        view = panel[2:8]

        materialized = view.to_panel(fields=["sector", "exposures"], deep=True)

        assert isinstance(materialized, AssetPanel)
        assert list(materialized.fields) == ["sector", "exposures"]
        np.testing.assert_array_equal(
            materialized.observations, panel.observations[2:8]
        )
        np.testing.assert_array_equal(materialized.asset_names, panel.asset_names)
        np.testing.assert_array_equal(materialized.active_mask, panel.active_mask[2:8])
        np.testing.assert_array_equal(
            materialized.estimation_mask,
            panel.estimation_mask[2:8],
        )
        np.testing.assert_array_equal(materialized["sector"], panel["sector"][2:8])
        np.testing.assert_array_equal(
            materialized["exposures"], panel["exposures"][2:8]
        )
        np.testing.assert_array_equal(
            materialized.fields["sector"].levels,
            panel.fields["sector"].levels,
        )
        np.testing.assert_array_equal(
            materialized.fields["exposures"].third_axis_labels,
            panel.fields["exposures"].third_axis_labels,
        )
        assert not np.shares_memory(materialized["exposures"], panel["exposures"])

    def test_view_to_panel_includes_local_fields(self):
        panel = _make_panel()
        view = panel[5:10]
        local = np.full((5, N_ASSETS), 1.5)
        view["local"] = local

        materialized = view.to_panel(fields=["local"], deep=True)
        materialized["local"][0, 0] = 2.5

        assert list(materialized.fields) == ["local"]
        np.testing.assert_array_equal(view["local"], local)
        assert "local" not in panel

    def test_nested_slice_view_composes_selectors(self):
        panel = _make_panel()

        view = panel[2:18][3:8]

        np.testing.assert_array_equal(view["x"], panel["x"][5:10])
        assert np.shares_memory(view["x"], panel["x"])

    def test_nested_array_view_composes_selectors(self):
        panel = _make_panel()
        view = panel[[1, 3, 5]]

        np.testing.assert_array_equal(view[[0, 2]]["x"], panel["x"][[1, 5]])
        np.testing.assert_array_equal(view[1]["x"], panel["x"][3:4])
        assert view[np.array([], dtype=int)].n_observations == 0

    def test_contiguous_position_array_preserves_view_semantics(self):
        panel = _make_panel()

        view = panel[[1, 2, 3]]

        np.testing.assert_array_equal(view["x"], panel["x"][1:4])
        assert np.shares_memory(view["x"], panel["x"])

    def test_direct_view_construction_normalizes_selector(self):
        panel = _make_panel()
        selector = np.zeros(N_OBS, dtype=np.bool_)
        selector[[1, 3]] = True

        view = AssetPanelView(owner=panel, observation_selector=selector)

        assert view.n_observations == 2
        np.testing.assert_array_equal(view["x"], panel["x"][[1, 3]])

    def test_direct_view_construction_rejects_out_of_bounds_selector(self):
        panel = _make_panel()

        with pytest.raises(IndexError, match="out of bounds"):
            AssetPanelView(owner=panel, observation_selector=[0, N_OBS])

    def test_view_local_fields_shadow_owner_without_modifying_owner(self):
        panel = _make_panel()
        view = panel[5:10]

        view["x"] = np.full((5, N_ASSETS), 99.0)
        view["local"] = np.zeros((5, N_ASSETS))

        assert "local" in view
        assert "local" not in panel
        assert view["x"][0, 0] == 99.0
        assert panel["x"][5, 0] != 99.0
        assert set(view.keys()) == {"x", "local"}
        assert list(view.keys()) == ["x", "local"]

    def test_nested_view_preserves_and_slices_local_fields(self):
        panel = _make_panel()
        view = panel[5:10]
        local_x = np.arange(5 * N_ASSETS, dtype=float).reshape(5, N_ASSETS)
        local_only = local_x + 100.0
        view["x"] = local_x
        view["local"] = local_only

        nested = view[1:4]

        np.testing.assert_array_equal(nested["x"], local_x[1:4])
        np.testing.assert_array_equal(nested["local"], local_only[1:4])
        assert "local" not in panel

    def test_view_local_fields_validate_active_universe(self):
        active_mask = np.array(
            [[False, True], [True, True], [True, True], [True, True]]
        )
        panel = _make_panel(
            fields={"x": np.ones((4, 2))},
            observations=np.arange(4),
            assets=np.array(["A", "B"]),
            active_mask=active_mask,
        )
        view = panel[:]

        with pytest.raises(ValueError, match="finite value"):
            view["bad"] = np.ones((4, 2))

        values = np.ones((4, 2))
        values[~active_mask] = np.nan
        view["good"] = values
        np.testing.assert_array_equal(view["good"], values)

    def test_view_to_dataframe_includes_local_fields(self):
        panel = _make_panel()
        view = panel[5:10]
        local = np.full((5, N_ASSETS), 1.5)
        view["local"] = local

        df = view.to_dataframe(fields=["x", "local"], output_format="wide")

        assert ("x", "AAPL") in df.columns
        assert ("local", "AAPL") in df.columns
        np.testing.assert_array_equal(df["local"].to_numpy(), local)

    def test_view_local_typed_field_and_delete(self):
        panel = _make_panel()
        view = panel[5:10]

        view["z"] = Field3D(
            np.ones((5, N_ASSETS, 2)),
            third_axis_name="scenario",
            third_axis_labels=["base", "stress"],
        )

        assert view["z"].shape == (5, N_ASSETS, 2)
        del view["z"]
        assert "z" not in view

    def test_view_add_typed_field_conveniences_create_local_fields(self):
        panel = _make_panel()
        view = panel[5:10]
        weights = np.zeros((5, N_ASSETS))
        codes = np.zeros((5, N_ASSETS), dtype=np.int32)
        exposures = np.ones((5, N_ASSETS, 2))

        result = view.add_2d_field(
            "weights",
            weights,
            inactive_policy=InactivePolicy.ZERO,
        )
        view.add_categorical_field(
            "industry",
            codes,
            levels=["energy"],
            inactive_policy=InactivePolicy.IGNORE,
        )
        view.add_3d_field(
            "factor_exposure",
            exposures,
            third_axis_name="factor",
            third_axis_labels=["size", "momentum"],
            third_axis_groups=["style", "style"],
            inactive_policy=InactivePolicy.IGNORE,
        )

        assert result is view
        assert "weights" not in panel
        assert isinstance(view.fields["weights"], Field2D)
        assert view.fields["weights"].inactive_policy == InactivePolicy.ZERO
        np.testing.assert_array_equal(view["weights"], weights)
        assert isinstance(view.fields["industry"], FieldCategorical)
        np.testing.assert_array_equal(view.fields["industry"].levels, ["energy"])
        assert isinstance(view.fields["factor_exposure"], Field3D)
        np.testing.assert_array_equal(
            view.fields["factor_exposure"].third_axis_labels,
            ["size", "momentum"],
        )

    def test_view_sel_3d_supports_local_fields(self):
        panel = _make_panel()
        view = panel[5:10]
        values = np.arange(5 * N_ASSETS * 2, dtype=float).reshape(5, N_ASSETS, 2)
        view.add_3d_field(
            "scenario",
            values,
            third_axis_name="scenario",
            third_axis_labels=["base", "stress"],
            third_axis_groups=["macro", "macro"],
        )

        selected = view.sel_3d("scenario", groups="macro")

        np.testing.assert_array_equal(selected, values)
        assert "scenario" not in panel

    def test_view_cannot_delete_owner_field(self):
        panel = _make_panel()
        view = panel[5:10]

        with pytest.raises(KeyError, match="not a local field"):
            del view["x"]

    def test_view_missing_owner_field_raises(self):
        panel = _make_panel()
        view = panel[5:10]

        with pytest.raises(KeyError, match="missing"):
            view["missing"]

    def test_view_tuple_selector_raises(self):
        panel = _make_panel()
        view = panel[5:10]

        with pytest.raises(TypeError, match="one-dimensional observation selectors"):
            view[:, :]

    def test_view_rejects_wrong_local_shape(self):
        panel = _make_panel()
        view = panel[5:10]

        with pytest.raises(ValueError, match="shape"):
            view["bad"] = np.ones((4, N_ASSETS))

    def test_view_prevents_raw_replacement_of_owner_typed_field(self):
        panel = _make_full_panel()
        view = panel[5:10]

        with pytest.raises(TypeError, match="FieldCategorical"):
            view["sector"] = view["sector"]

    def test_view_copy_can_copy_owner(self):
        panel = _make_panel()
        view = panel[5:10]

        copied = view.copy(deep=True, copy_owner=True)

        assert copied.owner is not panel
        np.testing.assert_array_equal(copied["x"], view["x"])

    def test_view_copy_deep_copies_local_fields(self):
        panel = _make_panel()
        view = panel[5:10]
        view["local"] = np.zeros((5, N_ASSETS))

        copied = view.copy(deep=True, copy_owner=False)
        copied["local"][0, 0] = 1.0

        assert view["local"][0, 0] == 0.0
        assert copied.owner is panel


class TestCopy:
    def test_shallow_copy_shares_field_arrays_but_not_masks(self):
        panel = _make_panel()

        copied = panel.copy(deep=False)

        assert copied is not panel
        assert copied.fields is not panel.fields
        assert copied.fields["x"].values is panel.fields["x"].values
        assert copied.asset_names is panel.asset_names
        assert copied.observations is panel.observations
        assert copied.active_mask is not panel.active_mask
        with copied.edit_masks():
            copied.active_mask[0, 0] = False
        assert panel.active_mask[0, 0]

    def test_shallow_copy_has_independent_field_mapping(self):
        panel = _make_panel()
        copied = panel.copy(deep=False)

        copied["y"] = np.zeros((N_OBS, N_ASSETS))

        assert "y" not in panel

    def test_deep_copy_copies_field_arrays(self):
        panel = _make_panel()

        copied = panel.copy(deep=True)
        copied["x"][0, 0] = 999.0

        assert panel["x"][0, 0] != 999.0
        assert copied.observations is not panel.observations
        assert copied.asset_names is not panel.asset_names


class TestConcat:
    def test_concat_stacks_observations_fields_and_masks(self):
        left = _make_full_panel(observations=np.arange(N_OBS))
        right = _make_full_panel(observations=np.arange(N_OBS, 2 * N_OBS))

        result = concat([left, right])

        assert isinstance(result, AssetPanel)
        np.testing.assert_array_equal(
            result.observations,
            np.concatenate([left.observations, right.observations]),
        )
        np.testing.assert_array_equal(result.asset_names, left.asset_names)
        np.testing.assert_array_equal(
            result.active_mask,
            np.concatenate([left.active_mask, right.active_mask], axis=0),
        )
        np.testing.assert_array_equal(
            result.estimation_mask,
            np.concatenate([left.estimation_mask, right.estimation_mask], axis=0),
        )
        np.testing.assert_array_equal(
            result["momentum"],
            np.concatenate([left["momentum"], right["momentum"]], axis=0),
        )
        np.testing.assert_array_equal(
            result.fields["sector"].levels,
            left.fields["sector"].levels,
        )
        np.testing.assert_array_equal(
            result.fields["exposures"].third_axis_labels,
            left.fields["exposures"].third_axis_labels,
        )
        assert not result.active_mask.flags.writeable
        assert not result.estimation_mask.flags.writeable

    def test_concat_accepts_panel_views(self):
        left = _make_full_panel(observations=np.arange(N_OBS))
        right = _make_full_panel(observations=np.arange(N_OBS, 2 * N_OBS))
        left_view = left[2:8]
        right_view = right[3:7]

        result = concat([left_view, right_view])

        assert isinstance(result, AssetPanel)
        np.testing.assert_array_equal(
            result.observations,
            np.concatenate([left_view.observations, right_view.observations]),
        )
        np.testing.assert_array_equal(
            result.active_mask,
            np.concatenate([left_view.active_mask, right_view.active_mask], axis=0),
        )
        np.testing.assert_array_equal(
            result["momentum"],
            np.concatenate([left_view["momentum"], right_view["momentum"]], axis=0),
        )
        np.testing.assert_array_equal(
            result.fields["sector"].levels,
            left.fields["sector"].levels,
        )
        np.testing.assert_array_equal(
            result.fields["exposures"].third_axis_groups,
            left.fields["exposures"].third_axis_groups,
        )

    def test_concat_empty_input_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            concat([])

    def test_concat_rejects_non_panel_input(self):
        with pytest.raises(TypeError, match="AssetPanel"):
            concat([_make_panel(), object()])

    def test_concat_rejects_single_panel_input(self):
        with pytest.raises(TypeError, match="single AssetPanel"):
            concat(_make_panel())

    def test_concat_requires_identical_assets(self):
        left = _make_panel(
            fields={"x": np.ones((N_OBS, 2))},
            assets=np.array(["A", "B"]),
        )
        right = _make_panel(
            fields={"x": np.ones((N_OBS, 2))},
            assets=np.array(["A", "C"]),
        )

        with pytest.raises(ValueError, match="identical assets"):
            concat([left, right])

    def test_concat_requires_same_field_names_and_order(self):
        left = _make_panel(fields={"x": np.ones((N_OBS, N_ASSETS))})
        right = _make_panel(fields={"y": np.ones((N_OBS, N_ASSETS))})

        with pytest.raises(ValueError, match="same fields"):
            concat([left, right])

    def test_concat_requires_same_field_type(self):
        left = _make_full_panel()
        right = _make_full_panel()
        right.fields["momentum"] = FieldCategorical(
            np.zeros((N_OBS, N_ASSETS), dtype=np.int32),
            levels=["zero"],
        )

        with pytest.raises(TypeError, match="Field 'momentum'"):
            concat([left, right])

    def test_concat_requires_same_field_dtype(self):
        left = _make_panel(fields={"x": np.ones((N_OBS, N_ASSETS), dtype=np.float32)})
        right = _make_panel(fields={"x": np.ones((N_OBS, N_ASSETS), dtype=np.float64)})

        with pytest.raises(TypeError, match="dtype"):
            concat([left, right])

    def test_concat_requires_matching_inactive_policy(self):
        left = _make_panel(fields={"x": np.ones((N_OBS, N_ASSETS))})
        right = _make_panel(
            fields={
                "x": Field2D(
                    np.ones((N_OBS, N_ASSETS)),
                    inactive_policy=InactivePolicy.IGNORE,
                )
            }
        )

        with pytest.raises(ValueError, match="inactive_policy"):
            concat([left, right])

    def test_concat_requires_matching_categorical_levels(self):
        left = _make_full_panel()
        right = _make_full_panel()
        right.fields["sector"] = FieldCategorical(
            right["sector"],
            levels=["Tech", "Health", "Other"],
        )

        with pytest.raises(ValueError, match="different levels"):
            concat([left, right])

    def test_concat_requires_matching_3d_metadata(self):
        left = _make_full_panel()
        right = _make_full_panel()
        right.fields["exposures"] = Field3D(
            right["exposures"],
            third_axis_name="factor",
            third_axis_labels=["mkt", "size", "quality"],
            third_axis_groups=["market", "style", "style"],
        )

        with pytest.raises(ValueError, match="third_axis_labels"):
            concat([left, right])

    def test_concat_requires_matching_3d_axis_name(self):
        left = _make_full_panel()
        right = _make_full_panel()
        right.fields["exposures"] = Field3D(
            right["exposures"],
            third_axis_name="characteristic",
            third_axis_labels=["mkt", "size", "value"],
            third_axis_groups=["market", "style", "style"],
        )

        with pytest.raises(ValueError, match="different third_axis_name"):
            concat([left, right])

    def test_concat_verify_observations_rejects_duplicates(self):
        left = _make_panel(observations=np.arange(N_OBS))
        right = _make_panel(observations=np.arange(N_OBS))

        with pytest.raises(ValueError, match="duplicate"):
            concat([left, right], verify_observations=True)


class TestPersistence:
    @pytest.mark.parametrize("mmap_mode", [None, "r"])
    def test_numeric_asset_names_require_migration(self, tmp_path, mmap_mode):
        panel = _make_panel()
        path = tmp_path / "panel"
        panel.save(path)
        numeric_names = np.arange(panel.n_assets)
        # Reproduce the asset labels of a panel saved by an earlier version.
        np.save(path / "assets.npy", numeric_names)
        with pytest.raises(ValueError, match="assets must contain only strings"):
            AssetPanel.load(path, mmap_mode=mmap_mode)

        np.save(path / "assets.npy", numeric_names.astype(str))
        restored = AssetPanel.load(path, mmap_mode=mmap_mode)
        np.testing.assert_array_equal(restored.asset_names, numeric_names.astype(str))
        np.testing.assert_array_equal(restored["x"], panel["x"])

    @pytest.mark.parametrize("field_name", ["momentum", "sector", "exposures"])
    @pytest.mark.parametrize("overwrite", [False, True])
    def test_save_rejects_case_colliding_fields(self, tmp_path, field_name, overwrite):
        """Reject ambiguous payload and metadata paths before changing the destination."""
        panel = _make_full_panel()
        other = panel.fields[field_name].copy(deep=True)
        # Distinct payloads or category labels expose both data and metadata aliases.
        if isinstance(other, FieldCategorical):
            other.levels = other.levels[::-1].copy()
        else:
            other.values += 1
        panel[field_name.upper()] = other
        original = panel.copy(deep=True)
        path = tmp_path / "parent" / "panel"
        previous = _make_full_panel()
        before = {}
        if overwrite:
            previous.save(path)
            before = {
                file.relative_to(path): file.read_bytes()
                for file in path.rglob("*")
                if file.is_file()
            }

        with pytest.raises(ValueError, match="unique ignoring case") as error:
            panel.save(path, overwrite=overwrite)

        assert repr(field_name) in str(error.value)
        assert repr(field_name.upper()) in str(error.value)
        _assert_panels_equal(panel, original)
        if overwrite:
            after = {
                file.relative_to(path): file.read_bytes()
                for file in path.rglob("*")
                if file.is_file()
            }
            assert after == before
            _assert_panels_equal(AssetPanel.load(path), previous)
        else:
            assert not path.parent.exists()

    @pytest.mark.parametrize("mmap_mode", [None, "r"])
    @pytest.mark.parametrize("overwrite", [False, True])
    def test_save_keeps_distinct_case_prefixed_fields(
        self, tmp_path, mmap_mode, overwrite
    ):
        """Keep distinct filenames and typed metadata on both save paths."""
        panel = _make_full_panel().rename(
            {
                "momentum": "Price",
                "sector": "price.levels",
                "exposures": "PRICE_exposures",
            }
        )
        path = tmp_path / "panel"
        if overwrite:
            _make_panel().save(path)

        panel.save(path, overwrite=overwrite)

        _assert_panels_equal(AssetPanel.load(path, mmap_mode=mmap_mode), panel)

    @pytest.mark.parametrize("destination", ["file", "directory", "saved_panel"])
    def test_case_colliding_fields_preserve_destination_errors(
        self, tmp_path, destination
    ):
        """Keep existing destination errors ahead of field-name validation."""
        path = tmp_path / "panel"
        if destination == "file":
            path.write_text("keep this file")
            expected_error, message = ValueError, "is a file"
        elif destination == "directory":
            path.mkdir()
            expected_error, message = ValueError, "not a saved AssetPanel"
        else:
            _make_panel().save(path)
            expected_error, message = FileExistsError, "overwrite=True"
        panel = _make_panel()
        panel["X"] = panel["x"].copy()

        with pytest.raises(expected_error, match=message):
            panel.save(path)

    def test_round_trip_preserves_values_and_metadata(self, tmp_path):
        observations = np.datetime64("2024-01-01") + np.arange(N_OBS)
        panel = _make_full_panel(observations=observations)

        panel.save(tmp_path / "panel")
        loaded = AssetPanel.load(tmp_path / "panel")

        _assert_panels_equal(loaded, panel)

    def test_round_trip_preserves_3d_field_without_groups(self, tmp_path):
        panel = _make_panel()
        panel["scenarios"] = Field3D(
            np.ones((N_OBS, N_ASSETS, 2)),
            third_axis_name="scenario",
            third_axis_labels=["base", "stress"],
        )

        panel.save(tmp_path / "panel")
        loaded = AssetPanel.load(tmp_path / "panel")

        assert loaded.fields["scenarios"].third_axis_groups is None
        np.testing.assert_array_equal(
            loaded.fields["scenarios"].third_axis_labels,
            ["base", "stress"],
        )

    def test_all_true_masks_are_omitted_from_disk(self, tmp_path):
        panel = _make_panel()

        panel.save(tmp_path / "panel")

        assert not (tmp_path / "panel" / "active_mask.npy").exists()
        assert not (tmp_path / "panel" / "estimation_mask.npy").exists()
        with open(tmp_path / "panel" / "_metadata.json", encoding="utf-8") as f:
            metadata = json.load(f)
        assert metadata["active_mask"] == "all_true"
        assert metadata["estimation_mask"] == "all_true"

    def test_nontrivial_masks_are_saved(self, tmp_path):
        panel = _make_full_panel()

        panel.save(tmp_path / "panel")

        assert (tmp_path / "panel" / "active_mask.npy").exists()
        assert (tmp_path / "panel" / "estimation_mask.npy").exists()

    def test_saved_arrays_load_without_pickle(self, tmp_path):
        _make_full_panel().save(tmp_path / "panel")

        for npy_file in (tmp_path / "panel").rglob("*.npy"):
            np.load(npy_file, allow_pickle=False)

    def test_save_load_keeps_object_labels_as_strings(self, tmp_path):
        panel = AssetPanel(
            fields={
                "sector": FieldCategorical(
                    np.array([[0, 1], [1, 0]], dtype=np.int32),
                    levels=np.array(["Tech", "Health"], dtype=object),
                ),
                "exposures": Field3D(
                    np.ones((2, 2, 2)),
                    third_axis_name="factor",
                    third_axis_labels=np.array(["mkt", "size"], dtype=object),
                    third_axis_groups=np.array(["market", "style"], dtype=object),
                ),
            },
            observations=np.array(["t0", "t1"], dtype=object),
            asset_names=np.array(["A", "B"], dtype=object),
        )

        panel.save(tmp_path / "panel")
        loaded = AssetPanel.load(tmp_path / "panel")

        assert loaded.observations.dtype != object
        assert loaded.asset_names.dtype != object
        assert loaded.fields["sector"].levels.dtype != object
        assert loaded.fields["exposures"].third_axis_labels.dtype != object
        assert loaded.fields["exposures"].third_axis_groups.dtype != object

        with open(tmp_path / "panel" / "_metadata.json", encoding="utf-8") as f:
            metadata = json.load(f)
        assert "observations_dtype" not in metadata
        assert "assets_dtype" not in metadata
        assert "levels_dtype" not in metadata["fields"]["sector"]
        assert "third_axis_labels_dtype" not in metadata["fields"]["exposures"]
        assert "third_axis_groups_dtype" not in metadata["fields"]["exposures"]

    def test_selective_load_loads_requested_fields_and_metadata(self, tmp_path):
        panel = _make_full_panel()
        panel.save(tmp_path / "panel")

        loaded_sector = AssetPanel.load(tmp_path / "panel", fields=["sector"])
        loaded_exposures = AssetPanel.load(tmp_path / "panel", fields=["exposures"])
        loaded_ordered = AssetPanel.load(
            tmp_path / "panel",
            fields=["exposures", "sector"],
        )

        assert set(loaded_sector.fields) == {"sector"}
        assert isinstance(loaded_sector.fields["sector"], FieldCategorical)
        np.testing.assert_array_equal(
            loaded_sector.fields["sector"].levels,
            panel.fields["sector"].levels,
        )
        assert set(loaded_exposures.fields) == {"exposures"}
        assert isinstance(loaded_exposures.fields["exposures"], Field3D)
        assert loaded_exposures.fields["exposures"].third_axis_name == "factor"
        assert list(loaded_ordered.fields) == ["exposures", "sector"]

    def test_load_unknown_field_raises(self, tmp_path):
        _make_panel().save(tmp_path / "panel")

        with pytest.raises(KeyError, match="not found"):
            AssetPanel.load(tmp_path / "panel", fields=["missing"])

    def test_load_missing_metadata_raises(self, tmp_path):
        (tmp_path / "not_panel").mkdir()

        with pytest.raises(FileNotFoundError, match="Not a saved AssetPanel"):
            AssetPanel.load(tmp_path / "not_panel")

    def test_overwrite_behavior(self, tmp_path):
        panel = _make_panel()
        panel.save(tmp_path / "panel")

        with pytest.raises(FileExistsError, match="overwrite=True"):
            panel.save(tmp_path / "panel")

        panel.save(tmp_path / "panel", overwrite=True)
        _assert_panels_equal(AssetPanel.load(tmp_path / "panel"), panel)

    def test_refuses_non_panel_directory_and_file_path(self, tmp_path):
        directory = tmp_path / "directory"
        directory.mkdir()
        (directory / "file.txt").write_text("hello")
        file_path = tmp_path / "file.txt"
        file_path.write_text("hello")

        with pytest.raises(ValueError, match="not a saved AssetPanel"):
            _make_panel().save(directory)

        with pytest.raises(ValueError, match="is a file"):
            _make_panel().save(file_path)

    def test_load_with_read_only_mmap(self, tmp_path):
        panel = _make_full_panel()
        panel.save(tmp_path / "panel")

        loaded = AssetPanel.load(tmp_path / "panel", mmap_mode="r")

        np.testing.assert_array_equal(loaded["momentum"], panel["momentum"])
        with pytest.raises(
            (TypeError, ValueError), match="assignment destination is read-only"
        ):
            loaded["momentum"][0, 0] = 999.0

    def test_save_load_preserves_inactive_policy(self, tmp_path):
        panel = _make_panel(
            fields={
                "weights": Field2D(
                    np.ones((N_OBS, N_ASSETS)),
                    inactive_policy=InactivePolicy.ZERO,
                ),
                "raw": Field2D(
                    np.ones((N_OBS, N_ASSETS)),
                    inactive_policy=InactivePolicy.IGNORE,
                ),
            }
        )

        panel.save(tmp_path / "panel")
        loaded = AssetPanel.load(tmp_path / "panel")

        assert loaded.fields["weights"].inactive_policy == InactivePolicy.ZERO
        assert loaded.fields["raw"].inactive_policy == InactivePolicy.IGNORE

    def test_metadata_content_uses_new_field_types(self, tmp_path):
        panel = _make_full_panel()

        panel.save(tmp_path / "panel")
        with open(tmp_path / "panel" / "_metadata.json", encoding="utf-8") as f:
            metadata = json.load(f)

        assert metadata["version"] == 1
        assert metadata["fields"]["momentum"]["type"] == "Field2D"
        assert metadata["fields"]["momentum"]["inactive_policy"] == "missing"
        assert metadata["fields"]["sector"]["type"] == "FieldCategorical"
        assert metadata["fields"]["sector"]["inactive_policy"] == "missing"
        assert metadata["fields"]["exposures"]["type"] == "Field3D"
        assert metadata["fields"]["exposures"]["inactive_policy"] == "missing"
        assert metadata["fields"]["exposures"]["third_axis_name"] == "factor"


class TestEdgeCases:
    def test_decode_categorical_field_rejects_non_categorical(self):
        panel = _make_full_panel()

        with pytest.raises(TypeError, match="Field 'momentum' is not categorical"):
            panel.decode_categorical_field("momentum")

    def test_view_requires_owner(self):
        with pytest.raises(ValueError, match="AssetPanelView requires an owner"):
            AssetPanelView(owner=None)

    def test_view_default_selector_selects_all_observations(self):
        panel = _make_panel()

        view = AssetPanelView(owner=panel)

        assert view.observation_selector == slice(None)
        assert view.n_observations == N_OBS
        np.testing.assert_array_equal(view["x"], panel["x"])

    def test_isel_negative_integer_selector_counts_from_end(self):
        panel = _make_panel()

        view = panel.isel(observations=-1)

        assert view.n_observations == 1
        np.testing.assert_array_equal(view["x"], panel["x"][[-1]])
        np.testing.assert_array_equal(view.observations, [N_OBS - 1])

    def test_sel_3d_group_scalar_and_slice_selectors(self):
        panel = _make_full_panel()

        by_scalar = panel.sel_3d("exposures", groups="market")
        np.testing.assert_array_equal(by_scalar, panel["exposures"][:, :, [0]])

        by_slice = panel.sel_3d("exposures", groups=slice("style", "style"))
        np.testing.assert_array_equal(by_slice, panel["exposures"][:, :, 1:])

    def test_observations_must_be_1d(self):
        with pytest.raises(ValueError, match="observations must be a 1D array"):
            _make_panel(observations=np.arange(N_OBS).reshape(N_OBS, 1))

    def test_assets_must_be_1d(self):
        with pytest.raises(ValueError, match="assets must be a 1D array"):
            _make_panel(assets=ASSETS.reshape(2, 2))

    def test_delitem_unknown_field_raises_key_error(self):
        panel = _make_panel()

        with pytest.raises(KeyError, match="missing"):
            del panel["missing"]

    def test_sel_observations_only_returns_view(self):
        panel = _make_panel()

        view = panel.sel(observations=[1, 3])

        assert isinstance(view, AssetPanelView)
        assert view.n_observations == 2
        np.testing.assert_array_equal(view["x"], panel["x"][[1, 3]])

    def test_rename_without_mapping_is_a_noop(self):
        panel = _make_panel()

        assert panel.rename() is panel
        assert list(panel.fields) == ["x"]

    def test_info_without_active_mask_falls_back_to_total_statistics(self):
        panel = _make_full_panel()
        panel["momentum"][~panel.active_mask] = np.nan
        # Exercise the defensive path used when no active mask is available.
        panel.active_mask = None

        report = panel.info()

        assert "Active Mask" in report
        assert "Not set." in report
        assert "Field Coverage" in report
        assert "Categorical Fields" in report
        momentum_line = next(
            line for line in report.splitlines() if line.strip().startswith("momentum")
        )
        # Without an active mask the "in Active Mask" column equals the total
        # column and no asset can be flagged as fully missing.
        columns = momentum_line.split()
        assert columns[2] == columns[3]
        assert columns[-1] == "0"

    def test_info_without_2d_fields_omits_missing_summary(self):
        panel = _make_full_panel()
        del panel.fields["momentum"]
        del panel.fields["sector"]

        report = panel.info()

        assert "Fields        : 1" in report
        assert "Missing       :" not in report

    def test_info_with_empty_active_mask_reports_zero_active_missing(self):
        panel = _make_full_panel()
        panel.active_mask = np.zeros_like(panel.active_mask)

        report = panel.info()

        assert "Missing       : 7.5% total, 0.0% in Active Mask" in report

    def test_info_truncates_long_categorical_level_lists(self):
        panel = _make_panel()
        levels = [f"L{i}" for i in range(8)]
        panel["sector"] = FieldCategorical(
            np.zeros((N_OBS, N_ASSETS), dtype=np.int64), levels=levels
        )

        report = panel.info()

        assert "< 10 :  8 levels  (L0, L1, L2, L3, ... +4 more)" in report

    def test_info_formats_datetime_observation_range(self):
        observations = np.datetime64("2024-01-01") + np.arange(N_OBS)
        panel = _make_full_panel(observations=observations)

        report = panel.info()

        assert "(2024-01-01 -> 2024-01-20)" in report

    def test_info_formats_single_observation(self):
        panel = AssetPanel(
            fields={"x": np.ones((1, 2))},
            observations=[7],
            asset_names=["A", "B"],
        )

        assert "Observations  : 1  (7)" in panel.info()

    def test_format_observation_range_empty_returns_empty_string(self):
        assert _format_observation_range(np.array([])) == ""

    @pytest.mark.parametrize(
        "observations, expected",
        [
            (np.array(["2020-01-01", "2020-01-03"]), "  (2020-01-01 -> 2020-01-03)"),
            (np.array([3, 9]), "  (3 -> 9)"),
            (np.array(["start", "end"]), "  (start -> end)"),
            (np.array([True, False]), "  (True -> False)"),
            (np.array(["99999999999999999999", "1"]), "  (99999999999999999999 -> 1)"),
        ],
        ids=["dates", "integers", "unparseable-strings", "booleans", "out-of-bounds"],
    )
    def test_format_observation_range(self, observations, expected):
        assert _format_observation_range(observations) == expected

    def test_format_observation_range_does_not_swallow_unrelated_errors(
        self, monkeypatch
    ):
        def broken_timestamp(value):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(pd, "Timestamp", broken_timestamp)
        with pytest.raises(RuntimeError, match="unexpected"):
            _format_observation_range(np.array(["2020-01-01", "2020-01-03"]))

    def test_load_rejects_newer_format_version(self, tmp_path):
        _make_panel().save(tmp_path / "panel")
        metadata_path = tmp_path / "panel" / "_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["version"] = 3
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(
            ValueError,
            match=f"Unsupported AssetPanel format version {metadata['version']}",
        ):
            AssetPanel.load(tmp_path / "panel")

    def test_load_rejects_unknown_field_type(self, tmp_path):
        _make_panel().save(tmp_path / "panel")
        metadata_path = tmp_path / "panel" / "_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["fields"]["x"]["type"] = "Field4D"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(ValueError, match="Unsupported field type 'Field4D'"):
            AssetPanel.load(tmp_path / "panel")

    def test_estimation_mask_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="estimation_mask must have shape"):
            AssetPanel(
                fields={"x": np.ones((N_OBS, N_ASSETS))},
                observations=OBSERVATIONS.copy(),
                asset_names=ASSETS.copy(),
                estimation_mask=np.ones((N_OBS, N_ASSETS + 1), dtype=np.bool_),
            )

    def test_active_mask_dtype_mismatch_raises(self):
        with pytest.raises(ValueError, match="active_mask must have dtype bool"):
            AssetPanel(
                fields={"x": np.ones((N_OBS, N_ASSETS))},
                observations=OBSERVATIONS.copy(),
                asset_names=ASSETS.copy(),
                active_mask=np.ones((N_OBS, N_ASSETS), dtype=np.int64),
            )

    def test_mask_invariants_reject_estimation_outside_active(self):
        panel = _make_full_panel()
        # Bypass the subset enforcement to check the invariant guard itself.
        panel.estimation_mask = np.ones((N_OBS, N_ASSETS), dtype=np.bool_)

        with pytest.raises(
            ValueError, match="estimation_mask must be a subset of active_mask"
        ):
            panel._validate_masks_invariants()

    def test_edit_masks_applies_zero_and_missing_policies_to_3d_fields(self):
        panel = _make_panel()
        panel["zero_3d"] = Field3D(
            np.ones((N_OBS, N_ASSETS, 2)),
            third_axis_name="k",
            third_axis_labels=["a", "b"],
            inactive_policy=InactivePolicy.ZERO,
        )
        panel["missing_3d"] = Field3D(
            np.ones((N_OBS, N_ASSETS, 2)),
            third_axis_name="k",
            third_axis_labels=["a", "b"],
        )

        with panel.edit_masks():
            panel.active_mask[0, 0] = False

        assert (panel["zero_3d"][0, 0] == 0).all()
        assert (panel["zero_3d"][1:] == 1).all()
        assert np.isnan(panel["missing_3d"][0, 0]).all()
        assert (panel["missing_3d"][1:] == 1).all()

    def test_fill_rejects_non_floating_field2d(self):
        panel = _make_panel()
        panel["count"] = Field2D(
            np.ones((N_OBS, N_ASSETS), dtype=np.int64),
            inactive_policy=InactivePolicy.IGNORE,
        )

        with pytest.raises(TypeError, match="ffill only supports floating Field2D"):
            panel.ffill("count")
        with pytest.raises(TypeError, match="bfill only supports floating Field2D"):
            panel.bfill("count")

    def test_concat_requires_consistent_3d_groups_presence(self):
        left = _make_full_panel()
        right = _make_full_panel()
        right.fields["exposures"] = Field3D(
            right["exposures"],
            third_axis_name="factor",
            third_axis_labels=["mkt", "size", "value"],
        )

        with pytest.raises(ValueError, match="inconsistent third_axis_groups"):
            concat([left, right])
        with pytest.raises(ValueError, match="inconsistent third_axis_groups"):
            concat([right, left])

    def test_concat_requires_matching_3d_groups(self):
        left = _make_full_panel()
        right = _make_full_panel()
        right.fields["exposures"] = Field3D(
            right["exposures"],
            third_axis_name="factor",
            third_axis_labels=["mkt", "size", "value"],
            third_axis_groups=["market", "style", "quality"],
        )

        with pytest.raises(ValueError, match="different third_axis_groups"):
            concat([left, right])

    def test_try_as_contiguous_slice_rejects_non_1d(self):
        assert _try_as_contiguous_slice(np.zeros((2, 2), dtype=np.intp)) is None

    def test_compose_observation_selectors_with_integer_inner_selector(self):
        composed = _compose_observation_selectors(
            np.array([4, 6, 8]), 1, total_length=10
        )

        assert composed == slice(6, 7)

    def test_normalize_positional_selector_none_selects_all(self):
        assert _normalize_positional_selector(length=5, selector=None) == slice(None)

    def test_fill_2d_without_mask_matches_pandas(self):
        values = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, np.nan]])

        ffilled = _fill_2d(values, method="ffill", limit=None, mask=None)
        bfilled = _fill_2d(values, method="bfill", limit=1, mask=None)

        np.testing.assert_array_equal(ffilled, pd.DataFrame(values).ffill().to_numpy())
        np.testing.assert_array_equal(
            bfilled, pd.DataFrame(values).bfill(limit=1).to_numpy()
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_align_active_mask_uses_all_field3d_components(bad):
    values = np.ones((4, 2, 3))
    values[:2, 0, 1] = bad
    # Later missing data must not remove an already-active observation.
    values[3, 0, 0] = bad
    panel = AssetPanel(
        fields={
            "f": Field3D(
                values, third_axis_name="factor", third_axis_labels=["x", "y", "z"]
            )
        },
        observations=np.arange(4),
        asset_names=["A", "B"],
    )
    assert panel.align_active_mask_to("f") == 2
    np.testing.assert_array_equal(panel.active_mask[:, 0], [False, False, True, True])
    assert panel.active_mask[:, 1].all()


def test_load_rejects_misaligned_array_fields(tmp_path):
    panel = AssetPanel(
        fields={"x": np.ones((4, 1)), "y": np.ones((4, 1))},
        observations=np.arange(4),
        asset_names=["A"],
    )
    panel.save(tmp_path / "panel")
    path = tmp_path / "panel" / "fields" / "y.npy"
    np.save(path, np.load(path, allow_pickle=False)[:2], allow_pickle=False)
    with pytest.raises(ValueError, match="observations"):
        AssetPanel.load(tmp_path / "panel", mmap_mode="r")


def test_panel_sklearn_indexing():
    panel = _make_panel()
    for source in [panel, panel[:10]]:
        selected = _safe_indexing(source, [2, 0, 2])
        np.testing.assert_array_equal(
            selected.observations, source.observations[[2, 0, 2]]
        )
        np.testing.assert_array_equal(
            source[1, ...].observations, source.observations[1:2]
        )
        for rows in [
            None,
            (None, ...),
            (slice(None), slice(None)),
            (..., [0]),
            ([0], ..., ...),
        ]:
            with pytest.raises(TypeError):
                source[rows]


def test_unsigned_positional_indices_do_not_wrap():
    panel = _make_panel()
    for source in [panel, panel[:10]]:
        selected = source[np.array([2, 0], dtype=np.uint64)]
        np.testing.assert_array_equal(
            selected.observations, source.observations[[2, 0]]
        )
        with pytest.raises(IndexError, match="out of bounds"):
            source[np.array([np.iinfo(np.uint64).max], dtype=np.uint64)]
