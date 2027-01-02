import numpy as np
import pytest

from skfolio.exceptions import (
    DuplicateGroupsError,
    EquationToMatrixError,
    FactorNotFoundError,
    GroupNotFoundError,
)
from skfolio.utils.equations import (
    _COMPARISON_OPERATORS,
    _build_name_trie,
    _matching_array,
    _matching_array_with_factors,
    _split_equation_string,
    _string_to_equation,
    _validate_factor_names_and_families,
    equations_to_matrix,
    group_cardinalities_to_matrix,
)


@pytest.fixture
def groups():
    groups = np.array(
        [["a", "a", "b", "b"], ["c", "c", "j", "c"], ["d", "e", "d", "e"]]
    )
    return groups


@pytest.fixture
def group_cardinalities():
    group_cardinalities = {"a": 2, "b": 3, "e": 4}
    return group_cardinalities


@pytest.fixture
def factor_groups():
    """Factor groups with factor names and factor families."""
    return np.array(
        [
            ["Momentum", "Value", "Size"],  # factor names
            ["style", "style", "style"],  # factor families
        ]
    )


@pytest.fixture
def loading_matrix():
    """Loading matrix of shape (n_assets=4, n_factors=3)."""
    return np.array(
        [
            [0.5, 0.2, -0.1],  # asset 0
            [0.3, 0.4, 0.2],  # asset 1
            [-0.2, 0.1, 0.5],  # asset 2
            [0.1, -0.3, 0.3],  # asset 3
        ]
    )


def test_split_equation_string():
    for op in _COMPARISON_OPERATORS:
        for c in ["", " ", "   "]:
            string = "left" + c + op + c + "right"
            res = _split_equation_string(string)
            assert len(res) == 3


def test_split_equation_string_error():
    with pytest.raises(
        EquationToMatrixError, match="must contain a comparison operator"
    ):
        _split_equation_string("a*b")

    with pytest.raises(
        EquationToMatrixError, match="> is an invalid comparison operator"
    ):
        _split_equation_string("a>3")

    with pytest.raises(
        EquationToMatrixError, match="< is an invalid comparison operator"
    ):
        _split_equation_string("a<3")


def test_split_equation_string_chained_comparison_error():
    with pytest.raises(EquationToMatrixError, match="only one comparison"):
        _split_equation_string("a <= b <= c")


def test_string_to_equation():
    string = "-5 - 3.5 * a + b - 2*c + 2 <= -1 + e*2.1 + f +6.5"
    groups = np.array([["a", "b", "c", "e", "f"]])
    left, right, is_inequality = _string_to_equation(
        groups=groups, string=string, sum_to_one=False
    )
    np.testing.assert_array_almost_equal(left, np.array([-3.5, 1.0, -2.0, -2.1, -1.0]))
    assert is_inequality is True
    assert right == 8.5

    string = "5 - 3.5 * a + a - c*2 + 2 +f >= -1 + e*2.1 + f +6.5"
    groups = np.array([["a", "a", "c", "e", "f"]])
    left, right, is_inequality = _string_to_equation(
        groups=groups, string=string, sum_to_one=False
    )
    assert is_inequality is True
    np.testing.assert_array_almost_equal(left, np.array([2.5, 2.5, 2, 2.1, 0]))
    assert right == 1.5

    string = "5 - 3.5 * a + a - c*2 + 2 +f == -1 + e*2.1 + f +6.5"
    groups = np.array([["a", "a", "c", "e", "f"]])
    left, right, is_inequality = _string_to_equation(
        groups=groups, string=string, sum_to_one=False
    )
    assert is_inequality is False
    np.testing.assert_array_almost_equal(left, np.array([-2.5, -2.5, -2, -2.1, 0]))
    assert right == -1.5

    string = "a <= 1e-3"
    groups = np.array([["a", "b"]])
    left, right, is_inequality = _string_to_equation(
        groups=groups, string=string, sum_to_one=False
    )
    assert is_inequality is True
    np.testing.assert_array_almost_equal(left, np.array([1.0, 0.0]))
    assert right == pytest.approx(1e-3)


def test_string_to_equation_hyphenated_names():
    groups = np.array([["a-b", "a", "b"]])
    left, right, is_inequality = _string_to_equation(
        groups=groups, string="a-b == 0", sum_to_one=False
    )
    assert is_inequality is False
    np.testing.assert_array_almost_equal(left, np.array([1.0, 0.0, 0.0]))
    assert right == pytest.approx(0.0)

    left, right, is_inequality = _string_to_equation(
        groups=groups, string="a - b == 0", sum_to_one=False
    )
    assert is_inequality is False
    np.testing.assert_array_almost_equal(left, np.array([0.0, 1.0, -1.0]))
    assert right == pytest.approx(0.0)


@pytest.mark.parametrize("equation", ["* a <= 1", "2 * <= 1"])
def test_string_to_equation_rejects_misplaced_multiplication(equation):
    with pytest.raises(EquationToMatrixError, match="wrongly positioned"):
        _string_to_equation(
            groups=np.array([["a"]]),
            string=equation,
            sum_to_one=False,
        )


@pytest.mark.parametrize(
    "equation,expected_left,expected_right",
    [
        # Consecutive signs multiply.
        ("SPX - -0.1 <= 0.3", [1.0, 0.0], 0.2),
        ("SPX - +0.1 <= 0.3", [1.0, 0.0], 0.4),
        ("SPX + -0.1 <= 0.3", [1.0, 0.0], 0.4),
        ("SPX + +0.1 <= 0.3", [1.0, 0.0], 0.2),
        ("- -SPX <= 0.3", [1.0, 0.0], 0.3),
        ("Equity - -0.5 * Bond >= 0", [-1.0, -0.5], 0.0),
        ("Equity - -Bond <= 1", [1.0, 1.0], 1.0),
        # Single signs.
        ("SPX + 0.1 <= 0.3", [1.0, 0.0], 0.2),
        ("SPX - 0.1 <= 0.3", [1.0, 0.0], 0.4),
        ("Equity + 0.5 * Bond >= 0", [-1.0, -0.5], 0.0),
        ("Equity - 0.5 * Bond >= 0", [-1.0, 0.5], 0.0),
    ],
)
def test_string_to_equation_consecutive_signs(equation, expected_left, expected_right):
    groups = np.array([["SPX", "TLT"], ["Equity", "Bond"]])
    left, right, is_inequality = _string_to_equation(
        groups=groups, string=equation, sum_to_one=False
    )
    assert is_inequality is True
    np.testing.assert_array_almost_equal(left, np.array(expected_left))
    assert right == pytest.approx(expected_right)


def test_matching_array(groups):
    arr = _matching_array(values=groups, key="a", sum_to_one=False)

    assert np.array_equal(arr, np.array([1.0, 1.0, 0.0, 0.0]))

    arr = _matching_array(values=groups, key="e", sum_to_one=False)
    assert np.array_equal(arr, np.array([0.0, 1.0, 0.0, 1.0]))

    arr = _matching_array(values=groups, key="a", sum_to_one=True)

    assert np.array_equal(arr, np.array([0.5, 0.5, 0.0, 0.0]))


def test_matching_array_requires_two_dimensional_values():
    with pytest.raises(ValueError, match="must be a 2D array"):
        _matching_array(values=np.array(["a", "b"]), key="a", sum_to_one=False)


def test_name_trie_ignores_empty_names():
    assert _build_name_trie({""}) == {}


def test_equations_to_matrix_inequality(groups):
    equations = ["a <= 2 * b ", "a <= 1.2", "3*c >= 0", "d >= 3 ", " e >=  .5*d"]
    a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(groups=groups, equations=equations)
    assert len(a_eq) == 0
    assert len(b_eq) == 0
    np.testing.assert_array_almost_equal(
        a_ineq,
        np.array(
            [
                [1.0, 1.0, -2.0, -2.0],
                [1.0, 1.0, 0.0, 0.0],
                [-3.0, -3.0, 0.0, -3.0],
                [-1.0, 0.0, -1.0, 0.0],
                [0.5, -1.0, 0.5, -1.0],
            ]
        ),
    )

    np.testing.assert_array_almost_equal(b_ineq, np.array([0.0, 1.2, 0, -3.0, 0.0]))


def test_equations_to_matrix_equality(groups):
    equations = ["a == 2 * b ", "a = 1.2", "3*c = 0", "d == 3 ", " e ==  .5*d"]
    a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(groups=groups, equations=equations)
    assert len(a_ineq) == 0
    assert len(b_ineq) == 0
    np.testing.assert_array_almost_equal(
        a_eq,
        np.array(
            [
                [1.0, 1.0, -2.0, -2.0],
                [1.0, 1.0, 0.0, 0.0],
                [3.0, 3.0, 0.0, 3.0],
                [1.0, 0.0, 1.0, 0.0],
                [-0.5, 1.0, -0.5, 1.0],
            ]
        ),
    )

    np.testing.assert_array_almost_equal(b_eq, np.array([0.0, 1.2, 0, 3.0, 0.0]))


def test_equations_to_matrix_mix(groups):
    equations = ["a <= 2 * b ", "a = 1.2", "3*c = 0", "d == 3 ", " e >=  .5*d"]
    a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(groups=groups, equations=equations)

    np.testing.assert_array_almost_equal(
        a_eq,
        np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [3.0, 3.0, 0.0, 3.0],
                [1.0, 0.0, 1.0, 0.0],
            ]
        ),
    )

    np.testing.assert_array_almost_equal(b_eq, np.array([1.2, 0, 3.0]))

    np.testing.assert_array_almost_equal(
        a_ineq,
        np.array(
            [
                [1.0, 1.0, -2.0, -2.0],
                [0.5, -1.0, 0.5, -1.0],
            ]
        ),
    )

    np.testing.assert_array_almost_equal(b_ineq, np.array([0.0, 0.0]))


def test_equations_to_matrix_error(groups):
    for c in [["a == "], ["a <= 2*bb"], ["a <= 2*b*c"]]:
        with pytest.raises(EquationToMatrixError, match="Wrong pattern encountered"):
            equations_to_matrix(groups=groups, equations=c)

    with pytest.raises(EquationToMatrixError, match="only one comparison"):
        equations_to_matrix(groups=groups, equations=["a <= b <= c"])


@pytest.mark.parametrize(
    "groups,equations,error",
    [
        (np.array(["a", "b"]), ["a <= 1"], "must be a 2D array"),
        (np.array([["a", "b"]]), np.array([["a <= 1"]]), "must be a 1D array"),
    ],
)
def test_equations_to_matrix_validates_input_dimensions(groups, equations, error):
    with pytest.raises(ValueError, match=error):
        equations_to_matrix(groups=groups, equations=equations)


def test_equations_to_matrix_duplicate_groups_error():
    groups = np.array(
        [["a", "a", "b", "b"], ["c", "a", "c", "a"], ["d", "e", "d", "e"]]
    )

    equations = ["a <= 2 * b ", "a <= 1.2", "d >= 3 ", " e >=  .5*d"]

    with pytest.raises(DuplicateGroupsError, match="'a' appear in two levels"):
        _ = equations_to_matrix(groups=groups, equations=equations)


def test_equations_to_matrix_numeric_group_labels():
    groups = np.array([["A", "B", "C"], [1, 1, 2]], dtype=object)
    _, _, a_ineq, b_ineq = equations_to_matrix(groups, ["1 <= 0.25"])

    np.testing.assert_array_equal(a_ineq, [[1.0, 1.0, 0.0]])
    np.testing.assert_array_equal(b_ineq, [0.25])


def test_equations_to_matrix_normalized_label_collision():
    groups = np.array([["A", "B", "1"], [1, 1, 2]], dtype=object)
    with pytest.raises(DuplicateGroupsError, match="'1' appear in two levels"):
        equations_to_matrix(groups, ["1 <= 0.25"])


def test_equations_to_matrix_assets_without_group():
    groups = np.array([["A", "B", "C"], ["x", "x", ""], ["y", "z", ""]])
    _, _, a_ineq, b_ineq = equations_to_matrix(groups, ["x <= 0.6", "z + C <= 0.5"])

    np.testing.assert_array_equal(a_ineq, [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    np.testing.assert_array_equal(b_ineq, [0.6, 0.5])


def test_views():
    groups = np.array(
        [
            [
                "Health Care",
                "Health Care",
                "Utilities",
                "Industrials",
                "Financials",
                "Industrials",
                "Energy",
            ]
        ]
    )

    equations = [
        "Health Care - Financials == 0.03 ",
        "Industrials - Utilities== 0.04",
        "Energy = 0.06 ",
    ]
    a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
        groups=groups, equations=equations, sum_to_one=True
    )
    assert len(a_ineq) == 0
    assert len(b_ineq) == 0
    assert np.array_equal(
        a_eq,
        np.array(
            [
                [0.5, 0.5, 0.0, 0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.5, 0.0, 0.5, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    assert np.array_equal(b_eq, np.array([0.03, 0.04, 0.06]))


def test_equations_to_matrix_hyphenated_group_name():
    name = "Non-System-Specific Biopharmaceuticals"
    groups = np.array([[name, "Other"]])

    a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
        groups=groups,
        equations=[f"{name} == 0"],
    )

    np.testing.assert_array_almost_equal(a_eq, np.array([[1.0, 0.0]]))
    np.testing.assert_array_almost_equal(b_eq, np.array([0.0]))
    assert a_ineq.shape == (0, 2)
    assert b_ineq.shape == (0,)


def test_equations_to_matrix_large_hyphenated_asset_universe():
    names = [f"Asset-{i}" for i in range(5000)]
    groups = np.array([names])

    _, _, a_ineq, b_ineq = equations_to_matrix(
        groups=groups,
        equations=["Asset-4999 <= 1e-3"],
    )

    assert a_ineq.shape == (1, 5000)
    assert a_ineq[0, -1] == pytest.approx(1.0)
    assert a_ineq[0, :-1].sum() == pytest.approx(0.0)
    assert b_ineq[0] == pytest.approx(1e-3)


def test_group_cardinalities_to_matrix(groups, group_cardinalities):
    a, b = group_cardinalities_to_matrix(
        groups=groups, group_cardinalities=group_cardinalities
    )

    assert np.array_equal(
        a, np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]])
    )

    assert np.array_equal(b, np.array([2, 3, 4]))


def test_group_cardinalities_to_matrix_numeric_group_labels():
    a, b = group_cardinalities_to_matrix([[1, 1, 2]], {"1": 1})

    np.testing.assert_array_equal(a, [[1.0, 1.0, 0.0]])
    np.testing.assert_array_equal(b, [1])


def test_group_cardinalities_to_matrix_normalized_label_collision():
    groups = np.array([["A", "B", "1"], [1, 1, 2]], dtype=object)
    with pytest.raises(DuplicateGroupsError, match="'1' appear in two levels"):
        group_cardinalities_to_matrix(groups, {"1": 1})


def test_group_cardinalities_to_matrix_error(groups, group_cardinalities):
    with pytest.raises(GroupNotFoundError, match="Unable to find 'x' in groups"):
        _ = group_cardinalities_to_matrix(
            groups=groups, group_cardinalities={"x": 5}, raise_if_group_missing=True
        )


def test_group_cardinalities_to_matrix_missing_group_warning(groups):
    with pytest.warns(UserWarning, match="Unable to find 'x' in groups"):
        a, b = group_cardinalities_to_matrix(
            groups=groups,
            group_cardinalities={"x": 5},
            raise_if_group_missing=False,
        )

    assert a.shape == (0, groups.shape[1])
    assert b.shape == (0,)


class TestMatchingArrayWithFactors:
    """Tests for _matching_array_with_factors function."""

    def test_matching_asset_group(self, groups, loading_matrix, factor_groups):
        """Test matching an asset group returns binary selector."""
        arr = _matching_array_with_factors(
            groups=groups,
            key="a",
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        np.testing.assert_array_equal(arr, np.array([1.0, 1.0, 0.0, 0.0]))

    def test_matching_asset_group_sum_to_one(
        self, groups, loading_matrix, factor_groups
    ):
        """Test matching an asset group with sum_to_one=True."""
        arr = _matching_array_with_factors(
            groups=groups,
            key="a",
            sum_to_one=True,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        np.testing.assert_array_equal(arr, np.array([0.5, 0.5, 0.0, 0.0]))

    def test_matching_factor_name(self, groups, loading_matrix, factor_groups):
        """Test matching a factor name returns the loading vector."""
        arr = _matching_array_with_factors(
            groups=groups,
            key="Momentum",
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        # Should return the first column of loading_matrix (Momentum)
        np.testing.assert_array_almost_equal(arr, np.array([0.5, 0.3, -0.2, 0.1]))

    def test_matching_factor_family(self, groups, loading_matrix, factor_groups):
        """Test matching a factor family returns sum of all matching loading vectors."""
        arr = _matching_array_with_factors(
            groups=groups,
            key="style",
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        # Should return sum of all columns (all factors are 'style')
        expected = loading_matrix.sum(axis=1)
        np.testing.assert_array_almost_equal(arr, expected)

    def test_collision_raises_error(self, loading_matrix):
        """Test that collision between groups and factor_groups raises error."""
        groups = np.array([["Momentum", "Value", "Size", "Other"]])  # Collision!
        factor_groups = np.array([["Momentum", "Value", "Size"]])

        with pytest.raises(
            DuplicateGroupsError,
            match="'Momentum' exists in both groups and factor_groups",
        ):
            _matching_array_with_factors(
                groups=groups,
                key="Momentum",
                sum_to_one=False,
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_factor_without_loading_matrix_raises_error(self, groups, factor_groups):
        """Test that factor constraint without loading_matrix raises error."""
        with pytest.raises(
            FactorNotFoundError,
            match="Factor 'Momentum' found in factor_groups but loading_matrix is None",
        ):
            _matching_array_with_factors(
                groups=groups,
                key="Momentum",
                sum_to_one=False,
                loading_matrix=None,
                factor_groups=factor_groups,
            )

    def test_not_found_raises_error(self, groups, loading_matrix, factor_groups):
        """Test that unknown key raises GroupNotFoundError."""
        with pytest.raises(
            GroupNotFoundError,
            match="Unable to find 'Unknown' in groups or factor_groups",
        ):
            _matching_array_with_factors(
                groups=groups,
                key="Unknown",
                sum_to_one=False,
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_no_factor_groups_only_asset_groups(self, groups):
        """Test with no factor_groups - should work like original _matching_array."""
        arr = _matching_array_with_factors(
            groups=groups,
            key="a",
            sum_to_one=False,
            loading_matrix=None,
            factor_groups=None,
        )
        np.testing.assert_array_equal(arr, np.array([1.0, 1.0, 0.0, 0.0]))


class TestStringToEquationWithFactors:
    """Tests for _string_to_equation with factor constraints."""

    def test_factor_constraint(self, groups, loading_matrix, factor_groups):
        """Test parsing a factor constraint equation."""
        string = "Momentum <= 0.3"
        left, right, is_inequality = _string_to_equation(
            groups=groups,
            string=string,
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        # Momentum is column 0 of loading_matrix
        np.testing.assert_array_almost_equal(left, np.array([0.5, 0.3, -0.2, 0.1]))
        assert right == 0.3
        assert is_inequality is True

    def test_mixed_asset_and_factor_constraint(
        self, groups, loading_matrix, factor_groups
    ):
        """Test parsing an equation with both asset groups and factors."""
        string = "a + 2*Momentum <= 0.5"
        left, right, is_inequality = _string_to_equation(
            groups=groups,
            string=string,
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        # a: [1, 1, 0, 0] + 2 * Momentum: 2*[0.5, 0.3, -0.2, 0.1]
        expected = np.array([1.0, 1.0, 0.0, 0.0]) + 2 * np.array([0.5, 0.3, -0.2, 0.1])
        np.testing.assert_array_almost_equal(left, expected)
        assert right == 0.5
        assert is_inequality is True

    def test_factor_family_constraint(self, groups, loading_matrix, factor_groups):
        """Test parsing a factor family constraint equation."""
        string = "style == 0"
        left, right, is_inequality = _string_to_equation(
            groups=groups,
            string=string,
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )
        # style matches all factors, so sum of all loading columns
        expected = loading_matrix.sum(axis=1)
        np.testing.assert_array_almost_equal(left, expected)
        assert right == 0
        assert is_inequality is False

    def test_hyphenated_factor_constraint(self, groups, loading_matrix):
        """Test parsing a factor constraint whose name contains operators."""
        factor_groups = np.array(
            [
                ["Non-System-Specific Biopharmaceuticals", "Value", "Size"],
                ["industry", "style", "style"],
            ]
        )
        left, right, is_inequality = _string_to_equation(
            groups=groups,
            string="Non-System-Specific Biopharmaceuticals == 0",
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )

        np.testing.assert_array_almost_equal(left, loading_matrix[:, 0])
        assert right == pytest.approx(0.0)
        assert is_inequality is False

    def test_hyphenated_factor_family_constraint(self, groups, loading_matrix):
        """Test parsing a factor family whose name contains operators."""
        family = "Non-System-Specific Biopharmaceuticals"
        factor_groups = np.array(
            [
                ["industry_1", "Value", "Size"],
                [family, "style", "style"],
            ]
        )
        left, right, is_inequality = _string_to_equation(
            groups=groups,
            string=f"{family} == 0",
            sum_to_one=False,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )

        np.testing.assert_array_almost_equal(left, loading_matrix[:, 0])
        assert right == pytest.approx(0.0)
        assert is_inequality is False

    def test_self_named_singleton_factor_family(self, groups, loading_matrix):
        """Test that a singleton family can share its factor name."""
        factor_groups = np.array(
            [
                ["market", "Value", "Size"],
                ["market", "style", "style"],
            ]
        )
        a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
            groups=groups,
            equations=["market == 0"],
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )

        assert len(a_ineq) == 0
        assert len(b_ineq) == 0
        np.testing.assert_array_almost_equal(a_eq[0], loading_matrix[:, 0])
        assert b_eq[0] == pytest.approx(0.0)


class TestEquationsToMatrixWithFactors:
    """Tests for equations_to_matrix with factor constraints."""

    def test_factor_inequality_constraints(self, groups, loading_matrix, factor_groups):
        """Test factor inequality constraints."""
        equations = ["Momentum <= 0.3", "Value >= -0.1"]
        a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
            groups=groups,
            equations=equations,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )

        assert len(a_eq) == 0
        assert len(b_eq) == 0

        # Momentum <= 0.3
        np.testing.assert_array_almost_equal(a_ineq[0], np.array([0.5, 0.3, -0.2, 0.1]))
        assert b_ineq[0] == pytest.approx(0.3)

        # Value >= -0.1 becomes -Value <= 0.1
        np.testing.assert_array_almost_equal(
            a_ineq[1], -np.array([0.2, 0.4, 0.1, -0.3])
        )
        assert b_ineq[1] == pytest.approx(0.1)

    def test_factor_equality_constraints(self, groups, loading_matrix, factor_groups):
        """Test factor equality constraints."""
        equations = ["Momentum == 0", "Size = 0.2"]
        a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
            groups=groups,
            equations=equations,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )

        assert len(a_ineq) == 0
        assert len(b_ineq) == 0

        # Momentum == 0
        np.testing.assert_array_almost_equal(a_eq[0], np.array([0.5, 0.3, -0.2, 0.1]))
        assert b_eq[0] == pytest.approx(0.0)

        # Size = 0.2
        np.testing.assert_array_almost_equal(a_eq[1], np.array([-0.1, 0.2, 0.5, 0.3]))
        assert b_eq[1] == pytest.approx(0.2)

    def test_mixed_asset_and_factor_constraints(
        self, groups, loading_matrix, factor_groups
    ):
        """Test mixing asset group and factor constraints."""
        equations = ["a <= 0.5", "Momentum <= 0.3", "b == 0.4"]
        a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
            groups=groups,
            equations=equations,
            loading_matrix=loading_matrix,
            factor_groups=factor_groups,
        )

        # Equality: b == 0.4
        assert len(a_eq) == 1
        np.testing.assert_array_almost_equal(a_eq[0], np.array([0.0, 0.0, 1.0, 1.0]))
        assert b_eq[0] == pytest.approx(0.4)

        # Inequalities: a <= 0.5, Momentum <= 0.3
        assert len(a_ineq) == 2
        np.testing.assert_array_almost_equal(a_ineq[0], np.array([1.0, 1.0, 0.0, 0.0]))
        assert b_ineq[0] == pytest.approx(0.5)
        np.testing.assert_array_almost_equal(a_ineq[1], np.array([0.5, 0.3, -0.2, 0.1]))
        assert b_ineq[1] == pytest.approx(0.3)

    def test_backward_compatibility_no_factors(self, groups):
        """Test that equations_to_matrix works without factor parameters."""
        equations = ["a <= 0.5", "b == 0.4"]
        a_eq, _b_eq, a_ineq, _ = equations_to_matrix(
            groups=groups,
            equations=equations,
        )

        assert len(a_eq) == 1
        assert len(a_ineq) == 1
        np.testing.assert_array_almost_equal(a_eq[0], np.array([0.0, 0.0, 1.0, 1.0]))
        np.testing.assert_array_almost_equal(a_ineq[0], np.array([1.0, 1.0, 0.0, 0.0]))


class TestEquationsToMatrixFactorValidation:
    """Tests for validation errors in equations_to_matrix with factors."""

    def test_loading_matrix_wrong_shape_ndim(self, groups, factor_groups):
        """Test that 1D loading_matrix raises error."""
        loading_matrix = np.array([0.1, 0.2, 0.3])  # 1D instead of 2D
        with pytest.raises(ValueError, match="must be a 2D array"):
            equations_to_matrix(
                groups=groups,
                equations=["Momentum <= 0.3"],
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_loading_matrix_wrong_n_assets(self, groups, factor_groups):
        """Test that loading_matrix with wrong n_assets raises error."""
        # groups has 4 assets, but loading_matrix has 3 rows
        loading_matrix = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        with pytest.raises(ValueError, match="must have 4 rows"):
            equations_to_matrix(
                groups=groups,
                equations=["Momentum <= 0.3"],
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_factor_groups_without_loading_matrix(self, groups, factor_groups):
        """Test that factor_groups without loading_matrix raises error."""
        with pytest.raises(
            ValueError, match=r"loading_matrix.*must be provided.*factor_groups"
        ):
            equations_to_matrix(
                groups=groups,
                equations=["a <= 0.5"],
                loading_matrix=None,
                factor_groups=factor_groups,
            )

    def test_factor_groups_must_be_two_dimensional(self, groups, loading_matrix):
        with pytest.raises(ValueError, match="must be a 2D array"):
            equations_to_matrix(
                groups=groups,
                equations=["Momentum <= 0.3"],
                loading_matrix=loading_matrix,
                factor_groups=np.array(["Momentum", "Value", "Size"]),
            )

    def test_factor_groups_support_more_than_two_levels(self):
        groups = np.array([["A", "B"]])
        factor_groups = np.array(
            [
                ["F1", "F2"],
                ["style", "value"],
                ["primary", "secondary"],
            ]
        )

        a_eq, b_eq, a_ineq, b_ineq = equations_to_matrix(
            groups=groups,
            equations=["F1 == 0"],
            loading_matrix=np.eye(2),
            factor_groups=factor_groups,
        )

        np.testing.assert_array_equal(a_eq, [[1.0, 0.0]])
        np.testing.assert_array_equal(b_eq, [0.0])
        assert a_ineq.shape == (0, 2)
        assert b_ineq.shape == (0,)

    def test_factor_names_and_families_validation(self):
        with pytest.raises(ValueError, match=r"factor_names.*1D array"):
            _validate_factor_names_and_families(
                factor_names=np.array([["F1", "F2"]]),
                factor_families=None,
            )
        with pytest.raises(DuplicateGroupsError, match="must be unique"):
            _validate_factor_names_and_families(
                factor_names=np.array(["F1", "F1"]),
                factor_families=None,
            )
        with pytest.raises(ValueError, match=r"factor_families.*1D array"):
            _validate_factor_names_and_families(
                factor_names=np.array(["F1", "F2"]),
                factor_families=np.array([["style", "style"]]),
            )
        with pytest.raises(ValueError, match=r"shape.*must match"):
            _validate_factor_names_and_families(
                factor_names=np.array(["F1", "F2"]),
                factor_families=np.array(["style"]),
            )

    def test_factor_groups_loading_matrix_column_mismatch(self, groups):
        """Test that mismatched columns raises error."""
        loading_matrix = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
        factor_groups = np.array([["F1", "F2", "F3"]])  # 3 factors but 2 columns

        with pytest.raises(ValueError, match=r"columns.*must match"):
            equations_to_matrix(
                groups=groups,
                equations=["F1 <= 0.3"],
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_collision_between_groups_and_factor_groups(self, loading_matrix):
        """Test that collision between groups and factor_groups raises error."""
        groups = np.array([["Momentum", "Other1", "Other2", "Other3"]])
        factor_groups = np.array([["Momentum", "Value", "Size"]])

        with pytest.raises(
            DuplicateGroupsError,
            match="'Momentum' exists in both groups and factor_groups",
        ):
            equations_to_matrix(
                groups=groups,
                equations=["Momentum <= 0.3"],
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_factor_name_family_collision_requires_singleton(
        self, groups, loading_matrix
    ):
        """Test that factor/family collisions must be singleton families."""
        factor_groups = np.array(
            [
                ["market", "beta", "momentum"],
                ["style", "market", "market"],
            ]
        )

        with pytest.raises(DuplicateGroupsError, match="family contains"):
            equations_to_matrix(
                groups=groups,
                equations=["market == 0"],
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
            )

    def test_factor_constraint_raises_when_factor_not_found(
        self, groups, loading_matrix, factor_groups
    ):
        """Test that unknown factor in equation raises FactorNotFoundError."""
        with pytest.raises(
            GroupNotFoundError, match="the group or factor 'UnknownFactor' is missing"
        ):
            equations_to_matrix(
                groups=groups,
                equations=["UnknownFactor <= 0.3"],
                loading_matrix=loading_matrix,
                factor_groups=factor_groups,
                raise_if_group_missing=True,
            )
