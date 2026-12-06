"""Asset-name linear constraints when groups are an array."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from skfolio.exceptions import DuplicateGroupsError
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.prior import BasePrior, FactorModel, ReturnDistribution

_NAMES = ["AAPL", "MSFT", "NVDA", "XOM", "JPM"]
_GROUP_ROW = ["Tech", "Tech", "Tech", "Energy", "Fin"]
_ARRAY_GROUPS = [_GROUP_ROW]
_DICT_GROUPS = {
    "AAPL": ["Tech"],
    "MSFT": ["Tech"],
    "NVDA": ["Tech"],
    "XOM": ["Energy"],
    "JPM": ["Fin"],
}


def _returns() -> pd.DataFrame:
    """High NVDA volatility so a minimum-variance portfolio underweights it."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0, 0.01, size=(160, len(_NAMES)))
    returns[:, _NAMES.index("NVDA")] *= 8
    return pd.DataFrame(returns, columns=_NAMES)


def _messages(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(item.message) for item in caught]


def _fit(X, groups, linear_constraints, **params):
    model = MeanRisk(groups=groups, linear_constraints=linear_constraints, **params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X)
    return model.weights_, _messages(caught)


def test_array_groups_match_dict_for_asset_name_constraints():
    X = _returns()
    constraints = ["NVDA >= 0.30", "AAPL + MSFT <= 0.15"]
    unconstrained, _ = _fit(X, _ARRAY_GROUPS, ["Tech <= 1"])
    assert unconstrained[_NAMES.index("NVDA")] < 0.30
    assert unconstrained[0] + unconstrained[1] > 0.15

    array_weights, array_warnings = _fit(X, _ARRAY_GROUPS, constraints)
    dict_weights, dict_warnings = _fit(X, _DICT_GROUPS, constraints)
    unnamed_weights, unnamed_warnings = _fit(X, None, constraints)
    for messages in (array_warnings, dict_warnings, unnamed_warnings):
        assert not any("missing" in message for message in messages)

    np.testing.assert_allclose(array_weights, dict_weights, atol=1e-6)
    np.testing.assert_allclose(array_weights, unnamed_weights, atol=1e-6)
    assert array_weights[_NAMES.index("NVDA")] >= 0.30 - 1e-6
    assert array_weights[0] + array_weights[1] <= 0.15 + 1e-6
    np.testing.assert_almost_equal(array_weights.sum(), 1)

    # The group cap has to change the asset-only solution, then match the dict form.
    asset_only, _ = _fit(X, _ARRAY_GROUPS, ["NVDA >= 0.30"])
    assert asset_only[:3].sum() > 0.35
    capped, capped_warnings = _fit(X, _ARRAY_GROUPS, ["NVDA >= 0.30", "Tech <= 0.35"])
    dict_capped, dict_capped_warnings = _fit(
        X, _DICT_GROUPS, ["NVDA >= 0.30", "Tech <= 0.35"]
    )
    assert not any("missing" in message for message in capped_warnings)
    assert not any("missing" in message for message in dict_capped_warnings)
    assert capped[:3].sum() <= 0.35 + 1e-6
    assert not np.allclose(asset_only, capped, atol=1e-5)
    np.testing.assert_allclose(capped, dict_capped, atol=1e-6)


def test_asset_name_row_in_array_groups_is_not_duplicated():
    X = _returns()
    constraints = ["NVDA >= 0.30", "AAPL + MSFT <= 0.15"]
    groups = [_NAMES, _GROUP_ROW]
    weights, messages = _fit(X, groups, constraints)
    reference, _ = _fit(X, _ARRAY_GROUPS, constraints)

    assert weights[_NAMES.index("NVDA")] >= 0.30 - 1e-6
    assert weights[0] + weights[1] <= 0.15 + 1e-6
    assert not any("missing" in message for message in messages)
    np.testing.assert_allclose(weights, reference, atol=1e-6)


def test_overlapping_asset_and_group_label_keeps_the_group_meaning():
    """A group label that matches one ticker keeps the previous array behavior."""
    rng = np.random.default_rng(0)
    names = ["TECH", "B", "C"]
    returns = rng.normal(0.0, 0.01, size=(120, 3))
    returns[:, 0] *= 4
    X = pd.DataFrame(returns, columns=names)
    groups = [["TECH", "TECH", "OTHER"]]

    unconstrained, _ = _fit(X, groups, None)
    assert unconstrained[1] < 0.80
    assert unconstrained[0] + unconstrained[1] > 0.25

    group_weights, group_warnings = _fit(X, groups, ["TECH <= 0.25"])
    assert not any("missing" in message for message in group_warnings)
    assert abs(group_weights[0] + group_weights[1] - 0.25) <= 1e-6
    assert not np.allclose(group_weights, unconstrained, atol=1e-5)

    asset_weights, asset_warnings = _fit(X, groups, ["B >= 0.80"])
    assert any("'B'" in message and "missing" in message for message in asset_warnings)
    assert asset_weights[1] < 0.80
    np.testing.assert_allclose(asset_weights, unconstrained, atol=1e-6)

    both_weights, both_warnings = _fit(X, groups, ["TECH <= 0.25", "B >= 0.80"])
    assert any("'B'" in message and "missing" in message for message in both_warnings)
    assert not any(
        "TECH" in message and "missing" in message for message in both_warnings
    )
    assert both_weights[1] < 0.80
    np.testing.assert_allclose(both_weights, group_weights, atol=1e-6)

    with pytest.raises(DuplicateGroupsError, match="'TECH' appear in two levels"):
        _fit(
            X,
            {"TECH": "TECH", "B": "TECH", "C": "OTHER"},
            ["TECH <= 0.25"],
        )


def test_missing_names_still_warn_and_skip_with_array_groups():
    X = _returns()
    weights, messages = _fit(
        X,
        _ARRAY_GROUPS,
        ["NOT_AN_ASSET >= 0.90", "NVDA >= 0.30"],
    )
    assert any(
        "NOT_AN_ASSET" in message and "missing" in message for message in messages
    )
    assert not any("NVDA" in message and "missing" in message for message in messages)
    assert weights[_NAMES.index("NVDA")] >= 0.30 - 1e-6


def test_array_groups_without_column_names_still_skip_asset_constraints():
    X = _returns()
    weights, messages = _fit(X.to_numpy(), _ARRAY_GROUPS, ["NVDA >= 0.30"])
    named, _ = _fit(X, None, ["NVDA >= 0.30"])

    assert any("NVDA" in message and "missing" in message for message in messages)
    assert weights[_NAMES.index("NVDA")] < 0.30
    assert named[_NAMES.index("NVDA")] >= 0.30 - 1e-6


def test_named_investable_subset_honors_asset_constraints(
    nan_investable_test_data, fixed_return_distribution_prior
):
    X, mu, covariance, _ = nan_investable_test_data
    array_groups = [["g1", "g1", "g2", "g3"]]
    dict_groups = {"A": ["g1"], "B": ["g1"], "C": ["g2"], "D": ["g3"]}
    constraints = ["D >= 0.55", "g1 <= 0.40"]

    def fit(groups, linear_constraints):
        return _fit(
            X,
            groups,
            linear_constraints,
            prior_estimator=fixed_return_distribution_prior(
                mu=mu, covariance=covariance
            ),
        )

    free, _ = fit(array_groups, ["g1 <= 1"])
    assert free[3] < 0.55
    assert free[2] == 0.0

    array_weights, array_warnings = fit(array_groups, constraints)
    dict_weights, dict_warnings = fit(dict_groups, constraints)
    assert not any("missing" in message for message in array_warnings + dict_warnings)
    np.testing.assert_allclose(array_weights, dict_weights, atol=1e-6)
    assert array_weights[3] >= 0.55 - 1e-6
    assert array_weights[0] + array_weights[1] <= 0.40 + 1e-6
    assert array_weights[2] == 0.0
    np.testing.assert_almost_equal(array_weights.sum(), 1)

    held, messages = fit(array_groups, ["A >= 0.60", "C >= 0.50"])
    assert held[0] >= 0.60 - 1e-6
    assert held[2] == 0.0
    assert any("'C'" in message and "missing" in message for message in messages)
    assert not any("'A'" in message and "missing" in message for message in messages)

    # The non-investable name stays in the supplied asset row and is sliced away.
    workaround = [["A", "B", "C", "D"], ["g1", "g1", "g2", "g3"]]
    workaround_weights, workaround_warnings = fit(workaround, ["D >= 0.55"])
    assert workaround_weights[3] >= 0.55 - 1e-6
    assert workaround_weights[2] == 0.0
    assert not any("missing" in message for message in workaround_warnings)


def test_group_cardinality_ignores_added_asset_name_labels():
    X = _returns()
    weights, messages = _fit(
        X,
        _ARRAY_GROUPS,
        ["NVDA >= 0.30"],
        group_cardinalities={"Tech": 2, "NVDA": 1},
        solver="SCIP",
    )
    assert any("Unable to find 'NVDA' in groups" in message for message in messages)
    assert not any(
        "NVDA >= 0.30" in message and "missing" in message for message in messages
    )
    assert weights[_NAMES.index("NVDA")] >= 0.30 - 1e-6
    assert np.sum(np.abs(weights[:3]) > 1e-5) <= 2


def test_long_asset_name_is_preserved_in_array_groups():
    rng = np.random.default_rng(1)
    names = ["AAPL", "BERKSHIRE"]
    returns = rng.normal(0.0, 0.01, size=(80, 2))
    returns[:, 1] *= 6
    X = pd.DataFrame(returns, columns=names)
    groups = [["Tech", "Other"]]
    weights, messages = _fit(X, groups, ["BERKSHIRE >= 0.40"])
    assert not any("missing" in message for message in messages)
    assert weights[1] >= 0.40 - 1e-6


class _FactorPrior(BasePrior):
    """Prior that returns one fixed distribution, including its factor model."""

    def __init__(self, distribution):
        self.distribution = distribution

    def fit(self, X, y=None):
        self.return_distribution_ = self.distribution
        return self


def test_array_groups_keep_factor_and_asset_constraints():
    rng = np.random.default_rng(0)
    names = np.array(["AAPL", "MSFT", "NVDA"])
    loading = np.array([[0.1], [0.2], [1.2]])
    factor_covariance = np.array([[0.05]])
    idio_covariance = np.array([0.01, 0.01, 0.04])
    covariance = loading @ factor_covariance @ loading.T + np.diag(idio_covariance)
    n_observations = 40
    returns = rng.normal(0.0, 0.01, (n_observations, 3))
    distribution = ReturnDistribution(
        mu=np.full(3, 0.001),
        covariance=covariance,
        returns=returns,
        factor_model=FactorModel(
            observations=np.arange(n_observations),
            asset_names=names,
            factor_names=np.array(["MTUM"]),
            factor_families=np.array(["style"]),
            loading_matrix=loading,
            exposures=None,
            factor_covariance=factor_covariance,
            factor_mu=np.array([0.0]),
            factor_returns=None,
            idio_covariance=idio_covariance,
            idio_mu=None,
            idio_returns=None,
            idio_variances=None,
        ),
    )
    X = pd.DataFrame(returns, columns=names)
    constraints = ["NVDA >= 0.35", "MTUM <= 0.50", "style <= 0.50"]
    groups = [["Tech", "Tech", "Tech"]]

    def fit(group_labels):
        return _fit(
            X,
            group_labels,
            constraints,
            prior_estimator=_FactorPrior(distribution),
        )

    array_weights, array_warnings = fit(groups)
    plain_weights, plain_warnings = fit(None)
    assert not any("missing" in message for message in array_warnings + plain_warnings)
    np.testing.assert_allclose(array_weights, plain_weights, atol=1e-6)
    assert array_weights[2] >= 0.35 - 1e-6
    exposure = float(array_weights @ loading[:, 0])
    assert exposure <= 0.50 + 1e-6
    # Without the factor cap, forcing NVDA above 0.35 exceeds that exposure.
    forced, _ = _fit(
        X,
        groups,
        ["NVDA >= 0.35"],
        prior_estimator=_FactorPrior(distribution),
    )
    assert float(forced @ loading[:, 0]) > 0.50


def test_factor_label_overlap_keeps_the_factor_constraint():
    """A factor label that matches one ticker keeps the previous array behavior."""
    rng = np.random.default_rng(0)
    names = np.array(["AAPL", "MSFT", "MTUM"])
    loading = np.array([[0.1], [0.2], [1.2]])
    factor_covariance = np.array([[0.05]])
    idio_covariance = np.array([0.01, 0.01, 0.04])
    covariance = loading @ factor_covariance @ loading.T + np.diag(idio_covariance)
    n_observations = 40
    returns = rng.normal(0.0, 0.01, (n_observations, 3))
    X = pd.DataFrame(returns, columns=names)
    array_groups = [["Growth", "Value", "Growth"]]
    collision = "exists in both groups and factor_groups"

    def distribution(factor_names, factor_families):
        return ReturnDistribution(
            mu=np.array([0.01, 0.01, 0.08]),
            covariance=covariance,
            returns=returns,
            factor_model=FactorModel(
                observations=np.arange(n_observations),
                asset_names=names,
                factor_names=np.array(factor_names),
                factor_families=None
                if factor_families is None
                else np.array(factor_families),
                loading_matrix=loading,
                exposures=None,
                factor_covariance=factor_covariance,
                factor_mu=np.array([0.0]),
                factor_returns=None,
                idio_covariance=idio_covariance,
                idio_mu=None,
                idio_returns=None,
                idio_variances=None,
            ),
        )

    def fit(groups, constraints, factor_names, factor_families):
        return _fit(
            X,
            groups,
            constraints,
            objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
            prior_estimator=_FactorPrior(distribution(factor_names, factor_families)),
        )

    def assert_factor_cap_binds(factor_names, factor_families):
        capped, capped_warnings = fit(
            array_groups,
            ["MTUM <= 0.40", "Growth <= 0.80"],
            factor_names,
            factor_families,
        )
        assert not any("missing" in message for message in capped_warnings)
        exposure = float(capped @ loading[:, 0])
        assert abs(exposure - 0.40) <= 1e-6
        assert abs(capped[0] + capped[2] - 0.80) <= 1e-6
        assert capped[2] < 0.35

        group_only, _ = fit(
            array_groups,
            ["Growth <= 0.80"],
            factor_names,
            factor_families,
        )
        assert group_only[2] >= 0.80 - 1e-6
        assert float(group_only @ loading[:, 0]) > 0.40

        skipped, skipped_warnings = fit(
            array_groups,
            ["MTUM <= 0.40", "Growth <= 0.80", "AAPL >= 0.90"],
            factor_names,
            factor_families,
        )
        assert any(
            "'AAPL'" in message and "missing" in message for message in skipped_warnings
        )
        assert not any(
            "MTUM" in message and "missing" in message for message in skipped_warnings
        )
        np.testing.assert_allclose(skipped, capped, atol=1e-6)

    assert_factor_cap_binds(["MTUM"], ["style"])
    assert_factor_cap_binds(["MOM"], ["MTUM"])

    with pytest.raises(DuplicateGroupsError, match=collision):
        fit(None, ["MTUM <= 0.40"], ["MTUM"], ["style"])
    with pytest.raises(DuplicateGroupsError, match=collision):
        fit(
            {"AAPL": "Growth", "MSFT": "Value", "MTUM": "Growth"},
            ["MTUM <= 0.40"],
            ["MTUM"],
            ["style"],
        )
    with pytest.raises(DuplicateGroupsError, match=collision):
        fit(
            [["AAPL", "MSFT", "MTUM"], ["Growth", "Value", "Growth"]],
            ["MTUM <= 0.40"],
            ["MTUM"],
            ["style"],
        )
