"""Asset-name linear constraints when groups are an array."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from skfolio.exceptions import DuplicateGroupsError
from skfolio.optimization import MeanRisk
from skfolio.prior import BasePrior, FactorModel, ReturnDistribution

pytestmark = pytest.mark.filterwarnings("error:.*missing:UserWarning")

_NAMES = ["AAPL", "MSFT", "NVDA", "XOM", "JPM"]
_GROUP_ROW = ["Tech", "Tech", "Tech", "Energy", "Fin"]
_ARRAY_GROUPS = [_GROUP_ROW]
_DICT_GROUPS = dict(zip(_NAMES, _GROUP_ROW, strict=True))


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.01, size=(160, len(_NAMES)))
    # NVDA's higher volatility makes its minimum weight constraint binding.
    values[:, 2] *= 8
    return pd.DataFrame(values, columns=_NAMES)


@pytest.mark.parametrize("groups", [_ARRAY_GROUPS, np.asarray(_ARRAY_GROUPS)])
def test_array_groups_match_dict_for_asset_name_constraints(returns, groups):
    constraints = ["NVDA >= 0.30", "AAPL + MSFT <= 0.15"]
    unconstrained = MeanRisk().fit(returns).weights_
    assert unconstrained[2] < 0.30
    assert unconstrained[0] + unconstrained[1] > 0.15

    weights = (
        MeanRisk(groups=groups, linear_constraints=constraints).fit(returns).weights_
    )
    for reference_groups in (_DICT_GROUPS, None):
        reference = (
            MeanRisk(groups=reference_groups, linear_constraints=constraints)
            .fit(returns)
            .weights_
        )
        np.testing.assert_allclose(weights, reference, atol=1e-6)
    assert weights[2] >= 0.30 - 1e-6
    assert weights[0] + weights[1] <= 0.15 + 1e-6


@pytest.mark.parametrize(
    "groups", [_ARRAY_GROUPS, [_NAMES, _GROUP_ROW], [_GROUP_ROW, _NAMES]]
)
def test_mixed_asset_and_group_constraints(returns, groups):
    constraints = ["NVDA >= 0.30", "Tech >= 2.5 * NVDA"]
    asset_only = MeanRisk(linear_constraints=constraints[:1]).fit(returns).weights_
    assert asset_only[:3].sum() < 2.5 * asset_only[2]

    weights = (
        MeanRisk(groups=groups, linear_constraints=constraints).fit(returns).weights_
    )
    reference = (
        MeanRisk(groups=_DICT_GROUPS, linear_constraints=constraints)
        .fit(returns)
        .weights_
    )
    np.testing.assert_allclose(weights, reference, atol=1e-6)
    assert weights[2] >= 0.30 - 1e-6
    assert weights[:3].sum() >= 2.5 * weights[2] - 1e-6


@pytest.mark.parametrize("constraint", ["AAPL <= 0.25", "NVDA >= 0.30"])
@pytest.mark.parametrize("as_dict", [False, True])
def test_overlapping_asset_and_group_labels_raise(returns, constraint, as_dict):
    labels = ["AAPL", "AAPL", "Tech", "Energy", "Fin"]
    groups = dict(zip(_NAMES, labels, strict=True)) if as_dict else [labels]
    with pytest.raises(DuplicateGroupsError, match="'AAPL' appear in two levels"):
        MeanRisk(groups=groups, linear_constraints=[constraint]).fit(returns)


@pytest.mark.parametrize("as_dict", [False, True])
def test_numeric_group_labels_reject_asset_name_collisions(returns, as_dict):
    X = returns.iloc[:, :3].set_axis(["A", "B", "1"], axis=1)
    groups = {"A": 1, "B": 1, "1": 2} if as_dict else [[1, 1, 2]]
    with pytest.raises(DuplicateGroupsError, match="'1' appear in two levels"):
        MeanRisk(groups=groups, linear_constraints=["1 <= 0.25"]).fit(X)


def test_numeric_asset_name_row_is_not_duplicated(returns):
    X = returns.set_axis([str(i) for i in range(returns.shape[1])], axis=1)
    model = MeanRisk(
        groups=[list(range(X.shape[1]))], linear_constraints=["2 >= 0.30"]
    ).fit(X)
    reference = MeanRisk(linear_constraints=["2 >= 0.30"]).fit(X)
    np.testing.assert_allclose(model.weights_, reference.weights_, atol=1e-6)
    assert model.weights_[2] >= 0.30 - 1e-6


def test_numeric_group_and_asset_constraints(returns):
    model = MeanRisk(
        groups=[[1, 1, 1, 2, 3]],
        linear_constraints=["NVDA >= 0.30", "1 <= 0.40"],
    ).fit(returns)
    reference = MeanRisk(
        groups=_DICT_GROUPS,
        linear_constraints=["NVDA >= 0.30", "Tech <= 0.40"],
    ).fit(returns)
    np.testing.assert_allclose(model.weights_, reference.weights_, atol=1e-6)
    assert model.weights_[2] >= 0.30 - 1e-6
    assert model.weights_[:3].sum() <= 0.40 + 1e-6


def test_missing_names_still_warn_and_skip(returns):
    model = MeanRisk(
        groups=_ARRAY_GROUPS,
        linear_constraints=["NOT_AN_ASSET >= 0.90", "NVDA >= 0.30"],
    )
    with pytest.warns(UserWarning, match="'NOT_AN_ASSET' is missing") as caught:
        model.fit(returns)
    assert len(caught) == 1
    assert model.weights_[2] >= 0.30 - 1e-6


def test_array_groups_without_column_names(returns):
    model = MeanRisk(groups=_ARRAY_GROUPS, linear_constraints=["NVDA >= 0.30"])
    with pytest.warns(UserWarning, match="'NVDA' is missing"):
        model.fit(returns.to_numpy())
    assert model.weights_[2] < 0.30


@pytest.mark.parametrize("include_asset_names", [False, True])
def test_investable_subset(
    nan_investable_test_data, fixed_return_distribution_prior, include_asset_names
):
    X, mu, covariance, _ = nan_investable_test_data
    groups = [["g1", "g1", "g2", "g3"]]
    if include_asset_names:
        groups.insert(0, X.columns.tolist())
    params = dict(
        prior_estimator=fixed_return_distribution_prior(mu=mu, covariance=covariance),
        linear_constraints=["D >= 0.55", "g1 <= 0.40"],
    )
    weights = MeanRisk(groups=groups, **params).fit(X).weights_
    reference = (
        MeanRisk(groups={"A": "g1", "B": "g1", "C": "g2", "D": "g3"}, **params)
        .fit(X)
        .weights_
    )
    np.testing.assert_allclose(weights, reference, atol=1e-6)
    assert weights[3] >= 0.55 - 1e-6
    assert weights[0] + weights[1] <= 0.40 + 1e-6
    assert weights[2] == 0.0

    params["linear_constraints"] = ["A >= 0.60", "C >= 0.50"]
    with pytest.warns(UserWarning, match="'C' is missing") as caught:
        weights = MeanRisk(groups=groups, **params).fit(X).weights_
    assert len(caught) == 1
    assert weights[0] >= 0.60 - 1e-6
    assert weights[2] == 0.0


def test_group_cardinality_ignores_added_asset_names(returns):
    model = MeanRisk(
        groups=_ARRAY_GROUPS,
        linear_constraints=["NVDA >= 0.30"],
        group_cardinalities={"Tech": 2, "NVDA": 1},
        solver="SCIP",
    )
    with pytest.warns(UserWarning, match="Unable to find 'NVDA' in groups") as caught:
        model.fit(returns)
    assert len(caught) == 1
    assert model.weights_[2] >= 0.30 - 1e-6
    assert np.sum(np.abs(model.weights_[:3]) > 1e-5) <= 2


def test_long_asset_name_is_preserved(returns):
    returns = returns.rename(columns={"NVDA": "BERKSHIRE"})
    model = MeanRisk(
        groups=np.asarray(_ARRAY_GROUPS), linear_constraints=["BERKSHIRE >= 0.40"]
    ).fit(returns)
    assert model.weights_[2] >= 0.40 - 1e-6


class _FactorPrior(BasePrior):
    def __init__(self, distribution):
        self.distribution = distribution

    def fit(self, X, y=None):
        self.return_distribution_ = self.distribution
        return self


@pytest.fixture
def factor_data(returns):
    X = returns.iloc[:, :3]
    loading = np.array([[0.1], [0.2], [1.2]])
    factor_covariance = np.array([[0.05]])
    idio_covariance = np.array([0.01, 0.01, 0.04])
    distribution = ReturnDistribution(
        mu=np.full(3, 0.001),
        covariance=loading @ factor_covariance @ loading.T + np.diag(idio_covariance),
        returns=X.to_numpy(),
        factor_model=FactorModel(
            observations=np.arange(len(X)),
            asset_names=X.columns.to_numpy(),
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
    return X, distribution


def test_factor_and_asset_constraints(factor_data):
    X, distribution = factor_data
    prior = _FactorPrior(distribution)
    constraints = ["NVDA >= 0.35", "MTUM <= 0.50", "style <= 0.50"]
    weights = (
        MeanRisk(
            groups=[["Tech", "Tech", "Tech"]],
            linear_constraints=constraints,
            prior_estimator=prior,
        )
        .fit(X)
        .weights_
    )
    reference = (
        MeanRisk(linear_constraints=constraints, prior_estimator=prior).fit(X).weights_
    )
    np.testing.assert_allclose(weights, reference, atol=1e-6)
    assert weights[2] >= 0.35 - 1e-6
    loading = distribution.factor_model.loading_matrix[:, 0]
    assert weights @ loading <= 0.50 + 1e-6

    asset_only = (
        MeanRisk(linear_constraints=constraints[:1], prior_estimator=prior)
        .fit(X)
        .weights_
    )
    assert asset_only @ loading > 0.50


@pytest.mark.parametrize("field", ["factor_names", "factor_families"])
@pytest.mark.parametrize(
    "groups",
    [
        None,
        [["Tech", "Tech", "Tech"]],
        [["AAPL", "MSFT", "NVDA"], ["Tech", "Tech", "Tech"]],
        {"AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech"},
    ],
)
def test_overlapping_asset_and_factor_labels_raise(factor_data, groups, field):
    X, distribution = factor_data
    factor_model = replace(distribution.factor_model, **{field: np.array(["NVDA"])})
    prior = _FactorPrior(replace(distribution, factor_model=factor_model))
    with pytest.raises(
        DuplicateGroupsError, match="exists in both groups and factor_groups"
    ):
        MeanRisk(
            groups=groups,
            linear_constraints=["AAPL >= 0.30"],
            prior_estimator=prior,
        ).fit(X)


def test_dict_groups_can_omit_assets(returns):
    """An asset without groups is not matched by any group constraint."""
    groups = {
        "AAPL": ["Tech", "Growth"],
        "MSFT": ["Tech", "Growth"],
        "NVDA": ["Tech", "Growth"],
        "XOM": ["Energy", "Value"],
    }
    constraints = ["Tech <= 0.2", "Value <= 0.1"]
    weights = (
        MeanRisk(groups=groups, linear_constraints=constraints).fit(returns).weights_
    )
    np.testing.assert_allclose([weights[:3].sum(), weights[3]], [0.2, 0.1], atol=1e-5)

    array_groups = [
        ["Tech", "Tech", "Tech", "Energy", ""],
        ["Growth", "Growth", "Growth", "Value", ""],
    ]
    array_weights = (
        MeanRisk(groups=array_groups, linear_constraints=constraints)
        .fit(returns)
        .weights_
    )
    np.testing.assert_allclose(array_weights, weights, atol=1e-6)


def test_numeric_dict_groups_can_omit_assets(returns):
    """Omitting an asset does not change the integer labels of the others."""
    groups = {"AAPL": 1, "MSFT": 1, "NVDA": 1, "XOM": 2}
    weights = (
        MeanRisk(groups=groups, linear_constraints=["1 <= 0.2"]).fit(returns).weights_
    )
    np.testing.assert_allclose(weights[:3].sum(), 0.2, atol=1e-5)
