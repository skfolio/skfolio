"""Idiosyncratic group membership, variance scaling and retained history."""

import inspect

import numpy as np
import pytest
import sklearn as sk
from sklearn.frozen import FrozenEstimator

from skfolio.moments import (
    BaseCovariance,
    BlockDiagonalEWCovariance,
    EWCovariance,
    EWMu,
    EWVariance,
    EmpiricalCovariance,
    LedoitWolf,
    RegimeAdjustedEWVariance,
)
from skfolio.prior import CharacteristicsFactorModel, EmpiricalPrior
from skfolio.utils.stats import corr_to_cov, cov_nearest, cov_to_corr

from .conftest import make_panel, passthrough_factor


def _data():
    rng = np.random.default_rng(42)
    n = 250
    beta = np.broadcast_to(np.linspace(0.7, 1.3, 40), (n, 40)).copy()
    residuals = rng.normal(0, 0.01, beta.shape)
    residuals[:, 1] = 0.6 * residuals[:, 0] + 0.8 * residuals[:, 1]
    residuals[:, 3] = -residuals[:, 2] + 0.05 * residuals[:, 3]
    returns = beta * rng.normal(0, 0.01, (n, 1)) + residuals
    panel, X = make_panel(returns, extra_fields={"beta": beta})
    codes = np.full(X.shape, -1)
    codes[:, :2] = 0
    panel.add_categorical_field("issuer", codes, levels=["A"])
    return panel, X


def _model(**params):
    return CharacteristicsFactorModel(
        factors=[("beta", passthrough_factor("beta"))],
        idio_variance_estimator=EWVariance(half_life=10),
        **params,
    )


@pytest.mark.parametrize("threshold", [None, 0.9])
@pytest.mark.parametrize("group", [None, "issuer"])
def test_grouping_preserves_separate_variances(threshold, group):
    panel, X = _data()
    m = _model(
        idio_corr_estimator=BlockDiagonalEWCovariance(corr_threshold=threshold)
        if threshold is not None
        else None,
        idio_corr_group=group,
    )
    m.fit(X, characteristics=panel)
    fm = m.factor_model_
    v = fm.idio_variances[-1]
    est = m.idio_corr_estimator_
    if threshold is None and group is None:
        assert est is None
        np.testing.assert_array_equal(fm.idio_covariance, v)
        return
    np.testing.assert_array_equal(fm.idio_covariance, fm.idio_covariance.T)
    np.testing.assert_array_equal(fm.idio_covariance.diagonal(), v)
    assert isinstance(est, BlockDiagonalEWCovariance)
    assert est.corr_threshold == (1 if threshold is None else threshold)
    assert est.half_life == 126
    assert est.min_observations == 40
    assert not est._ew_covariance.nearest
    assert (est.labels_[0] == est.labels_[1]) == (group is not None)
    corr, std = cov_to_corr(fm.idio_covariance)
    np.testing.assert_allclose(std**2, v)
    assert (corr[0, 1] > 0.2) == (group is not None)
    assert (corr[2, 3] < -0.9) == (threshold is not None)
    np.linalg.cholesky(fm.idio_covariance)
    expected = fm.effective_loading_matrix @ fm.effective_factor_covariance
    np.testing.assert_allclose(
        m.return_distribution_.covariance,
        expected @ fm.effective_loading_matrix.T + fm.idio_covariance,
    )


@pytest.mark.parametrize("max_history", [None, 20])
@pytest.mark.parametrize("threshold", [0.0, 0.9, 1.0])
def test_incremental_history_and_investment_subset(max_history, threshold):
    panel, X = _data()
    model = _model(
        exposure_lag=2,
        idio_corr_group="issuer",
        idio_corr_estimator=BlockDiagonalEWCovariance(
            half_life=35,
            min_observations=5,
            corr_threshold=threshold,
        ),
        max_history=max_history,
    )
    reference = (
        sk.clone(model).set_params(max_history=None).fit(X, characteristics=panel)
    )
    idx = [3, 2, 1, 0, 7, 20]
    X = X.iloc[:, idx]
    model.partial_fit(X.iloc[:150], characteristics=panel[:150])
    snapshot = model.factor_model_
    old = snapshot.loading_matrix.copy()
    for start, end in [(150, 193), (193, 250)]:
        batch = panel[start:end].copy()
        # The same issuer has a different integer code in the later batches.
        codes = np.full((end - start, 40), -1)
        codes[:, :2] = 1
        batch.add_categorical_field("issuer", codes, levels=["B", "A"])
        model.partial_fit(X.iloc[start:end], characteristics=batch)
    np.testing.assert_array_equal(snapshot.loading_matrix, old)
    for fm in (snapshot, model.factor_model_):
        assert np.shares_memory(fm.loading_matrix, fm.exposures[-1])
        np.testing.assert_array_equal(fm.loading_matrix, fm.exposures[-1])
    np.testing.assert_allclose(
        model.factor_model_.loading_matrix,
        reference.factor_model_.loading_matrix[idx],
    )
    np.testing.assert_allclose(
        model.idio_corr_estimator_.covariance_,
        reference.idio_corr_estimator_.covariance_,
    )
    np.testing.assert_allclose(
        model.factor_model_.idio_covariance,
        reference.factor_model_.idio_covariance[np.ix_(idx, idx)],
    )
    np.testing.assert_allclose(
        model.return_distribution_.covariance,
        reference.return_distribution_.covariance[np.ix_(idx, idx)],
    )


@pytest.mark.parametrize("threshold", [None, 0.3])
def test_max_history_releases_initial_exposures(threshold):
    panel, X = _data()
    m = _model(
        idio_corr_estimator=BlockDiagonalEWCovariance(corr_threshold=threshold)
        if threshold is not None
        else None,
    )
    expected = sk.clone(m).fit(X, characteristics=panel).factor_model_
    m.set_params(max_history=12).fit(X, characteristics=panel)
    fm = m.factor_model_
    assert len(fm.exposures) == 12
    assert np.shares_memory(fm.loading_matrix, fm.exposures[-1])
    np.testing.assert_array_equal(fm.loading_matrix, expected.exposures[-1])
    np.testing.assert_array_equal(fm.idio_covariance, expected.idio_covariance)


@pytest.mark.parametrize("half_life", [None, 22])
def test_legacy_threshold_preserves_estimator_and_variance_warmup(half_life):
    panel, X = _data()
    child = (
        None if half_life is None else EWCovariance(half_life=half_life, nearest=False)
    )
    model = _model(idio_corr_threshold=0.3, idio_corr_estimator=child)
    with pytest.warns(FutureWarning, match="ill-conditioned") as warnings:
        for start, stop in [(0, 170), (170, 250)]:
            model.partial_fit(X.iloc[start:stop], characteristics=panel[start:stop])
            fm = model.factor_model_
            standardized = fm.idio_returns / np.sqrt(fm.idio_variances)
            expected = EWCovariance(half_life=half_life or 40, nearest=False)
            expected.fit(standardized)
            np.testing.assert_allclose(
                model.idio_corr_estimator_.covariance_, expected.covariance_
            )
    assert len(warnings) == 1
    assert "BlockDiagonalEWCovariance" in str(warnings[0].message)
    assert model.idio_corr_estimator is child
    assert isinstance(model.idio_corr_estimator_, EWCovariance)
    assert not model.idio_corr_estimator_.nearest
    with pytest.warns(FutureWarning, match="idio_corr_threshold"):
        model.fit(X, characteristics=panel)


def test_legacy_threshold_preserves_sequential_warmup():
    panel, X = _data()
    model = CharacteristicsFactorModel(
        factors=[("beta", passthrough_factor("beta"))], idio_corr_threshold=0.5
    )
    # One lagged exposure leaves 78 residuals. The first 39 variance estimates are NaN,
    # leaving only 39 valid standardized returns for the correlation estimator.
    with pytest.warns(FutureWarning, match="idio_corr_threshold"):
        model.fit(X.iloc[:79], characteristics=panel[:79])
    fm = model.factor_model_
    np.testing.assert_allclose(
        fm.idio_covariance, np.diag(fm.idio_variances[-1]), rtol=1e-14
    )
    model.partial_fit(X.iloc[79:80], characteristics=panel[79:80])
    assert model.factor_model_.idio_covariance[2, 3] < 0


@pytest.mark.parametrize("ac, bc", [(0.55, 0.3), (0.79, 0.4)])
def test_legacy_threshold_preserves_pairwise_selection_and_projection(ac, bc):
    panel, X = _data()
    child = EmpiricalCovariance().fit(X)
    corr = np.eye(X.shape[1])
    corr[:3, :3] = [[1, 0.8, ac], [0.8, 1, bc], [ac, bc, 1]]
    child.covariance_ = corr
    model = _model(idio_corr_estimator=FrozenEstimator(child), idio_corr_threshold=0.5)
    with pytest.warns(FutureWarning, match="idio_corr_threshold"):
        model.fit(X, characteristics=panel)

    # Both links to the first asset survive. Removing just the third link makes
    # the second example indefinite, requiring projection of the full covariance.
    expected = corr.copy()
    expected[1, 2] = expected[2, 1] = 0
    fm = model.factor_model_
    expected = cov_nearest(corr_to_cov(expected, np.sqrt(fm.idio_variances[-1])))
    np.testing.assert_allclose(fm.idio_covariance, expected, atol=1e-16)
    assert fm.idio_covariance[0, 2] > 0
    np.testing.assert_array_equal(child.covariance_, corr)


def test_implicit_group_estimator_uses_panel_masks_only():
    m = _model(idio_corr_group="issuer")
    with sk.config_context(enable_metadata_routing=True):
        m.set_params(
            idio_variance_estimator=EWVariance().set_partial_fit_request(
                active_mask=False
            )
        )
        for method in ["fit", "partial_fit"]:
            assert not m.get_metadata_routing().consumes(method, ["active_mask"])


def test_ignored_estimator_does_not_request_metadata():
    with sk.config_context(enable_metadata_routing=True):
        child = EWCovariance().set_fit_request(active_mask="external_activity")
        child.set_partial_fit_request(active_mask="external_activity")
        model = _model(idio_corr_estimator=child)
        for method in ["fit", "partial_fit"]:
            request = model.get_metadata_routing().consumes(
                method, ["external_activity"]
            )
            assert not request
        model.set_params(idio_corr_threshold=None)
        for method in ["fit", "partial_fit"]:
            request = model.get_metadata_routing().consumes(
                method, ["external_activity"]
            )
            assert request == {"external_activity"}


@pytest.mark.parametrize("method", ["fit", "partial_fit"])
@pytest.mark.parametrize("key", ["estimation_mask", "group_labels"])
def test_conflicting_idio_metadata_raises(method, key):
    panel, X = _data()
    split = 159
    with sk.config_context(enable_metadata_routing=True):
        child = (
            _CustomCovariance()
            if key == "estimation_mask"
            else BlockDiagonalEWCovariance()
        )
        child.set_fit_request(**{key: True})
        child.set_partial_fit_request(**{key: True})
        model = _model(idio_corr_group="issuer", idio_corr_estimator=child)
        if method == "partial_fit":
            model.partial_fit(X.iloc[:split], characteristics=panel[:split])
        with pytest.raises(ValueError, match=rf"Conflicting parameters.*{key}"):
            getattr(model, method)(
                X.iloc[split:],
                characteristics=panel[split:],
                **{key: np.ones(X.iloc[split:].shape, dtype=bool)},
            )

        model.fit(X, characteristics=panel)
        expected = sk.clone(model).fit(X, characteristics=panel)
    np.testing.assert_allclose(
        model.factor_model_.factor_covariance, expected.factor_model_.factor_covariance
    )
    np.testing.assert_allclose(
        model.factor_model_.idio_variances, expected.factor_model_.idio_variances
    )
    np.testing.assert_allclose(
        model.factor_model_.idio_covariance, expected.factor_model_.idio_covariance
    )


def test_partial_fit_uses_only_the_current_method_requests():
    panel, X = _data()
    split = 159
    # The external mask applies to the single factor. The correlation estimator
    # requests it only for fit and uses the panel's asset mask for partial_fit.
    active_mask = np.ones((len(X) - split, 1), dtype=bool)
    active_mask[:5] = False
    with sk.config_context(enable_metadata_routing=True):
        model = _model(
            factor_prior_estimator=EmpiricalPrior(
                mu_estimator=EWMu(), covariance_estimator=EWCovariance()
            ),
            idio_corr_estimator=BlockDiagonalEWCovariance().set_partial_fit_request(
                active_mask=False
            ),
        )
        model.idio_variance_estimator.set_partial_fit_request(active_mask=False)
        model.fit(X.iloc[:split], characteristics=panel[:split])
        model.partial_fit(
            X.iloc[split:], characteristics=panel[split:], active_mask=active_mask
        )
    fm = model.factor_model_
    expected = EWCovariance().fit(fm.factor_returns[-active_mask.sum() :])
    np.testing.assert_allclose(fm.factor_covariance, expected.covariance_)
    assert np.isfinite(fm.idio_covariance).all()


def test_metadata_alias_reaches_legacy_covariance_estimator():
    panel, X = _data()
    weights = np.arange(1, len(X))
    with sk.config_context(enable_metadata_routing=True):
        child = EmpiricalCovariance(nearest=False).set_fit_request(
            sample_weight="residual_weights"
        )
        legacy = _model(idio_corr_threshold=0.3, idio_corr_estimator=child)
        legacy.set_params(idio_variance_estimator__min_observations=1)
        with pytest.warns(FutureWarning, match="idio_corr_threshold"):
            legacy.fit(X, characteristics=panel, residual_weights=weights)
    fm = legacy.factor_model_
    standardized = fm.idio_returns / np.sqrt(fm.idio_variances)
    expected = sk.clone(child).fit(standardized, sample_weight=weights)
    np.testing.assert_allclose(
        legacy.idio_corr_estimator_.covariance_, expected.covariance_
    )
    corr = cov_to_corr(fm.idio_covariance)[0]
    assert corr[2, 3] < -0.9
    assert np.count_nonzero(corr) < np.count_nonzero(expected.covariance_)


def test_two_thresholds_are_rejected():
    panel, X = _data()
    m = _model(
        idio_corr_estimator=BlockDiagonalEWCovariance(corr_threshold=0.5),
        idio_corr_threshold=0.3,
    )
    with pytest.raises(ValueError, match="omit idio_corr_threshold"):
        m.fit(X, characteristics=panel)


def test_plain_estimator_preserves_legacy_diagonal_until_opt_in():
    panel, X = _data()
    m = _model(idio_corr_estimator=EWCovariance(half_life=22))
    with pytest.warns(FutureWarning, match="ignored"):
        m.fit(X, characteristics=panel)
    assert m.idio_corr_estimator_ is None
    fm = m.factor_model_
    np.testing.assert_array_equal(fm.idio_covariance, fm.idio_variances[-1])

    m.set_params(idio_corr_threshold=None).fit(X, characteristics=panel)
    assert isinstance(m.idio_corr_estimator_, EWCovariance)
    np.testing.assert_allclose(
        cov_to_corr(m.factor_model_.idio_covariance)[0],
        cov_to_corr(m.idio_corr_estimator_.covariance_)[0],
    )
    m.set_params(idio_corr_estimator=None).fit(X, characteristics=panel)
    assert m.idio_corr_estimator_ is None
    np.testing.assert_array_equal(m.factor_model_.idio_covariance, fm.idio_covariance)


def test_frozen_covariance_must_match_coverage_universe():
    panel, X = _data()
    child = FrozenEstimator(EmpiricalCovariance().fit(X.iloc[:, :1]))
    model = _model(idio_corr_estimator=child, idio_corr_threshold=None)
    with pytest.raises(
        ValueError,
        match=r"idio_corr_estimator\.covariance_.*\(40, 40\), got \(1, 1\)",
    ):
        model.fit(X, characteristics=panel)


def test_legacy_threshold_preserves_correction_for_float32_covariance():
    panel, X = _data()
    estimator = EmpiricalCovariance().fit(X)
    estimator.covariance_ = np.eye(X.shape[1], dtype=np.float32)
    estimator.covariance_[1, 0] = estimator.covariance_[0, 1] = 1.0
    model = _model(
        idio_corr_estimator=FrozenEstimator(estimator), idio_corr_threshold=0.5
    )
    with pytest.warns(FutureWarning, match="idio_corr_threshold"):
        model.fit(X, characteristics=panel)
    np.linalg.cholesky(model.factor_model_.idio_covariance)


def test_dense_shrinkage_preserves_all_correlations_and_separate_variances():
    panel, X = _data()
    m = _model(idio_corr_estimator=LedoitWolf(), idio_corr_threshold=None)
    m.set_params(idio_variance_estimator__min_observations=1)
    m.fit(X, characteristics=panel)
    fm = m.factor_model_
    residuals = fm.idio_returns / np.sqrt(fm.idio_variances)
    expected = LedoitWolf().fit(residuals)
    np.testing.assert_allclose(m.idio_corr_estimator_.covariance_, expected.covariance_)
    corr, _ = cov_to_corr(fm.idio_covariance)
    np.testing.assert_allclose(corr, cov_to_corr(expected.covariance_)[0])
    np.testing.assert_array_equal(fm.idio_covariance.diagonal(), fm.idio_variances[-1])
    assert np.count_nonzero(corr) == corr.size


def test_concurrent_warmup_for_supplied_and_inferred_pairs():
    panel, X = _data()
    # With one lagged exposure, 41 input observations give 40 valid residuals.
    panel, X = panel[:41], X.iloc[:41]
    model = CharacteristicsFactorModel(
        factors=[("beta", passthrough_factor("beta"))],
        idio_corr_group="issuer",
        idio_corr_estimator=BlockDiagonalEWCovariance(),
    ).fit(X, characteristics=panel)
    fm = model.factor_model_
    assert np.isnan(fm.idio_variances[:-1]).all()
    np.testing.assert_array_equal(fm.idio_covariance.diagonal(), fm.idio_variances[-1])
    assert fm.idio_covariance[0, 1] > 0
    assert fm.idio_covariance[2, 3] < 0

    # Using a one-observation minimum gives the same early standardized residuals
    # because the regime multiplier is still one during this short sample.
    variance = RegimeAdjustedEWVariance(min_observations=1, regime_min_observations=100)
    standardized = np.empty_like(fm.idio_returns)
    for t, returns in enumerate(fm.idio_returns):
        variance.partial_fit(returns[None])
        standardized[t] = returns / np.sqrt(variance.variance_)
    expected = BlockDiagonalEWCovariance().fit(
        standardized, group_labels=[0, 0, *([-1] * 38)]
    )
    np.testing.assert_allclose(
        cov_to_corr(fm.idio_covariance)[0], cov_to_corr(expected.covariance_)[0]
    )


@pytest.mark.parametrize("variance_min, corr_min", [(40, 40), (20, 40), (60, 40)])
def test_concurrent_warmup_for_late_listing(variance_min, corr_min):
    rng = np.random.default_rng(413)
    n, p, listing = 220, 40, 130
    beta = np.broadcast_to(np.linspace(0.7, 1.3, p), (n, p)).copy()
    returns = rng.normal(0, 0.01, beta.shape)
    returns[:, 1] = returns[:, 0] + 0.2 * returns[:, 1]
    returns += rng.normal(0, 0.01, (n, 1)) * beta
    active = np.ones_like(returns, dtype=bool)
    active[:listing, 1] = False
    beta[~active] = np.nan
    returns[~active] = np.nan
    returns[listing + 10, 1] = np.nan
    panel, X = make_panel(
        returns,
        extra_fields={"beta": beta},
        active_mask=active,
        market_cap=np.where(active, 1.0, np.nan),
    )
    codes = np.full(returns.shape, -1)
    codes[:, :2] = 0
    codes[~active] = -1
    panel.add_categorical_field("issuer", codes, levels=["A"])
    model = _model(
        idio_corr_group="issuer",
        idio_corr_estimator=BlockDiagonalEWCovariance(
            min_observations=corr_min,
            corr_threshold=1,
        ),
        inv_idio_variance_weight_shrinkage=0.5,
    ).set_params(idio_variance_estimator__min_observations=variance_min)
    model.partial_fit(X.iloc[:listing], characteristics=panel[:listing])
    start = listing
    for end in range(listing + 1, listing + 65):
        model.partial_fit(X.iloc[start:end], characteristics=panel[start:end])
        start = end
        fm = model.factor_model_
        count = np.isfinite(fm.idio_returns[:, 1]).sum()
        labels = model.idio_corr_estimator_.labels_
        if count < corr_min:
            assert labels[1] == -1
        else:
            assert labels[1] == labels[0] != -1

        if count < variance_min:
            assert np.isnan(fm.idio_covariance[1]).all()
            assert np.isnan(fm.idio_covariance[:, 1]).all()
        elif count < corr_min:
            assert fm.idio_covariance[1, 1] == fm.idio_variances[-1, 1]
            assert fm.idio_covariance[0, 1] == 0
        else:
            assert cov_to_corr(fm.idio_covariance)[0][0, 1] > 0.9
    ref = sk.clone(model).fit(X.iloc[:end], characteristics=panel[:end])
    np.testing.assert_allclose(fm.idio_covariance, ref.factor_model_.idio_covariance)
    diagonal = sk.clone(model).set_params(
        idio_corr_estimator=None, idio_corr_group=None
    )
    diagonal.fit(X.iloc[:end], characteristics=panel[:end])
    for name in ("idio_variances", "regression_weights", "factor_returns"):
        np.testing.assert_array_equal(
            getattr(ref.factor_model_, name), getattr(diagonal.factor_model_, name)
        )
    np.testing.assert_array_equal(
        ref.return_distribution_.returns, diagonal.return_distribution_.returns
    )


class _MaskedVariance(EWVariance):
    """Provide only the variance estimates required by the base estimator."""

    def partial_fit(self, X, y=None, *, active_mask=None):
        super().partial_fit(X, y, active_mask=active_mask)
        del self.unmasked_variance_
        return self


def test_custom_variance_without_unmasked_estimates():
    panel, X = _data()
    model = _model(
        idio_corr_estimator=EWCovariance(nearest=False), idio_corr_threshold=None
    ).set_params(idio_variance_estimator=_MaskedVariance(min_observations=40))
    model.fit(X, characteristics=panel)
    fm = model.factor_model_
    expected = EWCovariance(nearest=False).fit(
        fm.idio_returns / np.sqrt(fm.idio_variances)
    )
    np.testing.assert_allclose(
        model.idio_corr_estimator_.covariance_, expected.covariance_
    )


def test_nested_parameters_and_refit():
    panel, X = _data()
    m = _model(idio_corr_estimator=BlockDiagonalEWCovariance())
    m.set_params(
        idio_corr_estimator__corr_threshold=0.9,
        idio_corr_estimator__half_life=25,
    )
    m = sk.clone(m).fit(X, characteristics=panel)
    fitted = m.idio_corr_estimator_
    assert fitted.corr_threshold == 0.9
    assert fitted.half_life == 25
    assert fitted.labels_[0] != fitted.labels_[1]
    m.set_params(idio_corr_estimator__corr_threshold=0.3).fit(X, characteristics=panel)
    assert m.idio_corr_estimator_ is not fitted
    # The short half-life keeps the adaptive threshold above the pair's correlation.
    assert m.idio_corr_estimator_.labels_[0] != m.idio_corr_estimator_.labels_[1]
    m.set_params(idio_corr_estimator__adaptive_corr_threshold=False)
    m = sk.clone(m).fit(X, characteristics=panel)
    assert m.idio_corr_estimator_.labels_[0] == m.idio_corr_estimator_.labels_[1]


def test_incompatible_group_estimator():
    panel, X = _data()
    m = _model(idio_corr_group="issuer", idio_corr_estimator=EWCovariance())
    with pytest.raises(ValueError, match="must accept `group_labels`"):
        m.fit(X, characteristics=panel)


class _CustomCovariance(BaseCovariance):
    """Use a fixed small correlation to detect a second threshold in the model."""

    def fit(
        self, X, y=None, *, group_labels=None, active_mask=None, estimation_mask=None
    ):
        self.returns_ = X.copy()
        self.groups_ = group_labels
        self.active_mask_ = active_mask
        self.estimation_mask_ = estimation_mask
        self.covariance_ = np.full((X.shape[1], X.shape[1]), 0.02)
        np.fill_diagonal(self.covariance_, 2.0)
        return self

    partial_fit = fit


class _PreliminaryVariance(EWVariance):
    """Supply zero and undefined preliminary variances for the first observation."""

    def partial_fit(self, X, y=None, *, active_mask=None):
        super().partial_fit(X, y, active_mask=active_mask)
        if self._obs_count[0] == 1:
            self.unmasked_variance_[:3] = [0, np.nan, np.inf]
        return self


def test_custom_estimator_receives_only_usable_standardized_returns():
    panel, X = _data()
    model = _model(
        idio_corr_estimator=_CustomCovariance(), idio_corr_threshold=None
    ).set_params(idio_variance_estimator=_PreliminaryVariance())
    model.fit(X, characteristics=panel)
    fm = model.factor_model_
    standardized = model.idio_corr_estimator_.returns_
    assert np.isnan(standardized[0, :3]).all()
    np.testing.assert_allclose(standardized[0, 3:], np.sign(fm.idio_returns[0, 3:]))
    assert np.isnan(fm.idio_variances[0]).all()
    np.testing.assert_allclose(
        standardized[39:], fm.idio_returns[39:] / np.sqrt(fm.idio_variances[39:])
    )


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_covariance_with_finite_variances_raises(value):
    panel, X = _data()
    # Replacing the missing pair with zero would make this block indefinite.
    estimator = EmpiricalCovariance().fit(X)
    estimator.covariance_[:3, :3] = [
        [1, 0.9, 0.9],
        [0.9, 1, value],
        [0.9, value, 1],
    ]
    model = _model(
        idio_corr_estimator=FrozenEstimator(estimator), idio_corr_threshold=None
    )
    with pytest.raises(ValueError, match="non-finite covariance between assets"):
        model.fit(X, characteristics=panel)


@pytest.mark.parametrize("estimator", [None, _CustomCovariance()])
def test_legacy_threshold_cannot_be_combined_with_known_groups(estimator):
    panel, X = _data()
    model = _model(
        idio_corr_group="issuer",
        idio_corr_estimator=estimator,
        idio_corr_threshold=0.5,
    )
    with pytest.raises(ValueError, match="omit idio_corr_threshold"):
        model.fit(X, characteristics=panel)


class _FitOnlyGroupLabels(_CustomCovariance):
    """Accept group labels on the initial fit only."""

    def partial_fit(self, X, y=None):
        return self.fit(X, y)


def test_incremental_estimator_without_group_labels_raises():
    panel, X = _data()
    model = _model(idio_corr_estimator=_FitOnlyGroupLabels(), idio_corr_group="issuer")
    model.fit(X.iloc[:170], characteristics=panel[:170])
    with pytest.raises(ValueError, match="partial_fit must accept `group_labels`"):
        model.partial_fit(X.iloc[170:], characteristics=panel[170:])


def test_custom_group_estimator_receives_aligned_labels_and_keeps_its_structure():
    panel, X = _data()
    # Membership changes in both batches so a one-observation shift is detectable.
    codes = np.full(X.shape, -1)
    codes[:, 0] = 0
    codes[:, 1] = 1
    codes[100:200, 1] = 0
    levels = np.array(["A", "B"])
    panel.add_categorical_field("issuer", codes, levels=levels)
    m = _model(idio_corr_estimator=_CustomCovariance(), idio_corr_group="issuer")
    for start, stop in [(0, 170), (170, 250)]:
        m.partial_fit(X.iloc[start:stop], characteristics=panel[start:stop])
        fitted = m.idio_corr_estimator_
        n = len(m.factor_model_.idio_returns) if start == 0 else stop - start
        assert fitted.groups_.shape == (n, X.shape[1])
        np.testing.assert_array_equal(
            fitted.groups_[:, :2], levels[codes[stop - n : stop, :2]]
        )
        np.testing.assert_array_equal(fitted.groups_[:, 2:], -1)
        np.testing.assert_array_equal(
            fitted.active_mask_, panel.active_mask[stop - n : stop]
        )
        np.testing.assert_array_equal(
            fitted.estimation_mask_, panel.estimation_mask[stop - n : stop]
        )
        corr, _ = cov_to_corr(m.factor_model_.idio_covariance)
        np.testing.assert_allclose(corr[np.triu_indices(len(corr), 1)], 0.01)


@pytest.mark.parametrize(
    "method, start", [("fit", 0), ("partial_fit", 0), ("partial_fit", 170)]
)
def test_group_warning_points_to_caller(method, start):
    panel, X = _data()
    model = _model(idio_corr_group="issuer")
    codes = np.full(X.shape, -1)
    codes[start:, [0, 6]] = 0
    panel.add_categorical_field("issuer", codes, levels=["ABC"])
    if start:
        model.partial_fit(X.iloc[:start], characteristics=panel[:start])

    with pytest.warns(UserWarning, match="group assignments for 'ABC'") as messages:
        frame = inspect.currentframe()
        assert frame is not None
        line = frame.f_lineno + 1
        getattr(model, method)(X.iloc[start:], characteristics=panel[start:])
    assert messages[0].filename == __file__
    assert messages[0].lineno == line


def test_group_field_validation():
    panel, X = _data()
    with pytest.raises(TypeError, match="idio_corr_group"):
        _model(idio_corr_group=["A"]).fit(X, characteristics=panel)
    with pytest.raises(ValueError, match="categorical"):
        _model(idio_corr_group="beta").fit(X, characteristics=panel)
    with pytest.raises(ValueError, match="missing_issuer"):
        _model(idio_corr_group="missing_issuer").fit(X, characteristics=panel)


def test_group_field_zero_without_links_and_refit():
    panel, X = _data()
    model = _model(idio_corr_group="issuer").fit(X, characteristics=panel)
    assert model.factor_model_.idio_covariance[0, 1] != 0
    panel.add_categorical_field("issuer", np.full(X.shape, -1), levels=[])
    model.fit(X, characteristics=panel)
    fm = model.factor_model_
    np.testing.assert_array_equal(fm.idio_covariance, np.diag(fm.idio_variances[-1]))
