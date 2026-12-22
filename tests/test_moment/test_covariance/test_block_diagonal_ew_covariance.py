"""Tests for covariance estimation with supplied and inferred asset groups."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn as sk
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.exceptions import NotFittedError

from skfolio.exceptions import NonPositiveVarianceError
from skfolio.moments import BlockDiagonalEWCovariance, EWCovariance, EWMu
from skfolio.prior import EmpiricalPrior
from skfolio.utils.stats import corr_to_cov, cov_to_corr


def _blocks(cov, threshold=0.5, known_groups=()):
    # Direct inputs let us check adjacent floating-point values at the strict cutoff.
    estimator = BlockDiagonalEWCovariance(
        corr_threshold=threshold, adaptive_corr_threshold=False
    )
    estimator.n_features_in_ = len(cov)
    estimator._initialize()
    return estimator._compute_block_diagonal_covariance(
        full_covariance=np.asarray(cov, dtype=float),
        available=np.ones(len(cov), dtype=bool),
        known_groups={tuple(group): None for group in known_groups},
    )


def _ew_returns(cov):
    # Undo the EW weights so that the last observation yields the target correlation.
    weights = np.exp2(np.arange(1 - len(cov), 1) / 126)
    return np.linalg.cholesky(cov).T / np.sqrt(weights[:, None])


@pytest.mark.parametrize("sign", [1, -1])
def test_incomplete_triangle(sign):
    corr = np.array([[1, 0.8, 0.79], [0.8, 1, 0.4], [0.79, 0.4, 1]])
    cov = corr_to_cov(corr, np.array([1.0, 2.0 * sign, 3.0]))
    covariance, labels = _blocks(cov)
    expected = cov.copy()
    expected[2, :2] = expected[:2, 2] = 0
    np.testing.assert_allclose(covariance, expected)
    np.testing.assert_array_equal(labels, [0, 0, 1])
    np.linalg.cholesky(covariance)


@pytest.mark.parametrize("threshold", [0.1, 0.5, 0.9])
def test_strict_cutoff(threshold):
    for rho in [np.nextafter(threshold, 0), threshold, np.nextafter(threshold, 1)]:
        covariance, _ = _blocks([[1, -rho], [-rho, 1]], threshold)
        assert covariance[0, 1] == (-rho if rho > threshold else 0)


@pytest.mark.parametrize(
    "threshold, expected", [(1.0, [0, 1, 1]), (np.nextafter(1.0, 0), [0, 0, 0])]
)
def test_per_asset_threshold_at_one(threshold, expected):
    # For identical assets with variance 3, division by sqrt(3) squared rounds the
    # correlation just above one. Only thresholds strictly below one allow a merge.
    cov = np.full((3, 3), 3.0)
    _, labels = _blocks(cov, threshold=np.array([threshold, 0.5, 0.5]))
    np.testing.assert_array_equal(labels, expected)


@pytest.mark.parametrize("ab, ac, bc", [(0.7071, 0.7071, 0.40), (0.999, 0.51, 0.49)])
def test_preserves_strong_pair_without_creating_near_singularity(ab, ac, bc):
    corr = np.array([[1, ab, ac], [ab, 1, bc], [ac, bc, 1]])
    covariance, _ = _blocks(corr)
    np.testing.assert_allclose(np.linalg.eigvalsh(covariance), [1 - ab, 1, 1 + ab])
    assert np.count_nonzero(covariance[0]) == 2


def test_empty_graph_and_single_asset():
    model = BlockDiagonalEWCovariance(corr_threshold=1).fit(np.ones((50, 2)))
    np.testing.assert_allclose(model.covariance_, np.eye(2))
    model.fit(np.ones((50, 1)))
    np.testing.assert_allclose(model.covariance_, [[1]])


def test_refit_with_different_centering():
    X = np.random.default_rng(42).standard_normal((100, 2))
    model = BlockDiagonalEWCovariance(assume_centered=False).fit(X)
    expected = EWCovariance(half_life=126, min_observations=40, assume_centered=False)
    np.testing.assert_allclose(model.location_, expected.fit(X).location_)
    model.set_params(assume_centered=True).fit(X)
    np.testing.assert_array_equal(model.location_, np.zeros(2))


def test_group_extension_requires_all_cross_pairs():
    original = np.array([[1, 0.8, 0.9], [0.8, 1, 0.6], [0.9, 0.6, 1]])
    covariance, _ = _blocks(original, known_groups=[[0, 1]])
    np.testing.assert_allclose(covariance, original)
    corr = np.array([[1, 0.25, 0.9], [0.25, 1, 0.3], [0.9, 0.3, 1]])
    assert _blocks(corr)[0][0, 2] == 0.9
    for threshold in (0.5, 1):
        covariance, labels = _blocks(corr, threshold, known_groups=[[0, 1]])
        np.testing.assert_array_equal(labels, [0, 0, 1])
        assert covariance[0, 1] == 0.25
        assert covariance[0, 2] == 0


def test_two_known_groups_and_missing_labels():
    corr = np.full((6, 6), 0.6)
    np.fill_diagonal(corr, 1)
    corr[0, 1] = corr[1, 0] = 0.49
    corr[4:, :4] = corr[:4, 4:] = 0
    labels = np.array(["A", "B", "A", "B", None, np.nan], dtype=object)
    X = _ew_returns(corr)
    m = BlockDiagonalEWCovariance(min_observations=6, adaptive_corr_threshold=False)
    for threshold, expected in [
        (1, [0, 1, 0, 1, 2, 3]),
        (0.5, [0, 1, 0, 1, 2, 2]),
        (0.4, [0, 0, 0, 0, 1, 1]),
        (0, [0, 0, 0, 0, 1, 1]),
    ]:
        m.set_params(corr_threshold=threshold).fit(X, group_labels=labels)
        np.testing.assert_array_equal(m.labels_, expected)
    assert labels[4] is None
    assert np.isnan(labels[5])


def test_mixed_group_labels_with_inactive_assets():
    labels = np.array([1, "1", 1, "1", -1, None, pd.NA, np.nan, 1], dtype=object)
    labels.setflags(write=False)
    corr = np.full((len(labels), len(labels)), 0.6)
    np.fill_diagonal(corr, 1)
    active = np.ones_like(corr, dtype=bool)
    active[-3:, -1] = False
    model = BlockDiagonalEWCovariance(min_observations=5, corr_threshold=1)
    model.fit(_ew_returns(corr), group_labels=labels, active_mask=active)
    np.testing.assert_array_equal(model.labels_, [0, 1, 0, 1, 2, 3, 4, 5, -1])


def test_matches_full_complete_linkage():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 60))
    ew = EWCovariance(half_life=126, min_observations=40, nearest=False).fit(X)
    corr = np.abs(cov_to_corr(ew.covariance_)[0])
    for threshold in [0.1, 0.2, 0.3, 0.5]:
        model = BlockDiagonalEWCovariance(
            adaptive_corr_threshold=False, corr_threshold=threshold
        ).fit(X)
        distances = 1 - squareform(corr, checks=False)
        expected = fcluster(linkage(distances, "complete"), 1 - threshold, "distance")
        np.testing.assert_array_equal(
            np.equal.outer(model.labels_, model.labels_),
            np.equal.outer(expected, expected),
        )
        np.testing.assert_allclose(
            model.covariance_.diagonal(), ew.covariance_.diagonal()
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_blockwise_projection(dtype):
    X = np.tile([[1, 1, 0], [1, 1, 0], [0, 0, 1]], (40, 1)).astype(dtype)
    m = BlockDiagonalEWCovariance(nearest=False).fit(X)
    assert m.covariance_[0, 1] == m.covariance_[0, 0]
    for higham in (False, True):
        m.set_params(nearest=True, higham=higham).fit(X)
        np.linalg.cholesky(m.covariance_)
        np.testing.assert_array_equal(m.covariance_[2, :2], 0)


@pytest.mark.parametrize("bc, expected", [(0.85, [0, 0, 0]), (0.75, [0, 0, 1])])
def test_known_group_extension_uses_pairwise_thresholds(bc, expected):
    # A and C have 120 returns, B has 40. The thresholds are 0.50 for AC and 0.79 for AB
    # and BC. Only BC can prevent C from joining the supplied group AB.
    corr = np.array([[1, 0.72, 0.6], [0.72, 1, bc], [0.6, bc, 1]])
    X = np.zeros((120, 3))
    X[:80, 1] = np.nan
    X[-3:] = _ew_returns(corr)
    model = BlockDiagonalEWCovariance().fit(X, group_labels=[7, 7, -1])
    np.testing.assert_array_equal(model.labels_, expected)
    np.testing.assert_allclose(cov_to_corr(model.covariance_)[0][0, 1], 0.72)

    # The pairwise threshold must be the same whichever asset comes first.
    reverse = sk.clone(model).fit(X[:, ::-1], group_labels=[-1, 7, 7])
    np.testing.assert_allclose(reverse.covariance_[::-1, ::-1], model.covariance_)

    if bc == 0.85:
        # Without the label, AB fails its own threshold even though AC and BC pass.
        model.fit(X)
        assert model.labels_[0] != model.labels_[1] == model.labels_[2]


def test_adaptive_threshold_after_inactivity_and_missing_returns():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(240, 2))
    X[:, 1] = -0.65 * X[:, 0] + np.sqrt(1 - 0.65**2) * X[:, 1]
    active = np.ones_like(X, dtype=bool)
    active[80:90] = False
    X[90:110] = np.nan
    model = BlockDiagonalEWCovariance()
    for start, stop, count in [
        (0, 80, 80),
        (80, 100, 0),
        (100, 150, 40),
        (150, 240, 130),
    ]:
        model.partial_fit(X[start:stop], active_mask=active[start:stop])
        ref = sk.clone(model).fit(X[:stop], active_mask=active[:stop])
        np.testing.assert_array_equal(model.labels_, ref.labels_)
        np.testing.assert_allclose(model.covariance_, ref.covariance_)
        if count == 0:
            assert np.isnan(model.covariance_).all()
            continue
        weights = np.exp2(np.arange(1 - count, 1) / 126)
        threshold = max(0.5, 5 * np.linalg.norm(weights) / weights.sum())
        cov = model._ew_covariance.covariance_
        corr = cov_to_corr(cov)[0][0, 1]
        assert (model.labels_[0] == model.labels_[1]) == (abs(corr) > threshold)
        np.testing.assert_array_equal(model.covariance_.diagonal(), cov.diagonal())


@pytest.mark.parametrize("half_life", [20, 126])
@pytest.mark.parametrize("threshold", [0, 0.3])
def test_adaptive_threshold_uses_half_life(half_life, threshold):
    # The signs agree three times out of four, giving a correlation close to 0.5.
    X = np.tile([[1, 1], [-1, -1], [1, 1], [-1, 1]], (100, 1))
    model = BlockDiagonalEWCovariance(half_life=half_life, corr_threshold=threshold)
    model.fit(X)
    corr = cov_to_corr(model._ew_covariance.covariance_)[0][0, 1]
    assert 0.45 < corr < 0.55
    assert (model.labels_[0] == model.labels_[1]) == (half_life == 126)
    model.set_params(adaptive_corr_threshold=False).fit(X)
    np.testing.assert_array_equal(model.labels_, [0, 0])


def test_adaptive_threshold_converges_to_fixed_threshold():
    # The default EW weights give a threshold just above 0.50 at 102 observations. An
    # additional zero return leaves the correlation unchanged and lowers the threshold
    # to 0.50.
    X = np.zeros((103, 2))
    corr = np.array([[1, 0.501], [0.501, 1]])
    X[100:102] = np.linalg.cholesky(corr).T / np.sqrt(np.exp2([[-1 / 126], [0]]))
    model = BlockDiagonalEWCovariance().fit(X[:102])
    np.testing.assert_array_equal(model.labels_, [0, 1])
    model.partial_fit(X[102:])
    np.testing.assert_array_equal(model.labels_, [0, 0])
    np.testing.assert_allclose(cov_to_corr(model.covariance_)[0], corr)


def test_adaptive_threshold_with_short_initial_window():
    X = np.random.default_rng(43).normal(size=(100, 2))
    X[:, 1] += 5 * X[:, 0]
    model = BlockDiagonalEWCovariance(min_observations=5, window_size=20).fit(X)
    np.testing.assert_array_equal(model.labels_, [0, 1])
    model.partial_fit(X[:20])
    np.testing.assert_array_equal(model.labels_, [0, 0])
    model.fit(X, group_labels=["A", "A"])
    np.testing.assert_array_equal(model.labels_, [0, 0])


@pytest.mark.parametrize("nearest", [True, False])
def test_common_observations_for_known_pair_only(nearest):
    rng = np.random.default_rng(41)
    X = rng.normal(size=(525, 3))
    X[:, 1] = 0.95 * X[:, 0] + np.sqrt(1 - 0.95**2) * X[:, 1]
    X[:-40, 1] = np.nan
    active = np.isfinite(X)
    ew = EWCovariance(half_life=126, min_observations=40, nearest=False)
    model = BlockDiagonalEWCovariance(corr_threshold=0.3, nearest=nearest)
    model.fit(X, active_mask=active)
    original, std = cov_to_corr(model._ew_covariance.covariance_)
    assert 0.3 < original[0, 1] < 0.7
    assert model.covariance_[0, 1] == 0
    model.fit(X, group_labels=[7, 7, -1], active_mask=active)
    np.testing.assert_array_equal(model.covariance_, model.covariance_.T)
    np.testing.assert_array_equal(
        model.covariance_.diagonal(), model._ew_covariance.covariance_.diagonal()
    )
    estimated, new_std = cov_to_corr(model.covariance_)
    common, _ = cov_to_corr(ew.fit(X[-40:]).covariance_)
    np.testing.assert_allclose(new_std, std)
    np.testing.assert_allclose(estimated[0, 1], common[0, 1])
    assert estimated[0, 1] > 0.9


def _assert_merged_covariance(model, X):
    """Check shared-history correlations and full-history variances after a merge.

    Parameters
    ----------
    model : BlockDiagonalEWCovariance
        Fitted estimator with all assets in one group.

    X : ndarray of shape (n_observations, n_assets)
        Returns over the expected estimation window, including any holidays.
    """
    reference = EWCovariance(
        half_life=model.half_life,
        min_observations=model.min_observations,
        assume_centered=model.assume_centered,
        nearest=False,
    ).fit(X[np.isfinite(X).all(axis=1)])
    np.testing.assert_array_equal(model.labels_, np.zeros(X.shape[1], dtype=int))
    np.testing.assert_allclose(
        cov_to_corr(model.covariance_)[0], cov_to_corr(reference.covariance_)[0]
    )
    np.testing.assert_array_equal(
        model.covariance_.diagonal(), model._ew_covariance.covariance_.diagonal()
    )
    np.linalg.cholesky(model.covariance_)


@pytest.mark.parametrize("use_active_mask", [False, True])
@pytest.mark.parametrize("assume_centered", [False, True])
def test_merged_group_with_late_listing(use_active_mask, assume_centered):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(120, 3))
    X[:, 1:] = X[:, :1] + 0.15 * X[:, 1:]
    X[:80, 1] = np.nan
    model = BlockDiagonalEWCovariance(
        half_life=40,
        min_observations=20,
        assume_centered=assume_centered,
        corr_threshold=0.4,
        adaptive_corr_threshold=False,
    )
    active = np.isfinite(X) if use_active_mask else None
    model.fit(X, group_labels=[1, 1, -1], active_mask=active)
    _assert_merged_covariance(model=model, X=X[80:])
    corr, _ = cov_to_corr(model.covariance_)
    original, _ = cov_to_corr(model._ew_covariance.covariance_)
    assert original[0, 1] < 0.85
    assert corr[0, 1] > 0.95

    incremental = sk.clone(model)
    for batch in (slice(0, 72), slice(72, 103), slice(103, None)):
        incremental.partial_fit(
            X[batch],
            group_labels=[1, 1, -1],
            active_mask=active[batch] if active is not None else None,
        )
    np.testing.assert_allclose(incremental.covariance_, model.covariance_)


@pytest.mark.parametrize("late_member", [4, 5])
def test_merged_groups_use_their_own_history(late_member):
    X = np.random.default_rng(42).standard_normal((620, 6))
    X[:, 1:3] += 5 * X[:, :1]
    X[:, 4:] += 5 * X[:, 3:4]
    X[:480, 1] = np.nan
    X[:320, late_member] = np.nan
    labels = [1, 1, -1, 2, 2, -1]
    model = BlockDiagonalEWCovariance()

    # The first pair starts sharing observations at the batch boundary. The second
    # group must retain its earlier observations when the new listing arrives.
    model.partial_fit(X[:480], group_labels=labels)
    model.partial_fit(X[480:520], group_labels=labels)
    np.testing.assert_array_equal(model.labels_, [0, 0, 1, 2, 2, 2])
    model.partial_fit(X[520:], group_labels=labels)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1])

    # The third asset shares the entire history of the first pair. Its addition
    # should leave the pair's estimate equal to the one obtained without discovery.
    known = BlockDiagonalEWCovariance(corr_threshold=1).fit(X, group_labels=labels)
    np.testing.assert_allclose(model.covariance_[:2, :2], known.covariance_[:2, :2])
    if late_member == 4:
        np.testing.assert_allclose(
            model.covariance_[3:5, 3:5], known.covariance_[3:5, 3:5]
        )
    else:
        np.testing.assert_array_equal(
            model.covariance_[3:, 3:], model._ew_covariance.covariance_[3:, 3:]
        )


@pytest.mark.parametrize("use_active_mask", [False, True])
def test_merged_group_with_holidays_and_late_inferred_asset(use_active_mask):
    X = np.random.default_rng(42).standard_normal((300, 3))
    X[:, 1:] += 5 * X[:, :1]
    X[:150, 2] = np.nan
    active = np.isfinite(X) if use_active_mask else None
    X[17::13, 1] = np.nan
    model = BlockDiagonalEWCovariance().fit(
        X, group_labels=[1, 1, -1], active_mask=active
    )
    np.testing.assert_array_equal(model.labels_, [0, 0, 0])
    np.testing.assert_array_equal(model.covariance_, model._ew_covariance.covariance_)
    assert model._return_buffer is None


@pytest.mark.parametrize("flat", [False, True])
def test_merged_group_falls_back_until_shared_correlation_is_available(flat):
    X = np.random.default_rng(42).standard_normal((160, 3))
    X[:, 1:] += 5 * X[:, :1]
    X[:40, 1] = np.nan
    # The known pair has enough history. The inferred member has either 39 shared
    # observations or zero variance over the shared history.
    if flat:
        X[80:120, 2] = 0
    else:
        X[80, 2] = np.nan
    model = BlockDiagonalEWCovariance(adaptive_corr_threshold=False, corr_threshold=0.1)
    labels = np.tile([1, 1, -1], (len(X), 1))
    labels[:80] = -1
    model.fit(X[:120], group_labels=labels[:120])
    np.testing.assert_array_equal(model.labels_, [0, 0, 0])
    np.testing.assert_array_equal(model.covariance_, model._ew_covariance.covariance_)
    model.partial_fit(X[120:], group_labels=labels[120:])
    _assert_merged_covariance(model=model, X=X[80:])


def test_merged_group_waits_for_all_known_groups():
    X = np.random.default_rng(42).standard_normal((200, 5))
    X[:, 1:] += 5 * X[:, :1]
    X[:80, 1] = np.nan
    X[:100, 4] = np.nan
    labels = [1, 1, 2, 2, 2]
    model = BlockDiagonalEWCovariance(min_observations=100)

    # Only two of the three members of the second group are available. The first
    # group must not replace its correlations in isolation.
    model.fit(X[:-1], group_labels=labels)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, -1])
    np.testing.assert_array_equal(
        model.covariance_[:4, :4], model._ew_covariance.covariance_[:4, :4]
    )

    model.partial_fit(X[-1:], group_labels=labels)
    _assert_merged_covariance(model=model, X=X[100:])


def test_merged_group_buffer_lifecycle():
    X = np.random.default_rng(42).standard_normal((230, 3))
    X[:, 1:] += 5 * X[:, :1]
    X[:60, 1] = np.nan
    labels = ["issuer", "issuer", None]
    model = BlockDiagonalEWCovariance()
    model.fit(X)
    assert model._return_buffer is None
    model.set_params(corr_threshold=1).fit(X, group_labels=labels)
    assert model._return_buffer is None

    # The second member has no returns before its listing. Only observations after
    # that date can contribute to the group's shared history.
    model.set_params(corr_threshold=0).fit(X[:50], group_labels=labels)
    assert model._return_buffer is None
    model.partial_fit(X[50:75], group_labels=labels)
    assert model._return_buffer is not None
    np.testing.assert_array_equal(model._return_buffer, X[60:75])
    model.partial_fit(X[75:90])
    assert model._return_buffer is None
    model.partial_fit(X[90:], group_labels=labels)
    _assert_merged_covariance(model=model, X=X[90:])

    # The initial window can exclude the listing date, leaving matching histories.
    model.set_params(window_size=120).fit(X, group_labels=labels)
    assert model._return_buffer is None
    np.testing.assert_array_equal(model.covariance_, model._ew_covariance.covariance_)


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 3, 0, 1]])
def test_merged_groups_use_most_recent_label_change(order):
    X = np.random.default_rng(26).standard_normal((310, 4))
    X[:, 1:] = X[:, :1] + 0.12 * X[:, 1:]
    X[:100, 1] = np.nan
    labels = np.tile([7, 7, 9, 9], (len(X), 1))
    labels[235:, 2:] = 10
    X, labels = X[:, order], labels[:, order]

    # Both groups have enough shared observations. The label change limits the
    # merged history to 75 observations, even though the late listing has 210.
    model = BlockDiagonalEWCovariance().fit(X, group_labels=labels)
    _assert_merged_covariance(model=model, X=X[235:])
    incremental = sk.clone(model)
    incremental.partial_fit(X[:235], group_labels=labels[:235])
    incremental.partial_fit(X[235:], group_labels=labels[235:])
    np.testing.assert_allclose(incremental.covariance_, model.covariance_)


@pytest.mark.parametrize("batch_size", [1, 7, 45, 136])
@pytest.mark.parametrize(
    "half_life, min_observations, window", [(12, 10, 96), (5, 40, 60), (5, 41, 62)]
)
def test_merged_group_rolling_history(batch_size, half_life, min_observations, window):
    X = np.random.default_rng(13).standard_normal((290, 4))
    X[:, 1:] += 4 * X[:, :1]
    active = np.ones_like(X, dtype=bool)
    active[:30, 1] = False
    # With a short half-life, eight half-lives alone would leave too few shared
    # observations whenever the window includes a holiday.
    X[::19, 3] = np.nan
    labels = [1, 1, 2, 2]
    model = BlockDiagonalEWCovariance(
        half_life=half_life,
        min_observations=min_observations,
        adaptive_corr_threshold=False,
        nearest=False,
    )
    for start in range(0, len(X), batch_size):
        batch = slice(start, start + batch_size)
        model.partial_fit(X[batch], active_mask=active[batch], group_labels=labels)

    _assert_merged_covariance(model=model, X=X[-window:])
    assert model._return_buffer is not None
    assert len(model._return_buffer) == window
    reference = sk.clone(model).fit(X, active_mask=active, group_labels=labels)
    np.testing.assert_allclose(model.covariance_, reference.covariance_)


@pytest.mark.parametrize("change", [None, "members", "label"])
def test_merged_group_membership_change_and_reactivation(change):
    X = np.random.default_rng(61).normal(size=(220, 4))
    X[:, 1:] += 5 * X[:, :1]
    active = np.ones_like(X, dtype=bool)
    active[:40, 1] = False
    active[120:130, 3] = False
    labels = np.tile([7, 7, -1, -1], (len(X), 1))
    if change == "members":
        labels[150:, 2] = 7
    elif change == "label":
        labels[150:, :2] = 8
    model = BlockDiagonalEWCovariance(
        min_observations=20, adaptive_corr_threshold=False, corr_threshold=0.25
    )
    # The label changes between batches, whereas the membership changes within one.
    split = 150 if change == "label" else 145
    for batch in (slice(0, split), slice(split, 165)):
        model.partial_fit(
            X[batch], active_mask=active[batch], group_labels=labels[batch]
        )

    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0])
    if change:
        # The new known group has only 15 observations with unchanged membership.
        np.testing.assert_array_equal(
            model.covariance_, model._ew_covariance.covariance_
        )

    model.partial_fit(X[165:], active_mask=active[165:], group_labels=labels[165:])
    start = 150 if change else 130
    _assert_merged_covariance(model=model, X=X[start:])
    reference = sk.clone(model).fit(X, active_mask=active, group_labels=labels)
    np.testing.assert_allclose(model.covariance_, reference.covariance_)


@pytest.mark.parametrize("batch_size", [1, 7, 23])
def test_incremental_dynamic_groups(batch_size):
    rng = np.random.default_rng(43)
    X = rng.normal(size=(127, 5))
    X[:, 1:3] += X[:, :1] * 2
    X[79::5, 1] = np.nan
    active = np.ones_like(X, dtype=bool)
    active[28:32, 0] = False
    X[~active] = np.nan
    labels = np.tile([7, 7, -1, 3, -1], (len(X), 1))
    labels[56:72, 2] = 7
    m = BlockDiagonalEWCovariance(half_life=15, min_observations=None, corr_threshold=1)
    ref = sk.clone(m).fit(X, active_mask=active, group_labels=labels)
    for start in range(0, len(X), batch_size):
        a = slice(start, start + batch_size)
        m.partial_fit(X[a], group_labels=labels[a], active_mask=active[a])
    np.testing.assert_allclose(m.covariance_, ref.covariance_)
    np.testing.assert_array_equal(m.labels_, ref.labels_)
    joint = X[72:, :2]
    joint = joint[np.isfinite(joint).all(axis=1)]
    expected = cov_to_corr(EWCovariance(half_life=15).fit(joint).covariance_)[0]
    np.testing.assert_allclose(cov_to_corr(m.covariance_)[0][:2, :2], expected)
    m.partial_fit(X[-1:])
    assert np.count_nonzero(m.covariance_) == X.shape[1]


def test_asset_in_warmup_cannot_prevent_merge():
    corr = np.array([[1, 0.615, 0.771], [0.615, 1, 0.434], [0.771, 0.434, 1]])
    X = np.vstack(([0.0, 0.0, np.nan], _ew_returns(corr)))
    model = BlockDiagonalEWCovariance(
        min_observations=3, adaptive_corr_threshold=False
    ).fit(X)
    assert model.labels_[0] == model.labels_[2] != model.labels_[1]

    model.set_params(min_observations=4).fit(X)
    np.testing.assert_array_equal(model.labels_, [0, 0, -1])
    assert cov_to_corr(model.covariance_)[0][0, 1] == pytest.approx(0.615)
    assert np.isnan(model.covariance_[2]).all()


def test_warmup_preserves_known_group_history():
    X = np.random.default_rng(41).normal(size=(110, 2))
    X[:, 1] += 3 * X[:, 0]
    X[:60, 1] = np.nan
    labels = [1, 1]
    model = BlockDiagonalEWCovariance(corr_threshold=1, min_observations=50)
    model.fit(X[:-1], group_labels=labels)
    np.testing.assert_array_equal(model.labels_, [0, -1])
    model.partial_fit(X[-1:], group_labels=labels)
    ref = sk.clone(model).fit(X, group_labels=labels)
    np.testing.assert_array_equal(model.labels_, [0, 0])
    np.testing.assert_allclose(model.covariance_, ref.covariance_)
    assert cov_to_corr(model.covariance_)[0][0, 1] > 0.9


def test_warmup_and_inactive():
    X = np.random.default_rng(11).normal(size=(30, 4))
    X[:, 1] += 3 * X[:, 0]
    active = np.ones_like(X, dtype=bool)
    active[:-1, 2] = False
    active[-1, 3] = False
    X[~active] = np.nan
    m = BlockDiagonalEWCovariance(half_life=40, min_observations=5, corr_threshold=1)
    m.fit(X, group_labels=[0, 0, 0, 0], active_mask=active)
    np.testing.assert_array_equal(m.labels_, [0, 0, -1, -1])
    assert np.isfinite(m.covariance_[:2, :2]).all()
    assert np.isnan(m.covariance_[2:]).all()
    assert np.isnan(m.covariance_[:, 2:]).all()


def test_fixed_labels_restart_on_reactivation():
    X = np.random.default_rng(42).standard_normal((100, 3))
    X[:, 1] += 3 * X[:, 0]
    active = np.ones_like(X, dtype=bool)
    active[55:60, 1] = False
    labels = ["issuer", "issuer", None]
    ew = EWCovariance(half_life=30, min_observations=5, nearest=False)
    model = BlockDiagonalEWCovariance(
        half_life=30, min_observations=5, corr_threshold=1
    )
    ref = sk.clone(model).fit(
        X, group_labels=np.tile(labels, (len(X), 1)), active_mask=active
    )
    for batch in (slice(0, 40), slice(40, 70), slice(70, 100)):
        model.partial_fit(X[batch], group_labels=labels, active_mask=active[batch])
    np.testing.assert_array_equal(model.labels_, ref.labels_)
    np.testing.assert_allclose(model.covariance_, ref.covariance_)
    expected = cov_to_corr(ew.fit(X[60:, :2]).covariance_)[0]
    np.testing.assert_allclose(cov_to_corr(model.covariance_)[0][:2, :2], expected)


def test_failed_refit_resets_covariance():
    X = np.random.default_rng(42).standard_normal((100, 4))
    model = BlockDiagonalEWCovariance().fit(X)
    with pytest.raises(ValueError, match="active_mask"):
        model.fit(X, active_mask=np.ones((len(X), 1), dtype=bool))
    with pytest.raises(NotFittedError):
        model.score(X)

    model.fit(X[:, :2])
    expected = sk.clone(model).fit(X[:, :2])
    np.testing.assert_allclose(model.covariance_, expected.covariance_)
    np.testing.assert_array_equal(model.labels_, expected.labels_)


@pytest.mark.parametrize("method", ["fit", "partial_fit"])
def test_warning_only_once_and_refit(method):
    X = pd.DataFrame(
        np.random.default_rng(44).normal(size=(200, 2)), columns=["ABC.A", "ABC.B"]
    )
    m = BlockDiagonalEWCovariance(half_life=80, corr_threshold=1)
    labels = [1, 1]
    with pytest.warns(UserWarning, match="absolute correlations") as messages:
        frame = inspect.currentframe()
        assert frame is not None
        line = frame.f_lineno + 1
        getattr(m, method)(X, group_labels=labels)
    assert messages[0].filename == __file__
    assert messages[0].lineno == line
    message = str(messages[0].message)
    assert "assets ABC.A and ABC.B" in message
    assert "prevent" not in message
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.partial_fit(X, group_labels=labels)
    with pytest.warns(UserWarning, match="prevent"):
        m.set_params(corr_threshold=0).fit(X, group_labels=labels)


def test_warning_reports_weakest_pair_by_absolute_correlation():
    corr = [[1, 0.1, 0.6], [0.1, 1, -0.02], [0.6, -0.02, 1]]
    with pytest.warns(UserWarning, match=r"assets 1 and 2, correlation -0\.020"):
        BlockDiagonalEWCovariance(min_observations=3).fit(
            _ew_returns(corr), group_labels=["A"] * 3
        )


def test_group_size_warning_uses_initial_window():
    X = np.random.default_rng(42).standard_normal((80, 12))
    model = BlockDiagonalEWCovariance(window_size=10, min_observations=10)
    with pytest.warns(UserWarning, match="12 assets, 10 shared observations"):
        model.fit(X, group_labels=["A"] * 12)


def test_group_size_warning_before_shared_correlations_are_ready():
    X = np.random.default_rng(42).standard_normal((100, 50))
    # Every asset has at least 98 returns, but only five observations are shared.
    X[np.arange(95), np.arange(95) % 50] = np.nan
    model = BlockDiagonalEWCovariance(corr_threshold=1)
    labels = ["A"] * 50
    with pytest.warns(
        UserWarning, match="50 assets, 5 shared observations"
    ) as messages:
        model.fit(X, group_labels=labels)
    assert "correlation " not in str(messages[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.partial_fit(X[-1:], group_labels=labels)


def test_broad_label_warning():
    X = np.random.default_rng(22).normal(size=(4, 8))
    with pytest.warns(UserWarning, match="8 assets, 4 shared observations"):
        BlockDiagonalEWCovariance(min_observations=4).fit(X, group_labels=[0] * 8)


def test_default_estimator_and_warmup():
    X = np.random.default_rng(42).standard_normal((100, 4))
    m = BlockDiagonalEWCovariance()
    m.partial_fit(X[:39])
    assert np.isnan(m.covariance_).all()
    m.partial_fit(X[39:40])
    assert np.isfinite(m.covariance_).all()
    m.partial_fit(X[40:])
    expected = EWCovariance(half_life=126, min_observations=40, nearest=False).fit(X)
    np.testing.assert_allclose(m._ew_covariance.covariance_, expected.covariance_)
    np.testing.assert_allclose(
        m.covariance_, BlockDiagonalEWCovariance().fit(X).covariance_
    )


def test_missing_data_tags():
    assert sk.utils.get_tags(BlockDiagonalEWCovariance()).input_tags.allow_nan


def test_metadata_routing():
    X = pd.DataFrame(
        np.random.default_rng(46).normal(size=(60, 3)), columns=list("ABC")
    )
    X["B"] += 2 * X["A"]
    with sk.config_context(enable_metadata_routing=True):
        est = BlockDiagonalEWCovariance(corr_threshold=1).set_fit_request(
            group_labels=True
        )
        prior = EmpiricalPrior(covariance_estimator=est)
        prior.fit(X, group_labels=["A", "A", None])
    model = prior.covariance_estimator_
    np.testing.assert_array_equal(model.feature_names_in_, X.columns)
    np.testing.assert_array_equal(model.labels_, [0, 0, 1])
    expected = EWCovariance(half_life=126, min_observations=40).fit(X)
    np.testing.assert_allclose(model.covariance_[:2, :2], expected.covariance_[:2, :2])


@pytest.mark.parametrize("window_size", [25, 100])
def test_group_changes_in_initial_window(window_size):
    X = np.random.default_rng(411).standard_normal((80, 3))
    X[:, 1:] += 3 * X[:, :1]
    labels = np.tile([7, 7, -1], (len(X), 1))
    labels[20:35, 2] = 7
    active = np.ones_like(X, dtype=bool)
    active[40:45, 1] = False
    ew = EWCovariance(half_life=20, min_observations=5, window_size=window_size)
    model = BlockDiagonalEWCovariance(
        half_life=20, min_observations=5, window_size=window_size, corr_threshold=1
    )
    model.fit(X, group_labels=labels, active_mask=active)
    joint = X[max(45, len(X) - window_size) :, :2]
    expected = cov_to_corr(ew.fit(joint).covariance_)[0]
    np.testing.assert_allclose(cov_to_corr(model.covariance_)[0][:2, :2], expected)


def test_window_size_only_applies_to_first_partial_fit():
    X = np.random.default_rng(42).standard_normal((100, 3))
    X[:, 1] += 3 * X[:, 0]
    labels = np.tile([7, 7, -1], (len(X), 1))
    active = np.ones_like(X, dtype=bool)
    active[:35, 1] = False
    model = BlockDiagonalEWCovariance(window_size=20, min_observations=5)
    for batch in (slice(0, 50), slice(50, 100)):
        model.partial_fit(
            X[batch], group_labels=labels[batch], active_mask=active[batch]
        )

    # We keep the last 20 observations of the first batch and all 50 of the second.
    reference = sk.clone(model).set_params(window_size=None)
    reference.fit(X[30:], group_labels=labels[30:], active_mask=active[30:])
    np.testing.assert_array_equal(model.labels_, reference.labels_)
    np.testing.assert_allclose(model.covariance_, reference.covariance_)


@pytest.mark.parametrize("assume_centered", [True, False])
def test_three_members_joint_observations_and_first_window(assume_centered):
    X = np.random.default_rng(445).normal(size=(140, 3))
    X[:, 1:] += 2 * X[:, :1]
    X[45::7, 1] = np.nan
    X[53::6, 2] = np.nan
    labels = ["issuer"] * 3
    est = EWCovariance(
        assume_centered=assume_centered,
        min_observations=5,
        half_life=26,
        window_size=40,
        nearest=False,
    )
    m = BlockDiagonalEWCovariance(**est.get_params(), corr_threshold=1)
    m.fit(X[:90], group_labels=labels)
    for start, stop in [(90, 91), (91, 100), (100, 140)]:
        m.partial_fit(X[start:stop], group_labels=labels)
    joint = X[50:]
    joint = joint[np.isfinite(joint).all(axis=1)]
    reference = sk.clone(est).set_params(window_size=None).fit(joint)
    np.testing.assert_allclose(
        cov_to_corr(m.covariance_)[0], cov_to_corr(reference.covariance_)[0]
    )
    np.testing.assert_allclose(
        m.covariance_.diagonal(), m._ew_covariance.covariance_.diagonal()
    )
    np.linalg.cholesky(m.covariance_)


def test_no_shared_observations_and_membership_restart():
    X = np.random.default_rng(412).normal(size=(90, 2))
    X[:, 1] += 5 * X[:, 0]
    X[30:50:2, 0] = np.nan
    X[31:50:2, 1] = np.nan
    X[50:55, 1] = 0.0
    m = BlockDiagonalEWCovariance(half_life=40, min_observations=5, corr_threshold=1)
    labels = ["A", "A"]
    m.fit(X[:29], group_labels=labels)
    m.partial_fit(X[29:30], group_labels=["A", None])
    # We wait for stable membership before checking the number of shared observations.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.partial_fit(X[30:34], group_labels=labels)
    with pytest.warns(UserWarning, match="2 assets, 0 shared observations"):
        m.partial_fit(X[34:50], group_labels=labels)
    np.testing.assert_allclose(m.covariance_, m._ew_covariance.covariance_)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.partial_fit(X[50:55], group_labels=labels)
    np.testing.assert_allclose(m.covariance_, m._ew_covariance.covariance_)
    m.partial_fit(X[55:], group_labels=labels)
    ref = EWCovariance(min_observations=5).fit(X[50:])
    np.testing.assert_allclose(
        cov_to_corr(m.covariance_)[0], cov_to_corr(ref.covariance_)[0]
    )


def test_known_groups_match_direct_complete_linkage():
    rng = np.random.default_rng(723)
    X = rng.normal(size=(100, 13))
    X[:, 1] += 3 * X[:, 0]
    X[:, 3:5] += 2 * X[:, 2:3]
    initial = [[0, 1], [2, 3, 4], *[[i] for i in range(5, 13)]]
    labels = np.repeat(np.arange(len(initial)), [len(g) for g in initial])
    ew = EWCovariance(half_life=126, min_observations=40, nearest=False).fit(X)
    corr = np.abs(cov_to_corr(ew.covariance_)[0])
    for cutoff in (0.01, 0.05, 0.10, 0.50):
        groups = initial.copy()
        while len(groups) > 1:
            rho, i, j = max(
                (corr[np.ix_(left, right)].min(), i, j)
                for i, left in enumerate(groups)
                for j, right in enumerate(groups[:i])
            )
            if rho <= cutoff:
                break
            groups[j] = groups[j] + groups.pop(i)
        m = BlockDiagonalEWCovariance(
            adaptive_corr_threshold=False, corr_threshold=cutoff
        ).fit(X, group_labels=labels)
        assert len(np.unique(m.labels_)) == len(groups)
        for group in groups:
            assert len(np.unique(m.labels_[group])) == 1


@pytest.mark.parametrize("split", [39, 40, 41])
@pytest.mark.parametrize("assume_centered", [True, False])
def test_flat_shared_history_recovers_without_restarting(split, assume_centered):
    X = np.random.default_rng(108).normal(size=(101, 2)) * 0.01
    X[:60, 1] = np.nan
    X[60:100, 0] = 0
    X[100] = [0.02, 0.04]
    labels = ["A", "A"]
    model = BlockDiagonalEWCovariance(assume_centered=assume_centered, corr_threshold=1)
    model.fit(X[: 60 + split], group_labels=labels)
    if split == 39:
        model.partial_fit(X[99:100], group_labels=labels)
    if split <= 40:
        # The seasoned asset still has a valid full-history variance. Both members keep
        # their full-history covariance until the shared correlation is defined.
        np.testing.assert_array_equal(
            model.covariance_, model._ew_covariance.covariance_
        )
        np.linalg.cholesky(model.covariance_)
        model.partial_fit(X[100:], group_labels=labels)
    shared = EWCovariance(
        half_life=126, min_observations=40, assume_centered=assume_centered
    ).fit(X[60:])
    np.testing.assert_allclose(
        cov_to_corr(model.covariance_)[0], cov_to_corr(shared.covariance_)[0]
    )
    np.testing.assert_allclose(
        model.covariance_, sk.clone(model).fit(X, group_labels=labels).covariance_
    )


def test_group_change_with_flat_returns_preserves_full_history():
    X = np.random.default_rng(108).normal(size=(100, 2))
    X[:60, 0] += 4 * X[:60, 1]
    X[60:, 0] = 0
    labels = np.full(X.shape, -1)
    labels[60:] = 0
    model = BlockDiagonalEWCovariance(corr_threshold=1).fit(X, group_labels=labels)
    assert model.covariance_[0, 1] > 0
    np.testing.assert_array_equal(model.covariance_, model._ew_covariance.covariance_)
    X[:, 0] = 0
    with pytest.raises(NonPositiveVarianceError):
        model.fit(X, group_labels=labels)


def test_incremental_routing_with_active_mask():
    X = np.random.default_rng(402).normal(size=(50, 4))
    X[:, 1] += 2 * X[:, 0]
    active = np.ones_like(X, dtype=bool)
    active[-2:, 2] = False
    X[~active] = np.nan
    with sk.config_context(enable_metadata_routing=True):
        estimator = BlockDiagonalEWCovariance(
            half_life=40, min_observations=5, corr_threshold=1
        ).set_partial_fit_request(group_labels=True)
        prior = EmpiricalPrior(
            mu_estimator=EWMu(min_observations=5), covariance_estimator=estimator
        )
        for batch in [slice(0, 40), slice(40, 50)]:
            prior.partial_fit(
                X[batch], group_labels=[1, 1, -1, -1], active_mask=active[batch]
            )
    m = prior.covariance_estimator_
    np.testing.assert_array_equal(m.labels_, [0, 0, -1, 1])
    assert np.isnan(m.covariance_[2]).all()


def test_validation():
    X = np.eye(3)
    with pytest.raises(ValueError, match="adaptive_corr_threshold"):
        BlockDiagonalEWCovariance(adaptive_corr_threshold=1).fit(X)
    for threshold in (-0.1, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="corr_threshold"):
            BlockDiagonalEWCovariance(corr_threshold=threshold).fit(X)
    with pytest.raises(ValueError, match="group_labels"):
        BlockDiagonalEWCovariance().fit(X, group_labels=[1, 2])
    with pytest.raises(ValueError, match="half_life"):
        BlockDiagonalEWCovariance(half_life=0).fit(X)
    with pytest.raises(ValueError, match="min_observations"):
        BlockDiagonalEWCovariance(min_observations=0).fit(X)
    with pytest.raises(ValueError, match="window_size"):
        BlockDiagonalEWCovariance(window_size=0).fit(X)
