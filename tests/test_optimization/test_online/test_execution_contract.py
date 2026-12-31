"""Execution boundaries for the port of Carlo's online framework."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from skfolio.measures import PerfMeasure
from skfolio.model_selection import OnlineGridSearch, online_predict
from skfolio.optimization.online import (
    AdaGrad,
    ExponentiatedGradient,
    OnlineMovingAverageReversion,
    PassiveAggressiveMeanReversion,
)
from skfolio.optimization.online._loser import FollowTheLoser
from skfolio.optimization.online._winner import FollowTheWinner


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_loss_uses_pre_observation_target(kind):
    model = (
        FollowTheWinner(learning_rate=2.0, update_mode="omd")
        if kind == "winner"
        else FollowTheLoser(strategy="pamr", epsilon=0.5)
    )
    X = np.array([[0.2, -0.1], [-0.1, 0.3]])
    before = np.array([0.5, 0.5])
    cumulative = 0.0
    for row in X:
        model.partial_fit(row)
        expected = -np.log(before @ (1 + row))
        assert_allclose(model.loss_, expected)
        cumulative += expected
        before = model.weights_.copy()
    if kind == "winner":
        assert_allclose(model.cumulative_loss_, cumulative)


@pytest.mark.parametrize("strategy", ["eg", "pamr", "olmar", "rmr", "cwmr"])
def test_turnover_uses_fresh_external_holdings_including_cold_start(strategy):
    model = (
        FollowTheWinner(strategy=strategy, learning_rate=0.2)
        if strategy == "eg"
        else FollowTheLoser(strategy=strategy)
    )
    model.set_params(max_turnover=0.0, previous_weights=[0.8, 0.2])
    model.partial_fit([0.2, -0.1])
    assert_allclose(model.weights_, [0.8, 0.2], atol=1e-7)
    model.set_params(previous_weights={"a": 0.2, "b": 0.8})
    # Use positional holdings here; named alignment has its own test.
    model.set_params(previous_weights=[0.2, 0.8]).partial_fit([-0.1, 0.2])
    assert_allclose(model.weights_, [0.2, 0.8], atol=1e-7)


def test_zero_turnover_does_not_project_actual_holdings_into_feasibility():
    from skfolio.optimization.online._projection import project_with_turnover

    anchor = np.array([0.9, 0.1])
    with pytest.raises((ValueError, RuntimeError), match=r"holdings|projection failed"):
        project_with_turnover(
            [0.5, 0.5],
            previous_weights=anchor,
            max_turnover=0,
            lower=0,
            upper=0.6,
            budget=1,
        )
    assert_allclose(anchor, [0.9, 0.1])


def test_positive_turnover_cap_rejects_infeasible_funding():
    from skfolio.optimization.online._projection import project_with_turnover

    with pytest.raises((ValueError, RuntimeError), match=r"holdings|projection failed"):
        project_with_turnover(
            [0.5, 0.5],
            previous_weights=[0, 0],
            max_turnover=0.1,
            lower=0,
            upper=1,
            budget=1,
        )


def test_mixed_eg_target_is_next_engine_reference():
    model = FollowTheWinner(
        update_mode="omd", learning_rate=2, eg_tilde=True, eg_tilde_alpha=0.3
    )
    model.partial_fit([0.2, -0.1])
    assert_allclose(model.weights_, model._foco_engine._x_t)


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_warmup_only_final_target_uses_entry_holdings(kind):
    model = (
        FollowTheWinner(learning_rate=0.5, update_mode="omd")
        if kind == "winner"
        else FollowTheLoser(strategy="pamr", epsilon=0.5)
    )
    model.set_params(max_turnover=0, previous_weights=[0.8, 0.2])
    model.fit(np.array([[0.2, -0.1], [-0.1, 0.3], [0.1, -0.1]]))
    assert_allclose(model.initial_weights_, [0.5, 0.5])
    assert not np.allclose(model.all_weights_[1], [0.8, 0.2])
    assert_allclose(model.weights_, [0.8, 0.2], atol=1e-7)
    assert model.n_observations_ == 3
    with pytest.raises(ValueError, match="row-aligned"):
        model.partial_fit([[0.1, -0.1], [-0.1, 0.1]])


def test_failure_requires_reset_before_continuing():
    model = FollowTheWinner(
        max_turnover=0, previous_weights=[0.9, 0.1], max_weights=0.6
    )
    with pytest.raises((ValueError, RuntimeError), match=r"holdings|projection failed"):
        model.partial_fit([0.1, -0.1])
    with pytest.raises(RuntimeError, match="reset"):
        model.partial_fit([0.0, 0.0])
    model.set_params(previous_weights=[0.5, 0.5]).fit([[0.0, 0.0]])
    assert_allclose(model.weights_, [0.5, 0.5])


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_learning_does_not_book_wealth_or_trades(kind):
    model = FollowTheWinner() if kind == "winner" else FollowTheLoser(strategy="olmar")
    model.fit([[0.2, -0.1], [-0.1, 0.3]])
    assert not hasattr(model, "wealth_")
    assert not hasattr(model, "all_wealth_")
    assert not hasattr(model, "_current_previous_weights_")


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_evaluator_matches_manual_execution_with_drift_costs_and_turnover(kind):
    from sklearn.base import clone

    from skfolio.measures import RatioMeasure
    from skfolio.model_selection import online_score
    from skfolio.portfolio import Portfolio

    model = (
        FollowTheWinner(learning_rate=0.3, update_mode="omd")
        if kind == "winner"
        else FollowTheLoser(strategy="pamr", epsilon=0.7)
    )
    model.set_params(
        previous_weights=[0.6, 0.4],
        max_turnover=0.2,
        transaction_costs=0.002,
        management_fees=0.001,
        portfolio_params={"weight_drift": True},
    )
    X = np.random.default_rng(123).normal(0.002, 0.04, (14, 2))
    result = online_predict(model, X, warmup_size=3, test_size=1)
    manual = clone(model).fit(X[:3])
    expected = []
    for row in X[3:]:
        anchor = np.asarray(manual.previous_weights)
        assert np.abs(manual.weights_ - anchor).sum() <= 0.2 + 1e-7
        p = Portfolio(
            row[None, :],
            weights=manual.weights_,
            previous_weights=anchor,
            transaction_costs=0.002,
            management_fees=0.001,
            weight_drift=True,
        )
        expected.append(p.returns[0])
        manual.set_params(previous_weights=p.ending_weights).partial_fit(row)
    assert_allclose(result.returns, expected, atol=1e-10)
    assert_allclose(
        online_score(
            model, X, warmup_size=3, test_size=1, scoring=RatioMeasure.SHARPE_RATIO
        ),
        result.sharpe_ratio,
    )


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_no_warmup_evaluation_uses_portfolio_fee_convention(kind):
    model = (
        FollowTheWinner(learning_rate=0.2)
        if kind == "winner"
        else FollowTheLoser(strategy="pamr")
    )
    model.set_params(
        management_fees=0.01,
        transaction_costs=0.002,
        portfolio_params={"weight_drift": True},
    )
    p = model.fit_predict(np.array([[0.2, -0.1], [-0.1, 0.2]]))
    assert_allclose(p.returns[0], 0.05 - 0.01 - 0.002)
    assert model.n_observations_ == 2
    assert not hasattr(model, "wealth_")


def test_fee_aware_algorithm_loss_matches_additive_management_fee():
    model = FollowTheWinner(management_fees=0.01).partial_fit([0.2, -0.1])
    assert_allclose(model.loss_, -np.log(1 + 0.05 - 0.01))


def test_failure_also_blocks_prediction():
    model = FollowTheWinner(
        max_turnover=0, previous_weights=[0.9, 0.1], max_weights=0.6
    )
    with pytest.raises(RuntimeError, match="projection failed"):
        model.partial_fit([0.1, -0.1])
    with pytest.raises(RuntimeError, match="reset"):
        model.predict([[0.0, 0.0]])


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_optional_target_history_does_not_change_learning(kind):
    from sklearn.base import clone

    model = (
        FollowTheWinner(learning_rate=0.2)
        if kind == "winner"
        else FollowTheLoser(strategy="olmar")
    )
    X = np.random.default_rng(52).normal(0, 0.01, (20, 3))
    expected = clone(model).fit(X)
    model.set_params(store_weights=False).fit(X)
    assert_allclose(model.weights_, expected.weights_)
    assert not hasattr(model, "all_weights_")
    model.partial_fit(X[:1])
    assert not hasattr(model, "all_weights_")


def test_named_holdings_align_to_feature_order_and_are_not_mutated():
    import pandas as pd

    holdings = {"b": 0.8, "a": 0.2}
    model = FollowTheWinner(max_turnover=0, previous_weights=holdings)
    model.partial_fit(pd.DataFrame([[0.2, -0.1]], columns=["a", "b"]))
    assert_allclose(model.weights_, [0.2, 0.8])
    assert holdings == {"b": 0.8, "a": 0.2}
    assert not model._execution_anchor.flags.writeable


def test_entry_override_is_not_applied_to_later_rebalances():
    model = FollowTheWinner(
        learning_rate=0.5,
        max_turnover=0,
        previous_weights=[0.0, 0.0],
        portfolio_params={"weight_drift": True},
    )
    X = np.array([[0.2, -0.1], [-0.1, 0.2], [0.1, 0.2], [0.2, -0.1], [0.1, -0.1]])
    with pytest.raises((ValueError, RuntimeError), match=r"holdings|projection failed"):
        online_predict(model, X, warmup_size=2, test_size=1)
    path = online_predict(
        model,
        X,
        warmup_size=2,
        test_size=1,
        entry_rebalancing_params={"max_turnover": None},
    )
    for prev, p in zip(list(path)[:-1], list(path)[1:], strict=True):
        assert_allclose(p.weights, prev.ending_weights, atol=1e-7)
    assert model.max_turnover == 0


def test_cost_aware_blocks_require_execution_context():
    model = FollowTheLoser(
        strategy="pamr", transaction_costs=0.01, previous_weights=[0.5, 0.5]
    )
    with pytest.raises(ValueError, match="row-aligned"):
        model.partial_fit([[0.1, -0.1], [-0.1, 0.1]])
    model.fit([[0.1, -0.1], [-0.1, 0.1]])
    assert model.n_observations_ == 2


def test_purged_evaluation_rejected_before_learning():
    with pytest.raises(ValueError, match="purged"):
        online_predict(
            FollowTheWinner(),
            np.zeros((12, 2)),
            warmup_size=3,
            test_size=1,
            purged_size=1,
        )


@pytest.mark.parametrize("kind", ["winner", "loser"])
def test_grid_search_refits_last_without_extra_execution(kind):
    model = (
        FollowTheWinner(learning_rate=0.1)
        if kind == "winner"
        else FollowTheLoser(strategy="pamr")
    )
    model.set_params(
        previous_weights=[0.5, 0.5],
        max_turnover=0.1,
        portfolio_params={"weight_drift": True},
    )
    X = np.random.default_rng(9).normal(0.001, 0.01, (18, 2))
    search = OnlineGridSearch(
        model, param_grid={"learning_rate": [0.05, 0.1]}, warmup_size=4, test_size=1
    ).fit(X)
    assert search.best_estimator_.n_observations_ == len(X)
    assert not hasattr(search.best_estimator_, "wealth_")
    path = online_predict(search.best_estimator_, X, warmup_size=4, test_size=1)
    assert len(path.returns) == len(X) - 4


@pytest.fixture
def calendar_returns():
    index = pd.date_range("2026-01-05", periods=7, freq="W-MON").append(
        pd.DatetimeIndex(["2026-02-17"])
    )
    return pd.DataFrame(
        np.random.default_rng(42).normal(0, 0.01, (8, 2)),
        columns=["A", "B"],
        index=index,
    )


@pytest.mark.parametrize(
    "execution_params", [{"max_turnover": 0.2}, {"transaction_costs": 0.001}]
)
@pytest.mark.parametrize("relax_entry", [False, True])
def test_calendar_tail_refit_rejected_before_learning(
    calendar_returns, execution_params, relax_entry, monkeypatch
):
    calls = []
    original = ExponentiatedGradient.partial_fit

    def record_update(self, X, y=None, **params):
        calls.append(len(X))
        return original(self, X, y, **params)

    monkeypatch.setattr(ExponentiatedGradient, "partial_fit", record_update)
    model = ExponentiatedGradient(previous_weights=[0.5, 0.5], **execution_params)
    search = OnlineGridSearch(
        model,
        param_grid={"learning_rate": [0.05]},
        scoring=PerfMeasure.MEAN,
        warmup_size=2,
        test_size=1,
        freq="W-MON",
        error_score="raise",
        entry_rebalancing_params=(
            {"max_turnover": None, "transaction_costs": 0.0} if relax_entry else None
        ),
    )
    with pytest.raises(ValueError, match=r"unscored calendar tail.*freq=None"):
        search.fit(calendar_returns)
    assert calls == []


@pytest.mark.parametrize(
    "execution_params", [{"max_turnover": 0.2}, {"transaction_costs": 0.001}]
)
@pytest.mark.parametrize(
    "freq", [None, "W-MON"], ids=["observations", "trimmed-calendar"]
)
def test_supported_refit_consumes_all_observations(
    calendar_returns, execution_params, freq
):
    if freq is not None:
        # Leave one row in the final calendar window, then include it explicitly.
        calendar_returns = calendar_returns.iloc[:-1]
    search = OnlineGridSearch(
        ExponentiatedGradient(previous_weights=[0.5, 0.5], **execution_params),
        param_grid={"learning_rate": [0.05]},
        scoring=PerfMeasure.MEAN,
        warmup_size=2,
        test_size=1,
        freq=freq,
        reduce_test=freq is not None,
        error_score="raise",
    ).fit(calendar_returns)
    assert search.best_estimator_.n_observations_ == len(calendar_returns)


def test_drift_alone_allows_learning_from_calendar_tail(calendar_returns):
    model = ExponentiatedGradient(
        transaction_costs=[0.0, 0.0], portfolio_params={"weight_drift": True}
    )
    assert model.needs_previous_weights
    search = OnlineGridSearch(
        model,
        param_grid={"learning_rate": [0.05]},
        scoring=PerfMeasure.MEAN,
        warmup_size=2,
        test_size=1,
        freq="W-MON",
        error_score="raise",
    ).fit(calendar_returns)
    assert search.best_estimator_.n_observations_ == len(calendar_returns)


def test_nonfinite_candidate_invalidates_stream(monkeypatch):
    model = FollowTheWinner().partial_fit([0.01, -0.01])

    def invalid_update(row):
        model.weights_ = np.array([np.nan, np.nan])

    monkeypatch.setattr(model, "_update_one", invalid_update)
    with pytest.raises(RuntimeError, match="invalid target"):
        model.partial_fit([0.0, 0.0])
    with pytest.raises(RuntimeError, match="reset"):
        model.predict([[0.0, 0.0]])


@pytest.mark.xfail(
    strict=True, reason="Continuation restores the original entry holdings"
)
@pytest.mark.parametrize(
    "estimator",
    [
        ExponentiatedGradient,
        AdaGrad,
        OnlineMovingAverageReversion,
        PassiveAggressiveMeanReversion,
    ],
)
def test_predict_online_continues_from_executed_holdings(estimator):
    X = np.array([[0.2, -0.2], [0.0, 0.0], [0.01, -0.02]])
    params = dict(
        previous_weights=[0.5, 0.5],
        transaction_costs=0.01,
        max_turnover=0,
        portfolio_params={"weight_drift": True},
    )
    whole = estimator(**params).fit_predict(X)
    model = estimator(**params)
    entry = model.fit_predict(X[:1])
    continuation = model.predict_online(X[1:])
    assert_allclose(entry[0].ending_weights, [0.6, 0.4])
    assert_allclose(continuation.returns, whole.returns[1:], atol=1e-12)
    assert_allclose(continuation[0].previous_weights, entry[0].ending_weights)
    assert continuation[0].turnover == pytest.approx(0)
    assert model.n_observations_ == 1
    assert model.previous_weights is params["previous_weights"]


@pytest.mark.parametrize("reset", ["set_params", "fit", "partial_fit"])
def test_explicit_holdings_or_new_learning_supersede_continuation(reset):
    X = pd.DataFrame([[0.2, -0.2], [0.0, 0.0]], columns=["a", "b"])
    holdings = {"a": 0.5, "b": 0.5}
    model = ExponentiatedGradient(
        previous_weights=holdings, portfolio_params={"weight_drift": True}
    )
    model.fit_predict(X.iloc[:1])
    if reset == "set_params":
        # Explicitly supplying the original holdings still replaces the drifted ones.
        model.set_params(previous_weights=holdings)
    else:
        getattr(model, reset)(X.iloc[:1])
    assert_allclose(model.predict_online(X.iloc[1:])[0].previous_weights, [0.5, 0.5])


@pytest.mark.xfail(
    strict=True, reason="Entry learning rate remains cached by the engine"
)
@pytest.mark.parametrize("estimator", [ExponentiatedGradient, AdaGrad])
def test_learning_rate_override_ends_at_first_rebalance(estimator):
    # A neutral warmup leaves the same gradient history and entry weights.
    X = np.array([[0.0, 0.0], [0.1, -0.1], [0.1, 0.0]])
    model = estimator(learning_rate=0.05)
    regular = online_predict(model, X, warmup_size=1)
    temporary = online_predict(
        model, X, warmup_size=1, entry_rebalancing_params={"learning_rate": 10.0}
    )
    assert_allclose(temporary[0].weights, regular[0].weights)
    assert_allclose(temporary[1].weights, regular[1].weights, atol=1e-8)


@pytest.mark.xfail(
    strict=True, reason="Entry-only settings can alter the entire learner"
)
@pytest.mark.parametrize(
    "model, overrides",
    [
        (ExponentiatedGradient(), {"update_mode": "omd"}),
        (AdaGrad(), {"adagrad_eps": 1e-4}),
        (OnlineMovingAverageReversion(), {"window": 2}),
        (PassiveAggressiveMeanReversion(), {"variant": "slack_linear"}),
    ],
)
def test_entry_override_rejects_changes_to_algorithm_state(model, overrides):
    with pytest.raises(ValueError, match="entry_rebalancing_params"):
        online_predict(
            model, np.zeros((3, 2)), warmup_size=1, entry_rebalancing_params=overrides
        )
