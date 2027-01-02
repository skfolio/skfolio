from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from skfolio.utils.figure import (
    format_plot_label,
    kde_curve,
    kde_trace,
    plot_kde_distributions,
)


def generate_sample_data():
    # Simple increasing and decreasing data for two assets
    data = pd.DataFrame(
        {"asset1": np.linspace(0.01, 0.05, 10), "asset2": np.linspace(-0.02, 0.02, 10)}
    )
    weights = np.ones(10)
    weights[:5] = 2  # heavier weight for first half
    return data, weights


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("non_linear_size", "Non Linear Size"),
        ("beta", "Beta"),
        ("Software & Services", "Software & Services"),
        ("Other", "Other"),
        ("Idiosyncratic", "Idiosyncratic"),
    ],
)
def test_format_plot_label(raw, expected):
    assert format_plot_label(raw) == expected


@pytest.mark.parametrize(
    ("x", "sample_weight"),
    [
        ([], None),
        ([0.01, np.nan], None),
        ([0.01, 0.01, 0.01], None),
        ([0.01, np.nan, 0.02], [0, 1, 0]),
        ([0.01, np.nan, 0.02], [1, 1, 0]),
        ([0.01, 0.02, 0.01], [1, 0, 1]),
    ],
)
def test_kde_curve_without_two_distinct_values(x, sample_weight):
    """The KDE is empty when the observations with positive weight lack variation.

    Parameters
    ----------
    x : list of float
        Sample values, potentially including NaNs.
    sample_weight : list of int or None
        Observation weights, or None for equal weights.
    """
    xs, ys = kde_curve(x, sample_weight=sample_weight)
    assert xs.size == ys.size == 0


def test_kde_curve_validates_inputs_before_filtering():
    """Missing values must not hide an invalid shape or misaligned weights."""
    with pytest.raises(ValueError, match="x must be a 1D array"):
        kde_curve([[0.01, np.nan, 0.02]])
    with pytest.raises(ValueError, match="sample_weight must have the same length"):
        kde_curve([0.01, np.nan, 0.02], sample_weight=[1, 2])


def test_kde_trace_unweighted():
    x = np.array([0.0, 0.5, 1.0])
    trace = kde_trace(
        x,
        fill_opacity=1.0,
        percentile_cutoff=None,
        line_color="#32a852",
        line_dash="solid",
        line_width=1,
        sample_weight=None,
        name="test",
        visible=True,
    )
    assert isinstance(trace, go.Scatter)
    assert trace.name == "test"
    assert trace.opacity == 1.0
    assert trace.visible is True
    # Ensure density values are all non-negative
    assert all(y >= 0 for y in trace.y)


def test_kde_trace_weighted():
    x = np.array([0.0, 0.5, 1.0])
    weights = np.array([1.0, 0.0, 1.0])
    trace = kde_trace(
        x,
        percentile_cutoff=0.1,
        fill_opacity=1.0,
        line_color="#32a852",
        line_dash="solid",
        line_width=1,
        name="weighted",
        visible=False,
        sample_weight=weights,
    )
    assert isinstance(trace, go.Scatter)
    assert trace.name == "weighted"
    assert trace.visible is False
    # The density at the middle should be influenced by weights
    density = np.array(trace.y)
    assert density.max() > density.min()


def test_plot_kde_distributions_default():
    data, _ = generate_sample_data()
    fig = plot_kde_distributions(data)
    assert isinstance(fig, go.Figure)
    # Only unweighted traces: two assets -> two traces
    assert len(fig.data) == 2
    names = [t.name for t in fig.data]
    assert "asset1" in names and "asset2" in names


def test_plot_kde_distributions_with_weights():
    data, weights = generate_sample_data()
    fig = plot_kde_distributions(data, sample_weight=weights, weighted_suffix="SW")
    assert isinstance(fig, go.Figure)
    # With weights: two assets unweighted + two weighted = 4 traces
    assert len(fig.data) == 4
    names = [t.name for t in fig.data]
    # Check weighted suffix applied
    assert "asset1 SW" in names and "asset2 SW" in names


def test_plot_kde_distributions_with_list_weights():
    """The weighted and unweighted curves share the full observed range."""
    data = pd.DataFrame({"asset": [-0.02, np.nan, 0.01, 0.04]})
    fig = plot_kde_distributions(data, sample_weight=[0, 1, 2, 3])
    unweighted, weighted = fig.data
    np.testing.assert_array_equal(weighted.x, unweighted.x)
    assert weighted.x[0] == -0.02
    assert np.isfinite(weighted.y).all()
