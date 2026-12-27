from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from skfolio.pre_selection import DropZeroVariance


def test_drop_zero_variance():
    X = pd.DataFrame(dict(a=[1, 1, 1], b=[1, 2, 3]))

    transformer = DropZeroVariance().set_output(transform="pandas")
    Xt = transformer.fit_transform(X)
    assert_frame_equal(Xt, X[["b"]])


@pytest.mark.parametrize(
    "dtype, threshold, varying",
    [
        ("float64", 0.0, [0.1, 0.2, 0.3]),
        ("float16", 1e-8, [0.00015, -0.00015] * 10),
    ],
)
def test_constant_and_varying_columns(dtype, threshold, varying):
    X = pd.DataFrame({"constant": 0.1, "varying": varying}, dtype=dtype)
    transformer = DropZeroVariance(threshold=threshold).set_output(transform="pandas")

    assert_frame_equal(transformer.fit_transform(X), X[["varying"]])


def test_wrong_threshold():
    X = pd.DataFrame(dict(a=[1, 1, 1], b=[1, 2, 3]))
    transformer = DropZeroVariance(threshold=-1)
    with pytest.raises(ValueError, match="non-negative"):
        transformer.fit(X)
