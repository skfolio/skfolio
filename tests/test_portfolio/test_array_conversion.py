from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skfolio import FailedPortfolio, MultiPeriodPortfolio, Portfolio

pytestmark = pytest.mark.filterwarnings(
    "error:__array__ implementation:DeprecationWarning"
)


@pytest.fixture(params=[Portfolio, MultiPeriodPortfolio, FailedPortfolio])
def portfolio(request):
    X = pd.DataFrame(
        [[0.01, 0.02], [0.03, 0.04], [-0.01, 0.02]],
        columns=["A", "B"],
        index=pd.date_range("2024-01-01", periods=3),
    )
    if request.param is MultiPeriodPortfolio:
        return MultiPeriodPortfolio(
            [Portfolio(X.iloc[:2], [0.5, 0.5]), Portfolio(X.iloc[2:], [0.5, 0.5])]
        )
    if request.param is FailedPortfolio:
        return FailedPortfolio(X)
    return Portfolio(X, [0.5, 0.5])


def test_numpy_array_default(portfolio):
    values = np.asarray(portfolio)
    np.testing.assert_array_equal(values, portfolio.returns)
    assert np.shares_memory(values, portfolio.returns)


@pytest.mark.parametrize("converter", [np.array, np.asarray])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_array_dtype(portfolio, converter, dtype):
    values = converter(portfolio, dtype=dtype)
    assert values.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(values, portfolio.returns.astype(dtype))


@pytest.mark.parametrize("copy", [False, True])
def test_numpy_array_copy(portfolio, copy):
    values = np.array(portfolio, copy=copy)
    np.testing.assert_array_equal(values, portfolio.returns)
    assert np.shares_memory(values, portfolio.returns) is not copy


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.0.0",
    reason="NumPy 1.x permits copying when copy=False",
)
def test_numpy_array_copy_false_rejects_dtype_change(portfolio):
    with pytest.raises(ValueError, match="without copying"):
        np.array(portfolio, dtype=np.float32, copy=False)
