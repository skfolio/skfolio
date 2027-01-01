"""Preprocessing module to transform X to returns."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def prices_to_returns(
    X: pd.DataFrame,
    y: pd.DataFrame | None = None,
    log_returns: bool = False,
    nan_threshold: float = 1,
    join: Literal["left", "right", "inner", "outer", "cross"] = "outer",
    drop_inceptions_nan: bool = True,
    fill_nan: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    r"""Transform a DataFrame of prices to linear or logarithmic returns.

    Linear returns (also called simple returns) are defined as:
        .. math:: \frac{S_{t}}{S_{t-1}} - 1

    Logarithmic returns (also called continuously compounded return) are defined as:
        .. math:: ln\Biggl(\frac{S_{t}}{S_{t-1}}\Biggr)

    With :math:`S_{t}` the asset price at time :math:`t`.

    .. warning::

        The linear returns aggregate across securities, meaning that the linear return
        of the portfolio is the weighted average of the linear returns of the
        securities. For this reason, **portfolio optimization should be performed
        using linear returns** [1]_.

        On the other hand, the logarithmic returns aggregate across time, meaning that
        the total logarithmic return over K time periods is the sum of all K
        single-period logarithmic returns.

    .. seealso::

        :ref:`data preparation <data_preparation>`

    Parameters
    ----------
    X : DataFrame
        The DataFrame of assets prices.

    y : DataFrame, optional
        The DataFrame of target or factors prices.
        If provided, it is joined with the DataFrame of prices to ensure identical
        observations.

    log_returns : bool, default=False
        If this is set to True, logarithmic returns are used instead of simple returns.

    join : str, default="outer"
        The join method between `X` and `y` when `y` is provided.

    nan_threshold : float, default=1.0
        Drop observations (rows) that have a percentage of missing assets prices above
        this threshold. The default (`1.0`) does not filter observations by their
        percentage of missing prices. Other missing-data cleanup still applies
        (see Notes).

    drop_inceptions_nan : bool, default=True
        If set to True, observations at the beginning are dropped if any of
        the asset values are missing, otherwise we keep the NaNs. Only the leading
        observations, before the first observation with no missing values, are
        dropped. This is useful when you work with a large universe of assets with
        different inception dates coupled with a pre-selection Transformer.

    fill_nan : bool, default=True
        If set to True, missing prices (NaNs) are forward filled using the previous
        price. Otherwise, missing prices in retained observations are kept, and
        the returns ending on and immediately after them are NaN. Observations
        where all prices remain missing are removed before returns are computed
        (see Notes).

    Returns
    -------
    X : DataFrame
        The DataFrame of price returns of the input `X`.

    y : DataFrame, optional
        The DataFrame of price returns of the input `y` when provided.

    Notes
    -----
    Observations where every price is still missing after optional forward filling
    are removed, including when `fill_nan=False` or `drop_inceptions_nan=False`.
    Returns are then computed between consecutive retained observations, so a
    return after a removed observation can span multiple input periods. See
    :ref:`Missing prices and observation intervals <missing_price_periods>`.

    References
    ----------
    .. [1]  "Linear vs. Compounded Returns - Common Pitfalls in Portfolio Management".
        GARP Risk Professional.
        Attilio Meucci (2010).
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("`X` must be a DataFrame")

    if y is None:
        df = X.copy()
    else:
        if not isinstance(y, pd.DataFrame):
            raise TypeError("`y` must be a DataFrame")
        df = X.join(y, how=join)

    # Drop column if all its values are missing, before dropping rows. Otherwise, a
    # single all-missing column would drop every row.
    df = df.dropna(axis=1, how="all")
    # X occupies the first n_assets columns of df
    n_assets = sum(x in df.columns for x in X.columns)

    # Remove observations whose missing asset prices exceed the threshold.
    # X occupies the first n_assets columns, so missing values in y are excluded.
    if nan_threshold is not None:
        nan_threshold = float(nan_threshold)
        if not 0 < nan_threshold <= 1:
            raise ValueError("`nan_threshold` must be between 0 and 1")
        # Divide the count instead of multiplying the threshold: 100 * 0.29 < 29 in
        # floating point, which would drop observations exactly at the threshold.
        missing_share = df.iloc[:, :n_assets].isna().sum(axis=1) / n_assets
        to_drop = missing_share[missing_share > nan_threshold].index
        if len(to_drop) > 0:
            df = df.drop(to_drop, axis=0)
        # Drop newly all-NaN columns to avoid removing every remaining row
        df = df.dropna(axis=1, how="all")

    # Forward fill missing values
    if fill_nan:
        df.ffill(inplace=True)

    # Drop leading incomplete observations, preserving later gaps.
    if drop_inceptions_nan:
        df = df.loc[df.notna().all(axis=1).cummax()]

    # Drop observations where all prices are missing.
    df = df.dropna(how="all")

    # returns
    all_returns = df.pct_change(fill_method=None).iloc[1:]
    if log_returns:
        all_returns = np.log1p(all_returns)

    if y is None:
        return all_returns

    returns = all_returns[[x for x in X.columns if x in df.columns]]
    factor_returns = all_returns[[x for x in y.columns if x in df.columns]]
    return returns, factor_returns
