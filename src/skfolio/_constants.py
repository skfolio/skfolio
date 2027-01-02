"""Internal constants used across skfolio."""

# Copyright (c) 2023-2026
# Author: Hugo Delatte <hugo.delatte@skfoliolabs.com>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

_ANNUALIZATION_FACTOR_DEFAULT = 252.0
_MIN_COVERAGE_RTOL = 1e-12

_TRANSACTION_COSTS = "transaction_costs"
_MANAGEMENT_FEES = "management_fees"
_PREVIOUS_WEIGHTS = "previous_weights"
_RISK_FREE_RATE = "risk_free_rate"

_PASSTHROUGH = "passthrough"
_ESTIMATION_MASK = "estimation_mask"
_ACTIVE_MASK = "active_mask"
_RETURN_DISTRIBUTION = "return_distribution"

_BENCHMARK_WEIGHTS = "benchmark_weights"
_REGRESSION_WEIGHTS = "regression_weights"
_IDIO_RETURNS = "idio_returns"
_IDIO_VARIANCES = "idio_variances"
_RETURNS = "returns"
_MARKET_CAP = "market_cap"
_EXPOSURES = "exposures"
_DESCRIPTOR_SCORES = "descriptor_scores"
_CURRENCY = "currency"
