"""Portfolio module.
`Portfolio` and `MultiPeriodPortfolio` objects are returned by the `predict` method of
Optimization estimators.
They must be consistent with the convex optimization problems, meaning that `Portfolio`
is the dot product of the assets weights with the assets returns and
`MultiPeriodPortfolio` is a list of `Portfolio`.
"""

from skfolio.portfolio._base import BasePortfolio
from skfolio.portfolio._discrete_allocation import discrete_allocation
from skfolio.portfolio._failed_portfolio import FailedPortfolio
from skfolio.portfolio._multi_period_portfolio import MultiPeriodPortfolio
from skfolio.portfolio._portfolio import Portfolio
from skfolio.portfolio._utils import dependency_exposure

__all__ = [
    "BasePortfolio",
    "FailedPortfolio",
    "MultiPeriodPortfolio",
    "Portfolio",
    "dependency_exposure",
    "discrete_allocation",
]
