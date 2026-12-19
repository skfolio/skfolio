"""Caller-side regression checks for frozen estimator annotations, checked by ty."""

from sklearn.frozen import FrozenEstimator

from skfolio.optimization import BaseOptimization, MeanRisk, StackingOptimization
from skfolio.prior import BasePrior, OpinionPooling


def check_estimator_inputs(
    priors: list[tuple[str, BasePrior]],
    optimizers: list[tuple[str, BaseOptimization]],
) -> None:
    frozen_prior = FrozenEstimator(priors[0][1])
    frozen_optimizer = FrozenEstimator(optimizers[0][1])
    MeanRisk(prior_estimator=frozen_prior)
    OpinionPooling(estimators=priors)
    OpinionPooling(estimators=[*priors, ("frozen", frozen_prior)])
    StackingOptimization(estimators=optimizers)
    StackingOptimization(estimators=[*optimizers, ("frozen", frozen_optimizer)])
