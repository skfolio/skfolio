:og:description: API reference for skfolio: detailed documentation of functions, classes, and modules for portfolio optimization, factor model construction, and risk management in Python.

.. meta::
    :description: API reference for skfolio: detailed documentation of functions,
                  classes, and modules for portfolio optimization, factor model
                  construction, and risk management in Python.

.. _api:

=============
API Reference
=============

This is the class and function reference of `skfolio`. Please refer to
the :ref:`full user guide <user_guide>` for further details, as the class and
function raw specifications may not be enough to give full guidelines on their
uses.

.. _measures_ref:

:mod:`skfolio.measures`: Measures
=================================

.. automodule:: skfolio.measures
    :no-members:
    :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    measures.BaseMeasure

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    measures.PerfMeasure
    measures.RiskMeasure
    measures.ExtraRiskMeasure
    measures.RatioMeasure

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    measures.mean
    measures.get_cumulative_returns
    measures.get_drawdowns
    measures.variance
    measures.semi_variance
    measures.standard_deviation
    measures.semi_deviation
    measures.third_central_moment
    measures.fourth_central_moment
    measures.fourth_lower_partial_moment
    measures.skew
    measures.kurtosis
    measures.cvar
    measures.mean_absolute_deviation
    measures.value_at_risk
    measures.worst_realization
    measures.first_lower_partial_moment
    measures.entropic_risk_measure
    measures.evar
    measures.drawdown_at_risk
    measures.cdar
    measures.max_drawdown
    measures.average_drawdown
    measures.edar
    measures.ulcer_index
    measures.gini_mean_difference
    measures.owa_gmd_weights
    measures.effective_number_assets
    measures.correlation
    measures.expected_max_sharpe_ratio
    measures.probabilistic_sharpe_ratio
    measures.deflated_sharpe_ratio

.. _portfolio_ref:

:mod:`skfolio.portfolio`: Portfolio
===================================

.. automodule:: skfolio.portfolio
    :no-members:
    :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    portfolio.BasePortfolio

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    portfolio.Portfolio
    portfolio.FailedPortfolio
    portfolio.MultiPeriodPortfolio

Functions
---------

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: function.rst

    portfolio.dependency_exposure


.. _population_ref:

:mod:`skfolio.population`: Population
=====================================

.. automodule:: skfolio.population
    :no-members:
    :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    population.Population


.. _containers_ref:

:mod:`skfolio.containers`: Containers
=====================================

.. automodule:: skfolio.containers
    :no-members:
    :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    containers.AssetPanel
    containers.AssetPanelView
    containers.Graph
    containers.GraphSeries

Field Base Class
----------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    containers.BaseField
    containers.Field2D
    containers.Field3D
    containers.FieldCategorical

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    containers.InactivePolicy

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    containers.concat


.. _base_ref:

:mod:`skfolio.base`: Base Estimators
====================================

.. automodule:: skfolio.base
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    base.BaseAssetPanelTransformer
    base.BaseComposition


.. _optimization_base_ref:

:mod:`skfolio.optimization.base`: Base Optimization Estimator
=============================================================

.. automodule:: skfolio.optimization
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    optimization.BaseOptimization

.. _optimization_naive_ref:

:mod:`skfolio.optimization.naive`: Naive Optimization Estimators
================================================================

.. automodule:: skfolio.optimization.naive
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    optimization.EqualWeighted
    optimization.InverseVolatility
    optimization.Random


.. _optimization_online_ref:

:mod:`skfolio.optimization.online`: Online Portfolio Optimization
=================================================================

.. automodule:: skfolio.optimization.online
   :no-members:
   :no-inherited-members:

.. currentmodule:: skfolio.optimization.online

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    BaseOnlineOptimization
    ExponentiatedGradient
    AdaGrad
    OnlineMovingAverageReversion
    PassiveAggressiveMeanReversion

.. autoclass:: RegretType
    :members: STATIC, DYNAMIC_UNIVERSAL, DYNAMIC_WORST_CASE
    :no-inherited-members:

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: function.rst

    regret
    plot_regret_curve

.. currentmodule:: skfolio

.. _optimization_convex_ref:

:mod:`skfolio.optimization.convex`: Convex Optimization Estimators
==================================================================

.. automodule:: skfolio.optimization.convex
   :no-members:
   :no-inherited-members:

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    optimization.ObjectiveFunction

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    optimization.ConvexOptimization
    optimization.MeanRisk
    optimization.BenchmarkTracker
    optimization.RiskBudgeting
    optimization.MaximumDiversification
    optimization.DistributionallyRobustCVaR


.. _optimization_hierarchical_ref:

:mod:`skfolio.optimization.hierarchical`: Hierarchical Optimization Estimators
==============================================================================

.. automodule:: skfolio.optimization.hierarchical
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    optimization.HierarchicalRiskParity
    optimization.HierarchicalEqualRiskContribution
    optimization.SchurComplementary
    optimization.NestedClustersOptimization

.. _optimization_ensemble_ref:

:mod:`skfolio.optimization.ensemble`: Ensemble Optimization Estimators
======================================================================

.. automodule:: skfolio.optimization.ensemble
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    optimization.StackingOptimization

.. _prior_ref:

:mod:`skfolio.prior`: Prior Estimators
======================================

.. automodule:: skfolio.prior
   :no-members:
   :no-inherited-members:

Model Dataclass
---------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    prior.ReturnDistribution
    prior.FactorModel
    prior.CovarianceSqrt

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    prior.BasePrior

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    prior.EmpiricalPrior
    prior.BlackLitterman
    prior.TimeSeriesFactorModel
    prior.CharacteristicsFactorModel
    prior.SyntheticData
    prior.EntropyPooling
    prior.OpinionPooling

Loading Matrix Classes for Factor Models
----------------------------------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    prior.BaseLoadingMatrix
    prior.LoadingMatrixRegression

.. _factor_model_ref:

Factor Model Components
=======================

.. automodule:: skfolio.descriptor
   :no-members:
   :no-inherited-members:

Descriptor Base Classes
-----------------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    descriptor.BaseDescriptor

Descriptors
-----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    descriptor.AccrualsCashFlow
    descriptor.AnalystDispersionToPrice
    descriptor.AssetTurnover
    descriptor.AssetsGrowthRate
    descriptor.BookLeverage
    descriptor.BookToPrice
    descriptor.CapexToAssetsChangeInIntensity
    descriptor.CashFlowToAssets
    descriptor.CashFlowToPrice
    descriptor.ChangeInIntensity
    descriptor.ChangeToScale
    descriptor.DaysToCover
    descriptor.DebtToAssets
    descriptor.DividendToPrice
    descriptor.EWAmihudIlliquidity
    descriptor.EWDownsideBeta
    descriptor.EWDownsideVolatility
    descriptor.EWMacroSensitivity
    descriptor.EWMarketBeta
    descriptor.EWMomentum
    descriptor.EWResidualDownsideVolatility
    descriptor.EWResidualVolatility
    descriptor.EWShareTurnover
    descriptor.EWVolatility
    descriptor.EarningsChangeToPrice
    descriptor.EarningsToPrice
    descriptor.EbitdaToEnterpriseValue
    descriptor.ForwardDividendToPrice
    descriptor.ForwardEarningsToPrice
    descriptor.GrossMargin
    descriptor.GrossProfitability
    descriptor.GrowthRate
    descriptor.IssuanceGrowthRate
    descriptor.LogMarketCap
    descriptor.MarketLeverage
    descriptor.MaxReturn
    descriptor.Passthrough
    descriptor.ReturnOnAssets
    descriptor.ReturnOnEquity
    descriptor.Reversal
    descriptor.RollingMomentum
    descriptor.SalesGrowthRate
    descriptor.SalesToEnterpriseValue
    descriptor.SalesToPrice
    descriptor.ShareholderYield
    descriptor.ShortInterest

.. automodule:: skfolio.factor_exposure
   :no-members:
   :no-inherited-members:

Factor Exposure Estimators
--------------------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    factor_exposure.BaseFactorExposure
    factor_exposure.DerivedFactor
    factor_exposure.FixedWeightedFactor
    factor_exposure.GlobalFactor
    factor_exposure.OneHotCategoricalFactors

.. automodule:: skfolio.alpha
   :no-members:
   :no-inherited-members:

Alpha Estimators
----------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    alpha.BaseAlpha
    alpha.EWSharpeOptimalAlpha
    alpha.FixedWeightedAlpha
    alpha.PredictorAlpha

Alpha Evaluation
----------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    alpha.AlphaForecastComparison
    alpha.AlphaForecastEvaluation

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    alpha.alpha_forecast_evaluation

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    alpha.ForecastUnit
    utils.stats.CSWeighting
    utils.stats.CorrelationMethod

.. automodule:: skfolio.attribution
   :no-members:
   :no-inherited-members:

Attribution
-----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    attribution.Attribution
    attribution.AssetBreakdown
    attribution.AssetByFactorContribution
    attribution.BaseBreakdown
    attribution.Component
    attribution.FactorBreakdown
    attribution.FamilyBreakdown

Attribution Functions
---------------------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    attribution.predicted_factor_attribution
    attribution.realized_factor_attribution
    attribution.rolling_realized_factor_attribution

.. _mu_ref:

:mod:`skfolio.moments.expected_returns`: Expected Returns Estimators
====================================================================

.. automodule:: skfolio.moments.expected_returns
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.BaseMu

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.EmpiricalMu
    moments.EWMu
    moments.ShrunkMu
    moments.EquilibriumMu
    moments.ShrunkMuMethods

.. _variance_ref:

:mod:`skfolio.moments.variance`: Variance Estimators
====================================================

.. automodule:: skfolio.moments.variance
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.BaseVariance

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.EmpiricalVariance
    moments.EWVariance
    moments.RegimeAdjustedEWVariance

.. _covariance_ref:

:mod:`skfolio.moments.covariance`: Covariance Estimators
========================================================

.. automodule:: skfolio.moments.covariance
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.BaseCovariance

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.GeodesicShrinkageTarget
    moments.RegimeAdjustmentMethod
    moments.RegimeAdjustmentTarget

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    moments.EmpiricalCovariance
    moments.EWCovariance
    moments.GerberCovariance
    moments.BlockDiagonalEWCovariance
    moments.DenoiseCovariance
    moments.DetoneCovariance
    moments.LedoitWolf
    moments.OAS
    moments.ShrunkCovariance
    moments.GeodesicShrinkageCovariance
    moments.GraphicalLassoCV
    moments.ImpliedCovariance
    moments.RegimeAdjustedEWCovariance

.. _distance_ref:

:mod:`skfolio.distance`: Distance Estimators
============================================

.. automodule:: skfolio.distance
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distance.BaseDistance

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distance.PearsonDistance
    distance.KendallDistance
    distance.SpearmanDistance
    distance.CovarianceDistance
    distance.DistanceCorrelation
    distance.GraphDistance
    distance.MutualInformation

.. _seriation_ref:

:mod:`skfolio.seriation`: Seriation Estimators
==============================================

.. automodule:: skfolio.seriation
   :no-members:
   :no-inherited-members:

.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    seriation.BaseSeriation
    seriation.HierarchicalSeriation
    seriation.SpectralSeriation

.. _cluster_ref:

:mod:`skfolio.cluster`: Cluster Estimators
===================================================

.. automodule:: skfolio.cluster
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    cluster.HierarchicalClustering
    cluster.LinkageMethod

.. _uncertainty_set_ref:

:mod:`skfolio.uncertainty_set`: Uncertainty set Estimators
==========================================================

.. automodule:: skfolio.uncertainty_set
   :no-members:
   :no-inherited-members:

Model Dataclass
---------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    uncertainty_set.UncertaintySet
    uncertainty_set.CompactCovarianceUncertaintySet


Base Classes
------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    uncertainty_set.BaseMuUncertaintySet
    uncertainty_set.BaseCovarianceUncertaintySet

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    uncertainty_set.EmpiricalMuUncertaintySet
    uncertainty_set.EmpiricalCovarianceUncertaintySet
    uncertainty_set.BootstrapMuUncertaintySet
    uncertainty_set.BootstrapCovarianceUncertaintySet
    uncertainty_set.OrthogonalMuUncertaintySet
    uncertainty_set.OrthogonalCovarianceUncertaintySet


.. _pre_selection_ref:

:mod:`skfolio.pre_selection`: Pre-selection Transformers
========================================================

.. automodule:: skfolio.pre_selection
   :no-members:
   :no-inherited-members:

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    pre_selection.DropCorrelated
    pre_selection.DropZeroVariance
    pre_selection.SelectKExtremes
    pre_selection.SelectNonDominated
    pre_selection.SelectComplete
    pre_selection.SelectNonExpiring

.. _linear_model_ref:

:mod:`skfolio.linear_model`: Cross-sectional linear models
==========================================================

.. automodule:: skfolio.linear_model
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    linear_model.BaseCSLinearModel

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    linear_model.CSLinearRegression
    linear_model.CSLinearRegressorWrapper

.. _model_selection_ref:

:mod:`skfolio.model_selection`: Model Selection
===============================================

.. automodule:: skfolio.model_selection
   :no-members:
   :no-inherited-members:

Base Classes
------------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    model_selection.BaseCombinatorialCV

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    model_selection.WalkForward
    model_selection.CombinatorialPurgedCV
    model_selection.MultipleRandomizedCV
    model_selection.OnlineGridSearch
    model_selection.OnlineRandomizedSearch
    model_selection.CovarianceForecastEvaluation
    model_selection.CovarianceForecastComparison


Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    model_selection.cross_val_predict
    model_selection.online_predict
    model_selection.online_score
    model_selection.online_covariance_forecast_evaluation
    model_selection.covariance_forecast_evaluation
    model_selection.optimal_folds_number

.. _metrics_ref:

:mod:`skfolio.metrics`: Metrics
===============================

.. automodule:: skfolio.metrics
   :no-members:
   :no-inherited-members:

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    metrics.make_scorer
    metrics.diagonal_calibration_loss
    metrics.diagonal_calibration_ratio
    metrics.exceedance_rate
    metrics.mahalanobis_calibration_loss
    metrics.mahalanobis_calibration_ratio
    metrics.portfolio_variance_calibration_loss
    metrics.portfolio_variance_calibration_ratio
    metrics.portfolio_variance_qlike_loss
    metrics.qlike_loss

.. _datasets_ref:

:mod:`skfolio.datasets`: Datasets
=================================

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    datasets.load_sp500_dataset
    datasets.load_sp500_index
    datasets.load_factors_dataset
    datasets.load_ftse100_dataset
    datasets.load_nasdaq_dataset
    datasets.load_sp500_implied_vol_dataset
    datasets.make_synthetic_characteristics

.. _preprocessing_ref:

:mod:`skfolio.preprocessing`: Preprocessing
===========================================

.. automodule:: skfolio.preprocessing
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    preprocessing.BaseCSTransformer

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    preprocessing.CSGaussianRankScaler
    preprocessing.CSPercentileRankScaler
    preprocessing.CSStandardScaler
    preprocessing.CSTanhShrinker
    preprocessing.CSWinsorizer

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    preprocessing.prices_to_returns

.. _tools_ref:

:mod:`skfolio.utils.tools`: Tools
=================================

Classes
-------
.. currentmodule:: skfolio.utils

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    tools.AutoEnum
    tools.cached_property_slots

Functions
---------
.. currentmodule:: skfolio.utils

.. autosummary::
    :toctree: generated/
    :template: function.rst

    tools.apply_window_size
    tools.args_names
    tools.bisection
    tools.cache_method
    tools.check_estimator
    tools.deduplicate_names
    tools.default_asset_names
    tools.fit_and_predict
    tools.fit_single_estimator
    tools.format_measure
    tools.get_feature_names
    tools.half_life_to_decay_factor
    tools.input_to_array
    tools.optimal_rounding_decimals
    tools.safe_indexing
    tools.safe_split
    tools.validate_input_list

.. _stats_ref:

:mod:`skfolio.utils.stats`: Stats
=================================

Enum
----
.. currentmodule:: skfolio.utils

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    stats.NBinsMethod

Functions
---------
.. currentmodule:: skfolio.utils

.. autosummary::
    :toctree: generated/
    :template: function.rst

    stats.assert_is_distance
    stats.assert_is_square
    stats.assert_is_symmetric
    stats.combination_by_index
    stats.commutation_matrix
    stats.compute_optimal_n_clusters
    stats.corr_to_cov
    stats.cov_nearest
    stats.cov_to_corr
    stats.cs_pearson_correlation
    stats.cs_rank
    stats.cs_spearman_correlation
    stats.inverse_multiply
    stats.inverse_volatility_weights
    stats.safe_cholesky
    stats.is_cholesky_dec
    stats.is_positive_semidefinite
    stats.minimize_relative_weight_deviation
    stats.multiply_by_inverse
    stats.n_bins_freedman
    stats.n_bins_knuth
    stats.rand_weights
    stats.rand_weights_dirichlet
    stats.sample_unique_subsets
    stats.squared_mahalanobis_dist
    stats.squared_standardized_euclidean_dist
    stats.symmetric_step_up_matrix
    stats.symmetrize

.. _validation_ref:

:mod:`skfolio.utils.validation`: Validation
===========================================

Functions
---------
.. currentmodule:: skfolio.utils

.. autosummary::
    :toctree: generated/
    :template: function.rst

    validation.validate_asset_panel
    validation.validate_cross_sectional_data

.. _distribution_ref:

:mod:`skfolio.distribution`: Distribution Estimators
====================================================

.. automodule:: skfolio.distribution
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.BaseDistribution

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.SelectionCriterion

.. _univariate_distribution_ref:

:mod:`skfolio.distribution.univariate`: Univariate Distribution Estimators
==========================================================================

.. automodule:: skfolio.distribution.univariate
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.BaseUnivariateDist

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.Gaussian
    distribution.StudentT
    distribution.JohnsonSU
    distribution.NormalInverseGaussian

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    distribution.select_univariate_dist

.. _multivariate_distribution_ref:

:mod:`skfolio.distribution.multivariate`: Multivariate Distribution Estimators
==============================================================================

.. automodule:: skfolio.distribution.multivariate
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.BaseMultivariateDist

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.VineCopula

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.DependenceMethod

.. _bivariate_copula_ref:

:mod:`skfolio.distribution.copula`: Bivariate Copula Estimators
===============================================================

.. automodule:: skfolio.distribution.copula
   :no-members:
   :no-inherited-members:

Base Class
----------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.BaseBivariateCopula

Classes
-------
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.GaussianCopula
    distribution.StudentTCopula
    distribution.ClaytonCopula
    distribution.GumbelCopula
    distribution.JoeCopula
    distribution.IndependentCopula

Functions
---------
.. currentmodule:: skfolio

.. autosummary::
    :toctree: generated/
    :template: function.rst

    distribution.compute_pseudo_observations
    distribution.empirical_tail_concentration
    distribution.plot_tail_concentration
    distribution.select_bivariate_copula

Enum
----
.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    distribution.CopulaRotation

.. _exceptions_ref:

:mod:`skfolio.exceptions`: Exceptions
=====================================

.. automodule:: skfolio.exceptions
   :no-members:
   :no-inherited-members:

.. currentmodule:: skfolio

.. autosummary::
    :nosignatures:
    :toctree: generated/
    :template: class.rst

    exceptions.SkfolioError
    exceptions.OptimizationError
    exceptions.ConvexOptimizationError
    exceptions.SolverError
    exceptions.DuplicateGroupsError
    exceptions.EquationToMatrixError
    exceptions.FactorNotFoundError
    exceptions.GroupNotFoundError
    exceptions.NonPositiveVarianceError
