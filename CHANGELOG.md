# CHANGELOG

<!-- version list -->

## v1.18.14 (2027-01-02)

### Bug Fixes

- **factor-exposure**: Rounding error in min_coverage
  ([#624](https://github.com/skfolio/skfolio/pull/624),
  [`53be0f1`](https://github.com/skfolio/skfolio/commit/53be0f19e8f4f19992e7dcbd47b702a26c09ade2))


## v1.18.13 (2027-01-02)

### Bug Fixes

- **portfolio**: Skip failed Portfolio in returns distribution plots
  ([#623](https://github.com/skfolio/skfolio/pull/623),
  [`29606ac`](https://github.com/skfolio/skfolio/commit/29606ac49fa7a8ecfbeec35314195b35db6c3fe9))

### Documentation

- **moments**: Clarify which mean EWCovariance uses
  ([#562](https://github.com/skfolio/skfolio/pull/562),
  [`2d7fab6`](https://github.com/skfolio/skfolio/commit/2d7fab6497e137f0a916205605b1cb9a160f5255))


## v1.18.12 (2027-01-01)

### Bug Fixes

- **distribution**: Keep Clayton and Gumbel copulas accurate under strong dependence
  ([#622](https://github.com/skfolio/skfolio/pull/622),
  [`4375bd7`](https://github.com/skfolio/skfolio/commit/4375bd77504182f2ab7e658e8ab716bed744d289))


## v1.18.11 (2027-01-01)

### Bug Fixes

- **model-selection**: Keep the whole benchmark when selecting asset columns
  ([#620](https://github.com/skfolio/skfolio/pull/620),
  [`d8feaed`](https://github.com/skfolio/skfolio/commit/d8feaed840db5051ccf91dac139d5de8c8bea760))


## v1.18.10 (2027-01-01)

### Bug Fixes

- **distribution**: Sample the conditioning assets of a vine copula first
  ([#618](https://github.com/skfolio/skfolio/pull/618),
  [`0813afa`](https://github.com/skfolio/skfolio/commit/0813afa30f1f425deda047f94aa1da2da30d030a))


## v1.18.9 (2027-01-01)

### Bug Fixes

- **typing**: Resolve type checking errors with NumPy 2.6.0
  ([#689](https://github.com/skfolio/skfolio/pull/689),
  [`05508af`](https://github.com/skfolio/skfolio/commit/05508afa715ca808a41bf506167cdde33788a068))


## v1.18.8 (2026-12-27)

### Bug Fixes

- **prior**: Improve handling of CVaR and VaR views in EntropyPooling
  ([#619](https://github.com/skfolio/skfolio/pull/619),
  [`f8fc0d5`](https://github.com/skfolio/skfolio/commit/f8fc0d5b76d07523d86283146d8f5dd5aa916d66))


## v1.18.7 (2026-12-27)

### Bug Fixes

- **prior**: Handle holidays affecting all assets exposed to a factor
  ([#651](https://github.com/skfolio/skfolio/pull/651),
  [`7bdeabc`](https://github.com/skfolio/skfolio/commit/7bdeabc5451fbb17f31696b7751bc20bd13c30a0))


## v1.18.6 (2026-12-26)

### Bug Fixes

- **attribution**: Use a selective SVD fallback for ill-conditioned regressions
  ([#640](https://github.com/skfolio/skfolio/pull/640),
  [`7bc1219`](https://github.com/skfolio/skfolio/commit/7bc1219deabb87d038513c3ae3c4598ed445574c))


## v1.18.5 (2026-12-26)

### Bug Fixes

- **preprocessing**: Keep observations exactly at nan_threshold
  ([#621](https://github.com/skfolio/skfolio/pull/621),
  [`d01bb7e`](https://github.com/skfolio/skfolio/commit/d01bb7edde5156d0366fb9c246193204eeaa2067))


## v1.18.4 (2026-12-25)

### Bug Fixes

- **measures**: Preserve correlations with concentrated sample weights
  ([#606](https://github.com/skfolio/skfolio/pull/606),
  [`8863162`](https://github.com/skfolio/skfolio/commit/88631624bce0f101427a0c3c75108639683b4412))

- **optimization**: Apply min_return to the expected return in MaximumDiversification
  ([#611](https://github.com/skfolio/skfolio/pull/611),
  [`2c6cdff`](https://github.com/skfolio/skfolio/commit/2c6cdffcddfb0161bdab620312b5181d89ed8b3e))


## v1.18.3 (2026-12-25)

### Bug Fixes

- **model-selection**: Accept sequence inputs in cross-validators
  ([#605](https://github.com/skfolio/skfolio/pull/605),
  [`4b633af`](https://github.com/skfolio/skfolio/commit/4b633af2d6fcf3afc476d914415ed0f0e18e88c9))


## v1.18.2 (2026-12-25)

### Bug Fixes

- **containers**: Carry infinite values in AssetPanel ffill and bfill
  ([#595](https://github.com/skfolio/skfolio/pull/595),
  [`5bd483a`](https://github.com/skfolio/skfolio/commit/5bd483a2ea77801ecddcb416dcdfab568d0eccba))

- **metrics**: Normalize covariance diagnostic weights by gross exposure
  ([#593](https://github.com/skfolio/skfolio/pull/593),
  [`67ca6d6`](https://github.com/skfolio/skfolio/commit/67ca6d66cc4d7a1bf2460a8d652f317222cc5ff0))

- **optimization**: Restrict InverseVolatility to investable assets
  ([#602](https://github.com/skfolio/skfolio/pull/602),
  [`f9481ee`](https://github.com/skfolio/skfolio/commit/f9481ee30f56a35ccc5eee52b2b5526407023b1c))

### Build System

- **deps-dev**: Bump ty from 1.4.0 to 1.5.0 in the runtime group
  ([#627](https://github.com/skfolio/skfolio/pull/627),
  [`be75b7f`](https://github.com/skfolio/skfolio/commit/be75b7f9a34e03e29c23cb62fdc16e04ebf4be43))


## v1.18.1 (2026-12-25)

### Bug Fixes

- **distribution**: Validate empirical chart data
  ([#596](https://github.com/skfolio/skfolio/pull/596),
  [`6406c6a`](https://github.com/skfolio/skfolio/commit/6406c6a999dd841962d5bafda0bdd671e1422f22))

- **optimization**: Handle zero-weight clusters in HRP and Schur weight bounds
  ([#612](https://github.com/skfolio/skfolio/pull/612),
  [`0e02b8a`](https://github.com/skfolio/skfolio/commit/0e02b8a2fc4cbe060e0d1a85b2bb0a6cd8fc481d))

- **pre-selection**: Distinguish constant columns from small variations
  ([#613](https://github.com/skfolio/skfolio/pull/613),
  [`1df9e26`](https://github.com/skfolio/skfolio/commit/1df9e267261e1c655a36c6a9c7cbd75ed2a7569e))

### Build System

- **deps-dev**: Bump sphinx-llm from 1.1.0 to 1.2.0
  ([#616](https://github.com/skfolio/skfolio/pull/616),
  [`f125022`](https://github.com/skfolio/skfolio/commit/f12502222bce8f38522a54537272beee593bdd20))


## v1.18.0 (2026-12-22)

### Features

- **prior**: Model idiosyncratic correlations within known and inferred asset groups using
  BlockDiagonalEWCovariance ([#617](https://github.com/skfolio/skfolio/pull/617),
  [`eba6880`](https://github.com/skfolio/skfolio/commit/eba6880cfa55a31c09c97c94f7c1a8eb6caaf58a))


## v1.17.11 (2026-12-18)

### Bug Fixes

- **moments**: Preserve positive semidefiniteness and eliminate variance clipping bias in EW HAC
  estimators ([#608](https://github.com/skfolio/skfolio/pull/608),
  [`6b2433a`](https://github.com/skfolio/skfolio/commit/6b2433ab34d0a30f7e99bc413fcce1bcfb15ef54))

### Build System

- **deps-dev**: Bump ty from 1.3.0 to 1.4.0 in the runtime group
  ([#609](https://github.com/skfolio/skfolio/pull/609),
  [`3519988`](https://github.com/skfolio/skfolio/commit/351998878ed2fd0267e9bcf97b88cdb63f4d89f9))


## v1.17.10 (2026-12-17)

### Bug Fixes

- **moments**: Preserve EW covariance PSD on partial trading days
  ([#607](https://github.com/skfolio/skfolio/pull/607),
  [`077e7dd`](https://github.com/skfolio/skfolio/commit/077e7dd924d7cfef16e706bab3caf731cd939a40))


## v1.17.9 (2026-12-16)

### Bug Fixes

- **optimization**: Validate the beta confidence levels of convex optimizers
  ([#594](https://github.com/skfolio/skfolio/pull/594),
  [`44ed425`](https://github.com/skfolio/skfolio/commit/44ed425ad9b63bcb1d0fb1fb98af002b1e1ebf1b))


## v1.17.8 (2026-12-16)

### Bug Fixes

- **measures**: Validate the beta confidence level of tail risk measures
  ([#591](https://github.com/skfolio/skfolio/pull/591),
  [`b0e14af`](https://github.com/skfolio/skfolio/commit/b0e14aff485152ac72b9b877768ec0e65febb635))


## v1.17.7 (2026-12-16)

### Bug Fixes

- **measures**: Support sample weights in Gini mean difference
  ([#585](https://github.com/skfolio/skfolio/pull/585),
  [`343f09c`](https://github.com/skfolio/skfolio/commit/343f09cbcb1543649428ce24e4775835319cae4e))


## v1.17.6 (2026-12-16)

### Bug Fixes

- **population**: Return the median portfolio for quantile(q=0.5) with an odd number of portfolios
  ([#568](https://github.com/skfolio/skfolio/pull/568),
  [`9405093`](https://github.com/skfolio/skfolio/commit/9405093a82f8fac5dee897d10da47e1072a7a8a5))


## v1.17.5 (2026-12-15)

### Bug Fixes

- **containers**: Reject ambiguous mask export names
  ([#552](https://github.com/skfolio/skfolio/pull/552),
  [`8e08a0a`](https://github.com/skfolio/skfolio/commit/8e08a0a6d807e9abc96e8a2d6c42fcd2d3ae2c9d))

- **model-selection**: Preserve shifted rebalance dates
  ([#553](https://github.com/skfolio/skfolio/pull/553),
  [`8dc63a2`](https://github.com/skfolio/skfolio/commit/8dc63a283b1676e37c4de13cf2219cd626a36e59))


## v1.17.4 (2026-12-15)

### Bug Fixes

- **measures**: Return positive zero for zero risk so ratios are not -inf
  ([#564](https://github.com/skfolio/skfolio/pull/564),
  [`1890020`](https://github.com/skfolio/skfolio/commit/189002002b56e8f8c17e665d335f2c6249ebe779))

- **moments**: Clip the James-Stein shrinkage of ShrunkMu to [0, 1]
  ([#583](https://github.com/skfolio/skfolio/pull/583),
  [`f6ac5b7`](https://github.com/skfolio/skfolio/commit/f6ac5b743720df9fffebd1019026eb8a5d2aef59))

- **portfolio**: Support NumPy dtype and copy arguments
  ([#578](https://github.com/skfolio/skfolio/pull/578),
  [`c9d86d2`](https://github.com/skfolio/skfolio/commit/c9d86d225d017597cfe17f06f635cbed05e56a8d))

- **prior**: Use the view's beta and the prior weights in EntropyPooling prior views
  ([#589](https://github.com/skfolio/skfolio/pull/589),
  [`bab5f0c`](https://github.com/skfolio/skfolio/commit/bab5f0c6b3a6b94a26304ce81264efda06af2181))


## v1.17.3 (2026-12-15)

### Bug Fixes

- **distance**: Keep PearsonDistance matrices 2D for a single asset
  ([#557](https://github.com/skfolio/skfolio/pull/557),
  [`a38fdf9`](https://github.com/skfolio/skfolio/commit/a38fdf90b92a44438aefe1ef17aab4662067dbed))

- **utils**: Format infinite measures in Portfolio.summary
  ([#563](https://github.com/skfolio/skfolio/pull/563),
  [`3bdf7f9`](https://github.com/skfolio/skfolio/commit/3bdf7f9a81b65277c4dd273b25929ffe00a47a1a))


## v1.17.2 (2026-12-15)

### Bug Fixes

- **optimization**: Custom constraints in ratio optimization and risk budgeting
  ([#590](https://github.com/skfolio/skfolio/pull/590),
  [`15a68e3`](https://github.com/skfolio/skfolio/commit/15a68e3f3f4caeac328ddf9def136f66935d54f1))


## v1.17.1 (2026-12-14)

### Bug Fixes

- **optimization**: Improve ratio optimization with transaction costs and turnover constraints
  ([#588](https://github.com/skfolio/skfolio/pull/588),
  [`2d36656`](https://github.com/skfolio/skfolio/commit/2d36656ad903f2b5395276d865de68713a098744))


## v1.17.0 (2026-12-13)

### Features

- **optimization**: Speed up DistributionallyRobustCVaR and add costs, fees and regularization
  ([#587](https://github.com/skfolio/skfolio/pull/587),
  [`9ff8a6a`](https://github.com/skfolio/skfolio/commit/9ff8a6ad820c84e7ef37a0abb7a0715916099eaa))


## v1.16.3 (2026-12-13)

### Performance Improvements

- **optimization**: Avoid duplicate risk calculations in MeanRisk
  ([#586](https://github.com/skfolio/skfolio/pull/586),
  [`f14d7c1`](https://github.com/skfolio/skfolio/commit/f14d7c1476ff3c02a82a42f5235aec8a79eaa511))


## v1.16.2 (2026-12-12)

### Bug Fixes

- **optimization**: Compute reported variance and standard deviation from portfolio weights
  ([#581](https://github.com/skfolio/skfolio/pull/581),
  [`4909f50`](https://github.com/skfolio/skfolio/commit/4909f50eb3ad4542730f57410a395ad990268e27))


## v1.16.1 (2026-12-12)

### Bug Fixes

- Reuse fitted estimators when computing the efficient frontier
  ([#580](https://github.com/skfolio/skfolio/pull/580),
  [`75d2a67`](https://github.com/skfolio/skfolio/commit/75d2a67a9fdd5dec277871ef23067f846e50e314))


## v1.16.0 (2026-12-11)

### Documentation

- Show decimal precision in download badge ([#576](https://github.com/skfolio/skfolio/pull/576),
  [`623e8e3`](https://github.com/skfolio/skfolio/commit/623e8e3204d7457612eddfd2ab0c465026345c60))

### Features

- Support reusing fitted estimators with FrozenEstimator
  ([#577](https://github.com/skfolio/skfolio/pull/577),
  [`d5e97d5`](https://github.com/skfolio/skfolio/commit/d5e97d5e0ec0c0444282ee92d5ce065ed0690a26))


## v1.15.15 (2026-12-11)

### Bug Fixes

- **moments**: Reject sample_weight in LedoitWolf.fit instead of ignoring it
  ([#549](https://github.com/skfolio/skfolio/pull/549),
  [`527c63b`](https://github.com/skfolio/skfolio/commit/527c63ba2dbeab5a8bc275d0510fec987ddf587b))


## v1.15.14 (2026-12-11)

### Bug Fixes

- **measures**: Preserve upper-tail probabilities in expected max Sharpe
  ([#570](https://github.com/skfolio/skfolio/pull/570),
  [`2a13c72`](https://github.com/skfolio/skfolio/commit/2a13c728177eed4af41e90d7a9ef4aa768a5eb04))


## v1.15.13 (2026-12-11)

### Bug Fixes

- **optimization**: Apply asset-name linear constraints for array groups
  ([#569](https://github.com/skfolio/skfolio/pull/569),
  [`6dfde7b`](https://github.com/skfolio/skfolio/commit/6dfde7bbeb2642fe968b5db31980c974ec861d58))


## v1.15.12 (2026-12-11)

### Bug Fixes

- **prior**: Route fit metadata to prior_estimator in OpinionPooling
  ([#558](https://github.com/skfolio/skfolio/pull/558),
  [`48fa4c2`](https://github.com/skfolio/skfolio/commit/48fa4c25128c9866abaa00351e22453c2c5f17b9))

### Build System

- **deps-dev**: Bump ty from 0.0.109 to 1.3.0 ([#574](https://github.com/skfolio/skfolio/pull/574),
  [`002a6d6`](https://github.com/skfolio/skfolio/commit/002a6d60b2e132fc3913e283221343a7df8411f6))

### Continuous Integration

- Clean up Dependabot commit prefixes ([#575](https://github.com/skfolio/skfolio/pull/575),
  [`64c94f9`](https://github.com/skfolio/skfolio/commit/64c94f9f952940190ce319cdb101ba81c0539029))

- **actions**: Bump action-semantic-pull-request from 6.1.3 to 6.1.4
  ([#561](https://github.com/skfolio/skfolio/pull/561),
  [`13e4979`](https://github.com/skfolio/skfolio/commit/13e4979cb585564bfc33b25c853234ae64732387))


## v1.15.11 (2026-12-10)

### Bug Fixes

- **optimization**: Avoid excluding valid portfolios in ratio optimization or under long/short
  threshold constraints ([#572](https://github.com/skfolio/skfolio/pull/572),
  [`d9de531`](https://github.com/skfolio/skfolio/commit/d9de531e30bce23aa6895b71a9d3e1f505cf6aab))

### Continuous Integration

- Restore PR title validation on pull requests ([#573](https://github.com/skfolio/skfolio/pull/573),
  [`47df309`](https://github.com/skfolio/skfolio/commit/47df3091c1e42a1df89de5079e7a1311503f14e4))


## v1.15.10 (2026-12-02)

### Bug Fixes

- **optimization**: Correct downside targets, MAD and portfolio cost handling in MeanRisk and
  RiskBudgeting ([#559](https://github.com/skfolio/skfolio/pull/559),
  [`7d6b11f`](https://github.com/skfolio/skfolio/commit/7d6b11f99f96456a55b2171721d79a9ae4786acf))

- **optimization**: Share drawdown constraints and adjust variance scaling in MeanRisk
  ([#556](https://github.com/skfolio/skfolio/pull/556),
  [`4064e0e`](https://github.com/skfolio/skfolio/commit/4064e0e209e4ae00340d2b9606e1fa9200abf324))


## v1.15.9 (2026-12-01)

### Bug Fixes

- Align fit metadata handling with scikit-learn
  ([`1417887`](https://github.com/skfolio/skfolio/commit/1417887e4d918b782365704efab79676e072c9a9))

- **prior**: Keep the covariance 2D for a single asset in EntropyPooling and OpinionPooling
  ([#555](https://github.com/skfolio/skfolio/pull/555),
  [`705af68`](https://github.com/skfolio/skfolio/commit/705af6828d3d1c5d23f648d245c52516b5953f02))


## v1.15.8 (2026-12-01)

### Bug Fixes

- **measures**: Preserve single-asset correlation shape
  ([#551](https://github.com/skfolio/skfolio/pull/551),
  [`935eaab`](https://github.com/skfolio/skfolio/commit/935eaab17dce54703b638894790a7a2043ee9e00))

### Continuous Integration

- Reduce test suite runtime ([#547](https://github.com/skfolio/skfolio/pull/547),
  [`ab46c8c`](https://github.com/skfolio/skfolio/commit/ab46c8ce84b2c173473b67daa62f7f7f9a9df30c))


## v1.15.7 (2026-11-29)

### Bug Fixes

- **model-selection**: Clear stale online search results
  ([#528](https://github.com/skfolio/skfolio/pull/528),
  [`4f9d61c`](https://github.com/skfolio/skfolio/commit/4f9d61c74dec9b978c832fb37e2a3b498c98436c))

- **prior**: Keep the prior's sample weights in BlackLitterman
  ([#543](https://github.com/skfolio/skfolio/pull/543),
  [`99fd5b4`](https://github.com/skfolio/skfolio/commit/99fd5b4267bcf0374197299790bee86d967d0d87))

### Documentation

- **readme**: Fix broken DOI badge ([#546](https://github.com/skfolio/skfolio/pull/546),
  [`69fa720`](https://github.com/skfolio/skfolio/commit/69fa720d18f01ca93ebe54a0bd5de588ca8fdf95))


## v1.15.6 (2026-11-29)

### Bug Fixes

- **optimization**: Ignore risk_free_rate in FLPM constraint
  ([#526](https://github.com/skfolio/skfolio/pull/526),
  [`5f817b3`](https://github.com/skfolio/skfolio/commit/5f817b378e9db84250351ad0f9d6e16e2190c8be))

### Documentation

- **readme**: Update introduction ([#545](https://github.com/skfolio/skfolio/pull/545),
  [`0b15322`](https://github.com/skfolio/skfolio/commit/0b15322396a021798697893804cbdafff3107a80))


## v1.15.5 (2026-11-28)

### Bug Fixes

- **prior**: Pass unit scale and zero offset to TNC in EntropyPooling
  ([#539](https://github.com/skfolio/skfolio/pull/539),
  [`f76d64f`](https://github.com/skfolio/skfolio/commit/f76d64f8e80541017407146ccdd17b1cf03f7a08))


## v1.15.4 (2026-11-28)

### Bug Fixes

- **model-selection**: Reject offsets that reorder walk-forward anchors
  ([#535](https://github.com/skfolio/skfolio/pull/535),
  [`6794f15`](https://github.com/skfolio/skfolio/commit/6794f15e1475ee83afc137ae021c6b959c7e9055))

- **prior**: Keep sub-estimator moments when scaling to the investment horizon
  ([#538](https://github.com/skfolio/skfolio/pull/538),
  [`1181483`](https://github.com/skfolio/skfolio/commit/118148305184e4da7cf2bb4b42e6a3b1bf9e8827))

### Testing

- Cover the remaining 23 statements and raise the Codecov target to 99%
  ([#532](https://github.com/skfolio/skfolio/pull/532),
  [`b5aa6b5`](https://github.com/skfolio/skfolio/commit/b5aa6b5795faa42679d006d136237b1eea8e1575))

- **model-selection**: Align offset tests with chronological validation
  ([#541](https://github.com/skfolio/skfolio/pull/541),
  [`1de6fbc`](https://github.com/skfolio/skfolio/commit/1de6fbc34b1c43548ce854cb4c23da32bdac7ee8))


## v1.15.3 (2026-11-28)

### Bug Fixes

- **moments**: Bias-correct DCC startup standardization
  ([#540](https://github.com/skfolio/skfolio/pull/540),
  [`b48903b`](https://github.com/skfolio/skfolio/commit/b48903babda3f6934db1d5ca9ab86b799a1a6901))


## v1.15.2 (2026-11-27)

### Bug Fixes

- **moments**: Fix near-zero variance handling in RegimeAdjustedEWCovariance
  ([#527](https://github.com/skfolio/skfolio/pull/527),
  [`f2387b8`](https://github.com/skfolio/skfolio/commit/f2387b882a5ea70a55829cba234367b3f5c99dde))


## v1.15.1 (2026-11-27)

### Bug Fixes

- **portfolio**: Reject mismatched arithmetic identities
  ([#521](https://github.com/skfolio/skfolio/pull/521),
  [`6c04295`](https://github.com/skfolio/skfolio/commit/6c0429540921ed457eabd5afd22c5c274404a018))


## v1.15.0 (2026-11-27)

### Continuous Integration

- Retry failed documentation deployments ([#529](https://github.com/skfolio/skfolio/pull/529),
  [`6f676ff`](https://github.com/skfolio/skfolio/commit/6f676fff50b287943ef8458ecee3398acc3f7cf3))

### Features

- **portfolio**: Label composition bars with holding periods
  ([#514](https://github.com/skfolio/skfolio/pull/514),
  [`2a94bc8`](https://github.com/skfolio/skfolio/commit/2a94bc8e299a67600714fa8393926c72dbf01faf))

### Testing

- **model_selection**: Allow solver rounding near zero
  ([#522](https://github.com/skfolio/skfolio/pull/522),
  [`27fe0be`](https://github.com/skfolio/skfolio/commit/27fe0be4a9f20f8a9aa2fa42f7fe38c436e41a04))


## v1.14.6 (2026-11-23)

### Bug Fixes

- **prior**: Skip zero-probability experts in logarithmic OpinionPooling
  ([#519](https://github.com/skfolio/skfolio/pull/519),
  [`d38b9cf`](https://github.com/skfolio/skfolio/commit/d38b9cf869b7e97a35022660d28084a5741b69e6))


## v1.14.5 (2026-11-23)

### Bug Fixes

- **distribution**: Preserve asymmetric margins when sampling a vine
  ([#520](https://github.com/skfolio/skfolio/pull/520),
  [`d6e36b1`](https://github.com/skfolio/skfolio/commit/d6e36b1436b0513f1be786cbbbe00e990496b3e5))

- **optimization**: Pass homogenization factor to RiskBudgeting risk functions
  ([#516](https://github.com/skfolio/skfolio/pull/516),
  [`4ed8786`](https://github.com/skfolio/skfolio/commit/4ed8786e4f81a1b869524bdfc035707c383fb7b5))


## v1.14.4 (2026-11-20)

### Bug Fixes

- **attribution**: Zero inactive static-exposure contributions
  ([#510](https://github.com/skfolio/skfolio/pull/510),
  [`00c953e`](https://github.com/skfolio/skfolio/commit/00c953e7ef9970d1caf89ab80e79502c62075305))


## v1.14.3 (2026-11-20)

### Bug Fixes

- **descriptor**: Reset EW momentum history when assets become inactive
  ([#512](https://github.com/skfolio/skfolio/pull/512),
  [`1bba989`](https://github.com/skfolio/skfolio/commit/1bba989282e999a58bcf483a5f718e3576226409))


## v1.14.2 (2026-11-19)

### Bug Fixes

- **descriptor**: Bias-correct the EWMA of liquidity and short-interest descriptors
  ([#508](https://github.com/skfolio/skfolio/pull/508),
  [`9e2c29d`](https://github.com/skfolio/skfolio/commit/9e2c29db3b56442756722ed8de2df17ca0c014fe))


## v1.14.1 (2026-11-19)

### Bug Fixes

- **model-selection**: Train online search through trailing observations
  ([#509](https://github.com/skfolio/skfolio/pull/509),
  [`ab9d191`](https://github.com/skfolio/skfolio/commit/ab9d1913c7ca53d3d8d6f350ce576097c9d283d5))


## v1.14.0 (2026-11-19)

### Documentation

- Clarify hierarchical allocation terminology ([#511](https://github.com/skfolio/skfolio/pull/511),
  [`ba8e394`](https://github.com/skfolio/skfolio/commit/ba8e39401040afdb70fa3f4e20f73d184ae1ef49))

### Features

- **model_selection**: Support named estimator collections in online_predict
  ([#467](https://github.com/skfolio/skfolio/pull/467),
  [`9366d48`](https://github.com/skfolio/skfolio/commit/9366d4832429ed13c41936eda316a6ae1bee5b8a))


## v1.13.0 (2026-11-17)

### Bug Fixes

- **containers**: Preserve timezones in observation dates
  ([#492](https://github.com/skfolio/skfolio/pull/492),
  [`8c76976`](https://github.com/skfolio/skfolio/commit/8c769762e5db6acb81057fc747e961ba539f919e))

### Features

- **distance**: Add graph distances and point-in-time graph containers
  ([#489](https://github.com/skfolio/skfolio/pull/489),
  [`28b8efc`](https://github.com/skfolio/skfolio/commit/28b8efcab125f8fab35d9166e45e238b82f502cf))

- **portfolio**: Add graph dependency exposure ([#490](https://github.com/skfolio/skfolio/pull/490),
  [`ac9720c`](https://github.com/skfolio/skfolio/commit/ac9720c17d9de675760f48b1917f44ad4376b83f))


## v1.12.17 (2026-11-16)

### Bug Fixes

- **descriptor**: Correct EW betas, shrinkage, macro sensitivity and residual volatility for late
  listings and missing returns ([#507](https://github.com/skfolio/skfolio/pull/507),
  [`25d861b`](https://github.com/skfolio/skfolio/commit/25d861b9d1b7c5016a58cb3826571627b6399be3))

### Additional Release Information

- **descriptor**: The eps parameter in the affected EW descriptors is deprecated and ignored. It
  will be removed in version 2.0.

- The affected EW descriptors now reset their history when active_mask=False and return NaN when the
  required sensitivity cannot be estimated. Residual volatility starts accumulating residuals from
  the tenth observation used to estimate beta.


## v1.12.16 (2026-11-14)

### Bug Fixes

- **containers**: Preserve fields on fill preparation errors
  ([#482](https://github.com/skfolio/skfolio/pull/482),
  [`869ed25`](https://github.com/skfolio/skfolio/commit/869ed25c7fcce10bf40f2c9db1d5d84114e46e1f))


## v1.12.15 (2026-11-14)

### Bug Fixes

- **portfolio**: Preserve failed-period observation weights
  ([#477](https://github.com/skfolio/skfolio/pull/477),
  [`e933790`](https://github.com/skfolio/skfolio/commit/e933790a4bedebbfc0ea26ca66da5dc17ccf33d7))


## v1.12.14 (2026-11-14)

### Bug Fixes

- **pre_selection**: Preserve a single asset in DropCorrelated
  ([#505](https://github.com/skfolio/skfolio/pull/505),
  [`d778017`](https://github.com/skfolio/skfolio/commit/d778017f511745d9d6661ea7cc5a184f5f5b28e0))


## v1.12.13 (2026-11-14)

### Bug Fixes

- **preprocessing**: Keep mid-series NaN in prices_to_returns when fill_nan=False
  ([#506](https://github.com/skfolio/skfolio/pull/506),
  [`9d6720a`](https://github.com/skfolio/skfolio/commit/9d6720a255010fd4c908feac1cf44d1c852cba14))


## v1.12.12 (2026-11-13)

### Bug Fixes

- **portfolio**: Preserve zero exposure for Portfolio with no invested assets
  ([#473](https://github.com/skfolio/skfolio/pull/473),
  [`e819b26`](https://github.com/skfolio/skfolio/commit/e819b26d12e4514e60077d6a1e94c622d0cd7a35))


## v1.12.11 (2026-11-13)

### Bug Fixes

- **utils**: Keep deduplicated names unique when a suffixed name already exists
  ([#466](https://github.com/skfolio/skfolio/pull/466),
  [`1e76be8`](https://github.com/skfolio/skfolio/commit/1e76be8d1da17ebbc8aa271c7e5bc57ecda14476))


## v1.12.10 (2026-11-12)

### Chores

- Pin ty and align local and CI type checks ([#503](https://github.com/skfolio/skfolio/pull/503),
  [`9ab9b6d`](https://github.com/skfolio/skfolio/commit/9ab9b6d11aa3ca5106c37995a70e2d7ba072ce89))

### Performance Improvements

- **uncertainty-set**: Avoid materializing bootstrap sample cubes
  ([#461](https://github.com/skfolio/skfolio/pull/461),
  [`6cfacc0`](https://github.com/skfolio/skfolio/commit/6cfacc002bb5c463a9ccd47eb98927febb832656))


## v1.12.9 (2026-11-10)

### Bug Fixes

- **prior**: Allow negative correlation views in EntropyPooling
  ([#496](https://github.com/skfolio/skfolio/pull/496),
  [`b12794e`](https://github.com/skfolio/skfolio/commit/b12794eb3c1c68ea1f2f0b17e007ce0d8304e4c1))

- **prior**: Cast BlackLitterman view_confidences to float without mutating them
  ([#495](https://github.com/skfolio/skfolio/pull/495),
  [`7c62a6b`](https://github.com/skfolio/skfolio/commit/7c62a6b4c87b378f989ca2793ee0180cc9c3bd64))

### Continuous Integration

- Update type-check rules for ty 0.0.100 ([#500](https://github.com/skfolio/skfolio/pull/500),
  [`4eb2a82`](https://github.com/skfolio/skfolio/commit/4eb2a82ce2799118cf9ed4ad68fbe7922974227b))


## v1.12.8 (2026-11-08)

### Bug Fixes

- **measures**: Compute evar and edar per column for 2D inputs
  ([#471](https://github.com/skfolio/skfolio/pull/471),
  [`3eded63`](https://github.com/skfolio/skfolio/commit/3eded6381c8b6b2aabb7d8bd88706c42d7391f44))

### Documentation

- Keep code and tables when stripping Plotly figures from llms Markdown
  ([#494](https://github.com/skfolio/skfolio/pull/494),
  [`08ad80c`](https://github.com/skfolio/skfolio/commit/08ad80c64c2f46c7e56d11ec8c9d1dae7fe3f2fc))

- **readme**: Cite the published skfolio paper ([#493](https://github.com/skfolio/skfolio/pull/493),
  [`aa14348`](https://github.com/skfolio/skfolio/commit/aa1434826a38f25231d30f8ab190a05e1596fb76))


## v1.12.7 (2026-11-06)

### Bug Fixes

- **optimization**: Correct hierarchical distance fitting and weight bounds
  ([#488](https://github.com/skfolio/skfolio/pull/488),
  [`5f1929c`](https://github.com/skfolio/skfolio/commit/5f1929ccb25ca5962119ca7dc8cbc9ca71c32d86))


## v1.12.6 (2026-11-06)

### Bug Fixes

- **containers**: Validate panel inputs and support cross-validation slicing
  ([#487](https://github.com/skfolio/skfolio/pull/487),
  [`9c3d032`](https://github.com/skfolio/skfolio/commit/9c3d032f62ab7fd1c12ae8799d8a0ecba8e4ff1b))

### Refactoring

- **distance**: Split estimators into modules and reduce array copies
  ([#486](https://github.com/skfolio/skfolio/pull/486),
  [`153cd91`](https://github.com/skfolio/skfolio/commit/153cd9149511c1231e1783a23cb6cd4061512bd2))


## v1.12.5 (2026-10-29)

### Bug Fixes

- **containers**: Preserve inactive values when filling fields
  ([#478](https://github.com/skfolio/skfolio/pull/478),
  [`91fb7bb`](https://github.com/skfolio/skfolio/commit/91fb7bb83112a9c345bc8f840fd1cb15eb5000a7))

### Continuous Integration

- Make release publishing retryable ([#481](https://github.com/skfolio/skfolio/pull/481),
  [`75ca4c6`](https://github.com/skfolio/skfolio/commit/75ca4c689a717d9e5a345796761acbf5aa1473b8))


## v1.12.4 (2026-10-29)

### Bug Fixes

- **optimization**: Enforce variance and semi-variance limits under MAXIMIZE_RATIO
  ([#480](https://github.com/skfolio/skfolio/pull/480),
  [`39a30ef`](https://github.com/skfolio/skfolio/commit/39a30ef612a0ce0ac981fb2252add6fc7362c2e5))


## v1.12.3 (2026-10-29)

### Bug Fixes

- **optimization**: Report infeasible and unbounded problems explicitly
  ([#475](https://github.com/skfolio/skfolio/pull/475),
  [`eb84e41`](https://github.com/skfolio/skfolio/commit/eb84e41c8578d45333a2633861299ad31b466d9a))


## v1.12.2 (2026-10-26)

### Bug Fixes

- Avoid pandas inplace keyword deprecated in pandas 3.1
  ([#468](https://github.com/skfolio/skfolio/pull/468),
  [`f4cd3a9`](https://github.com/skfolio/skfolio/commit/f4cd3a94362350a2732d6538d9bbd57fea144149))

### Documentation

- Clarify AI contributions and PR review guidelines
  ([#470](https://github.com/skfolio/skfolio/pull/470),
  [`cd76bbe`](https://github.com/skfolio/skfolio/commit/cd76bbeca74fc68dccdd6cd81166f85a4bd7f3df))


## v1.12.1 (2026-10-25)

### Bug Fixes

- **utils**: Keep stationary bootstrap from changing NumPy's global RNG
  ([#465](https://github.com/skfolio/skfolio/pull/465),
  [`4d546b4`](https://github.com/skfolio/skfolio/commit/4d546b42f1bf1869d9fcf737828b020cdda5a89d))


## v1.12.0 (2026-10-25)

### Features

- **model_selection**: Support named estimator collections in cross_val_predict
  ([#403](https://github.com/skfolio/skfolio/pull/403),
  [`3d6ec2c`](https://github.com/skfolio/skfolio/commit/3d6ec2cc3fd8c3a6fa45a08e35dc360b39bfbf04))


## v1.11.0 (2026-10-24)

### Features

- **moments**: Add sample_weight support to EmpiricalCovariance
  ([#417](https://github.com/skfolio/skfolio/pull/417),
  [`ef0cbfd`](https://github.com/skfolio/skfolio/commit/ef0cbfd31e32f9fa6a7f53972ebcd3656679eb5b))


## v1.10.3 (2026-10-23)

### Bug Fixes

- **distribution**: Exclude user-fixed parameters from the univariate n_params
  ([#450](https://github.com/skfolio/skfolio/pull/450),
  [`1213b8d`](https://github.com/skfolio/skfolio/commit/1213b8db5474e77e21b5bfb77a2f81d7cad55e08))


## v1.10.2 (2026-10-23)

### Bug Fixes

- **model_selection**: Preserve final rebalancing date with negative offsets
  ([#452](https://github.com/skfolio/skfolio/pull/452),
  [`d3fa20d`](https://github.com/skfolio/skfolio/commit/d3fa20d8195c4cb4a81f1971a90bf351b9e37dd9))


## v1.10.1 (2026-10-23)

### Bug Fixes

- **measures**: Stabilize entropic risk calculation
  ([#440](https://github.com/skfolio/skfolio/pull/440),
  [`d85cdde`](https://github.com/skfolio/skfolio/commit/d85cdde6b5c53753e7397e63b322075ae79dd420))

- **moments**: Preserve HAC lags across missing observations
  ([#457](https://github.com/skfolio/skfolio/pull/457),
  [`a113480`](https://github.com/skfolio/skfolio/commit/a113480e0376b4ee030234bf5faebf675f4d3b37))

### Documentation

- **model-selection**: Correct WalkForward calendar recipes
  ([#460](https://github.com/skfolio/skfolio/pull/460),
  [`47d2ac5`](https://github.com/skfolio/skfolio/commit/47d2ac57b6a586fe7b24abc909bfd9b92d0f711a))


## v1.10.0 (2026-10-22)

### Features

- **distribution**: Add joint survival probabilities for copulas
  ([#462](https://github.com/skfolio/skfolio/pull/462),
  [`5ffd32f`](https://github.com/skfolio/skfolio/commit/5ffd32f2070f670278033f03ecb4edde835c06a6))


## v1.9.13 (2026-10-22)

### Bug Fixes

- **distribution**: Apply the log1p jacobian when scoring a log-transformed vine
  ([#456](https://github.com/skfolio/skfolio/pull/456),
  [`092cd6a`](https://github.com/skfolio/skfolio/commit/092cd6a6d1a20d7526d991f7215bc31cf8001cc0))


## v1.9.12 (2026-10-22)

### Bug Fixes

- Restore pandas 3.1 compatibility ([#458](https://github.com/skfolio/skfolio/pull/458),
  [`1aa2b48`](https://github.com/skfolio/skfolio/commit/1aa2b483102c69807776b68ba9512d41a6258385))

### Documentation

- **moments**: Clarify that EquilibriumMu weights are used as given
  ([#446](https://github.com/skfolio/skfolio/pull/446),
  [`c995dcd`](https://github.com/skfolio/skfolio/commit/c995dcdba31c200b3b3fee73f7f5392c3c8a4596))


## v1.9.11 (2026-10-21)

### Bug Fixes

- **alpha**: Use average ranks for ties ([#442](https://github.com/skfolio/skfolio/pull/442),
  [`c8b1202`](https://github.com/skfolio/skfolio/commit/c8b120257918bb0a23ff13725565afe0fb89fcc0))

### Documentation

- **portfolio**: Document dictionary weight alignment
  ([#434](https://github.com/skfolio/skfolio/pull/434),
  [`d2616bd`](https://github.com/skfolio/skfolio/commit/d2616bd25f7bd917dc27e67f339948f38e5c17ce))


## v1.9.10 (2026-10-21)

### Bug Fixes

- **moments**: Calibrate diagonal first-moment STVU
  ([#445](https://github.com/skfolio/skfolio/pull/445),
  [`e398f4d`](https://github.com/skfolio/skfolio/commit/e398f4d159e6629442851df27c41db22bf1502a6))


## v1.9.9 (2026-10-21)

### Bug Fixes

- **utils**: Support pandas column slices in safe_indexing
  ([#444](https://github.com/skfolio/skfolio/pull/444),
  [`bdb0de5`](https://github.com/skfolio/skfolio/commit/bdb0de5bb358201482dbf8e6270772da80eb8e17))


## v1.9.8 (2026-10-21)

### Bug Fixes

- **moments**: Reject negative implied volatilities
  ([#443](https://github.com/skfolio/skfolio/pull/443),
  [`9c1af18`](https://github.com/skfolio/skfolio/commit/9c1af18fc4efa66b5f2b9697a4860dde4930e49a))

### Documentation

- Complete llms.txt descriptions and group pages into sections
  ([#441](https://github.com/skfolio/skfolio/pull/441),
  [`e1af0ef`](https://github.com/skfolio/skfolio/commit/e1af0ef5a2da4d8845b65f367957ac2b0e793306))


## v1.9.7 (2026-10-20)

### Bug Fixes

- **preprocessing**: Drop all-missing price columns before dropping rows
  ([#435](https://github.com/skfolio/skfolio/pull/435),
  [`2e8c784`](https://github.com/skfolio/skfolio/commit/2e8c78492118800f1ba5bfc82de63a9e5af3ab0d))


## v1.9.6 (2026-10-18)

### Bug Fixes

- **moments**: Preserve caller implied volatility arrays
  ([#438](https://github.com/skfolio/skfolio/pull/438),
  [`5359407`](https://github.com/skfolio/skfolio/commit/5359407cd41e1f2cae066bb706e52814707eaa19))


## v1.9.5 (2026-10-18)

### Bug Fixes

- **containers**: Reject case-colliding save fields
  ([#437](https://github.com/skfolio/skfolio/pull/437),
  [`40bdcd0`](https://github.com/skfolio/skfolio/commit/40bdcd019e503c818640dae2eab5fcc4e4c836c2))

### Testing

- Simplify repeated tests and repair ineffective assertions
  ([#432](https://github.com/skfolio/skfolio/pull/432),
  [`d490ee8`](https://github.com/skfolio/skfolio/commit/d490ee83cb54f125ce12eb8bde996d4d93e7a31e))


## v1.9.4 (2026-10-17)

### Bug Fixes

- **model-selection**: Handle empty calendar windows in WalkForward
  ([#427](https://github.com/skfolio/skfolio/pull/427),
  [`eeca25b`](https://github.com/skfolio/skfolio/commit/eeca25b2a0157a23f4ee4f7670f483461574d486))


## v1.9.3 (2026-10-16)

### Bug Fixes

- **model-selection**: Include final randomized window
  ([#433](https://github.com/skfolio/skfolio/pull/433),
  [`70819bf`](https://github.com/skfolio/skfolio/commit/70819bf83f23346e86fbd54c2232e12b35a43ded))


## v1.9.2 (2026-10-16)

### Bug Fixes

- **ShrunkMu**: Correct the Bodnar-Okhrin shrinkage coefficient
  ([#398](https://github.com/skfolio/skfolio/pull/398),
  [`8438a29`](https://github.com/skfolio/skfolio/commit/8438a2972ab2d8997033efe38dfe56910a538854))

### Testing

- **descriptor**: Assert sensitivity behaviour through public outputs
  ([#397](https://github.com/skfolio/skfolio/pull/397),
  [`3752795`](https://github.com/skfolio/skfolio/commit/375279564edd484a040547c6acf05d84497c6e0a))

### Additional Release Information

- **ShrunkMu**: ShrunkMu(method=ShrunkMuMethods.BODNAR_OKHRIN) now uses the target's quadratic form
  in beta's denominator, matching the formula published by Bodnar, Okhrin and Parolya. This changes
  estimated expected returns. James-Stein and Bayes-Stein estimates are unaffected.


## v1.9.1 (2026-10-16)

### Bug Fixes

- **portfolio**: Use the default finite-difference step for drawdown contributions
  ([#384](https://github.com/skfolio/skfolio/pull/384),
  [`f066a15`](https://github.com/skfolio/skfolio/commit/f066a150e9f74aa319a62523f3b6b4dc18953994))

### Documentation

- Improve readme and add documentation snippet tests
  ([#431](https://github.com/skfolio/skfolio/pull/431),
  [`9d6bc3a`](https://github.com/skfolio/skfolio/commit/9d6bc3a764fd9b88b59dc469057bfeaaf0790d62))


## v1.9.0 (2026-10-16)

### Features

- **measures**: Add probabilistic and deflated Sharpe ratios
  ([#255](https://github.com/skfolio/skfolio/pull/255),
  [`018dbaa`](https://github.com/skfolio/skfolio/commit/018dbaa9743490bc9dc32fcbd1d901c26efa0356))


## v1.8.6 (2026-10-14)

### Bug Fixes

- **alpha**: Account for overlapping windows in the IC t-statistic
  ([#409](https://github.com/skfolio/skfolio/pull/409),
  [`246176c`](https://github.com/skfolio/skfolio/commit/246176ccfbbb1faabe43d44a510a38ad7f5193d1))

### Continuous Integration

- Validate PR titles and require approval for major releases
  ([#428](https://github.com/skfolio/skfolio/pull/428),
  [`878bda1`](https://github.com/skfolio/skfolio/commit/878bda1a75cba1390f2f766dbd76378703b86912))


## v1.8.5 (2026-10-12)

### Bug Fixes

- **optimization**: Use the degree-2 worst-case variance in the MAXIMIZE_RATIO objective
  ([#425](https://github.com/skfolio/skfolio/pull/425),
  [`ab34a25`](https://github.com/skfolio/skfolio/commit/ab34a252744b6eee5e0273e685be75b9de844c69))


## v1.8.4 (2026-10-12)

### Performance Improvements

- **optimization**: Use sparse sorting networks for Gini mean difference
  ([#295](https://github.com/skfolio/skfolio/pull/295),
  [`b7e8287`](https://github.com/skfolio/skfolio/commit/b7e82875ca2be71a9d4c4105cb5430b68122c949))


## v1.8.3 (2026-10-12)

### Bug Fixes

- **prior**: Seed SyntheticData conditioning noise and draw it independently per asset
  ([#419](https://github.com/skfolio/skfolio/pull/419),
  [`5d3acca`](https://github.com/skfolio/skfolio/commit/5d3acca969a6d12116d8365b22facc0327e9da02))


## v1.8.2 (2026-10-12)

### Bug Fixes

- **equations**: Multiply consecutive signs in linear equations
  ([#423](https://github.com/skfolio/skfolio/pull/423),
  [`5cff516`](https://github.com/skfolio/skfolio/commit/5cff516e7adc2864d3fdfa7d8f9a910a67ec75d5))


## v1.8.1 (2026-10-10)

### Bug Fixes

- **model-selection**: Assign trailing observations to the last CombinatorialPurgedCV fold
  ([#414](https://github.com/skfolio/skfolio/pull/414),
  [`a479a42`](https://github.com/skfolio/skfolio/commit/a479a42addbb7face6df026d377113a9ccb4ae55))

### Documentation

- Restore llms-full.txt and use actual example titles in llms.txt
  ([#418](https://github.com/skfolio/skfolio/pull/418),
  [`4fe0c76`](https://github.com/skfolio/skfolio/commit/4fe0c769822e228517189ad020c35bd723f8ed47))


## v1.8.0 (2026-10-09)

### Features

- Extend sample-weight support across risk measures
  ([#412](https://github.com/skfolio/skfolio/pull/412),
  [`a75fb77`](https://github.com/skfolio/skfolio/commit/a75fb772b57ec1fc2034c75d38d0af1ae5a348b4))


## v1.7.1 (2026-10-08)

### Bug Fixes

- Correct weighted downside risk and prevent VaR from skipping rare losses
  ([#410](https://github.com/skfolio/skfolio/pull/410),
  [`ec062b6`](https://github.com/skfolio/skfolio/commit/ec062b63305a207f5dd2d821fe83eab54bde6f46))

- **portfolio**: Correct weighted rolling measures and NaN handling
  ([#404](https://github.com/skfolio/skfolio/pull/404),
  [`40091bb`](https://github.com/skfolio/skfolio/commit/40091bbd08c13d4c0ea7d52a6e7087285b971229))

### Documentation

- Update parameter grids in the HRP vs HERC tutorial
  ([#408](https://github.com/skfolio/skfolio/pull/408),
  [`0d7c8f4`](https://github.com/skfolio/skfolio/commit/0d7c8f404459aad7bc700c422afae51ff5d7ac2f))


## v1.7.0 (2026-10-07)

### Features

- **optimization**: Support online learning for HRP and Schur Complementary
  ([#342](https://github.com/skfolio/skfolio/pull/342),
  [`21e68be`](https://github.com/skfolio/skfolio/commit/21e68beda7d1f11914d333c9aec3478227dd947e))

### Additional Release Information

- **optimization**: HRP, HERC and Schur no longer inherit from BaseHierarchicalOptimization.
  Existing custom subclasses remain supported through the deprecation period. Legacy public imports
  and the HRP/Schur hierarchical_clustering_estimator parameter are deprecated for removal in 2.0.

- CovarianceDistance rejects invalid covariance matrices.


## v1.6.0 (2026-10-07)

### Features

- **seriation**: Add hierarchical and spectral seriation estimators
  ([#407](https://github.com/skfolio/skfolio/pull/407),
  [`3eeb7dc`](https://github.com/skfolio/skfolio/commit/3eeb7dc845d5af7c60103c17c0603ddb85d65562))


## v1.5.0 (2026-10-07)

### Features

- **optimization**: Unify failure handling and fallback behavior
  ([#406](https://github.com/skfolio/skfolio/pull/406),
  [`3322df2`](https://github.com/skfolio/skfolio/commit/3322df27595590c6acec5d3f7cf6500e6dff296d))


## v1.4.12 (2026-10-06)

### Bug Fixes

- **optimization**: Improve Schur gamma search accuracy and robustness
  ([#405](https://github.com/skfolio/skfolio/pull/405),
  [`99fa21e`](https://github.com/skfolio/skfolio/commit/99fa21ed764ccc6d252d461a7e8e43a5864fdb8f))


## v1.4.11 (2026-10-03)

### Bug Fixes

- **optimization**: Correct BenchmarkTracker partial_fit
  ([`918d77b`](https://github.com/skfolio/skfolio/commit/918d77b51dcb5debe0a639818d462cb1c5042420))

- **optimization**: Correct MaximumDiversification partial_fit
  ([`0e64bef`](https://github.com/skfolio/skfolio/commit/0e64bef929e7848a19bd831e57b7a1cb324efac8))

- **optimization**: Prevent duplicate fallbacks in nested fit calls
  ([`acd204d`](https://github.com/skfolio/skfolio/commit/acd204dca6315a9df2ed24227c1b140a81e37c19))

### Continuous Integration

- Enforce type checking with ty ([#364](https://github.com/skfolio/skfolio/pull/364),
  [`5b657bd`](https://github.com/skfolio/skfolio/commit/5b657bda012deb44dedaaf1880fa2e69eb7cba1d))

### Documentation

- **optimization**: Clarify online failure handling and restarts
  ([`d62d5a8`](https://github.com/skfolio/skfolio/commit/d62d5a82897ee54b063e78f7ed8f22efe552cc0c))


## v1.4.10 (2026-09-30)

### Bug Fixes

- Accept X keyword in Mahalanobis and scorer calls
  ([`56fa99c`](https://github.com/skfolio/skfolio/commit/56fa99cd5fe7c2f65d8061220c730a2f6929e222))

- **distribution**: Resolve marginal plot asset selectors
  ([`98489b2`](https://github.com/skfolio/skfolio/commit/98489b2fdfdf5beb4669a9841b8d9efa5faa6d5b))

- **optimization**: Consistently normalize position thresholds
  ([`4962f27`](https://github.com/skfolio/skfolio/commit/4962f272bba5d4346c1e253ac2797a1ac4c7bf7d))

- **optimization**: Fix fallback failures and duplicate error logging
  ([`67a8e57`](https://github.com/skfolio/skfolio/commit/67a8e573c333aa04290c49e7c84fef5428566da7))

- **optimization**: Retain the first Schur turning-point result
  ([`e345c01`](https://github.com/skfolio/skfolio/commit/e345c019927c6f95b05b21b91c5dbb494883bd77))

- **optimization**: Route fit parameters to fallback estimators
  ([`88a816c`](https://github.com/skfolio/skfolio/commit/88a816c543d67eeeb8935e98883b85bce81b5102))

- **optimization**: Validate mixed-integer weight bounds before comparison
  ([`859ad9a`](https://github.com/skfolio/skfolio/commit/859ad9a0707c2fab4dbde72559435ec160356c64))

- **prior**: Support array-like inputs in time-series factor models
  ([`d95d297`](https://github.com/skfolio/skfolio/commit/d95d2971cf884df5b3006cfbd1207ebc391e0b67))


## v1.4.9 (2026-09-29)

### Bug Fixes

- **prior**: Accept opinion probabilities that sum to one up to rounding
  ([#390](https://github.com/skfolio/skfolio/pull/390),
  [`e6ce378`](https://github.com/skfolio/skfolio/commit/e6ce3782b9d94cad66b2e93d8f4c5b774381bfa9))


## v1.4.8 (2026-09-28)

### Bug Fixes

- **measures**: Rescale sample weights that do not sum to one
  ([#373](https://github.com/skfolio/skfolio/pull/373),
  [`d2dbbb0`](https://github.com/skfolio/skfolio/commit/d2dbbb0346860d898eaf3a0df7c8d862969c7a3a))


## v1.4.7 (2026-09-28)

### Bug Fixes

- **model-selection**: Reject insufficient WalkForward data consistently
  ([#335](https://github.com/skfolio/skfolio/pull/335),
  [`d259aa8`](https://github.com/skfolio/skfolio/commit/d259aa8f13b831a85d74838f294eb5cac9fdfd5f))

- **pre-selection**: Honor exact non-dominated minimum
  ([#337](https://github.com/skfolio/skfolio/pull/337),
  [`3d5c3c7`](https://github.com/skfolio/skfolio/commit/3d5c3c7ff22ae3501ad1cd524a92e66b83566b6e))


## v1.4.6 (2026-09-28)

### Bug Fixes

- **portfolio**: Annualize risk_free_rate with the mean in annualized ratios
  ([#288](https://github.com/skfolio/skfolio/pull/288),
  [`b7dfc0d`](https://github.com/skfolio/skfolio/commit/b7dfc0de1ea815b8dc139fbdaccf8c76066ded52))

- **pre-selection**: Retain unlisted expirations
  ([#328](https://github.com/skfolio/skfolio/pull/328),
  [`c9dfb6f`](https://github.com/skfolio/skfolio/commit/c9dfb6f84b466bbc4bcae4ef5b522ddc37dd106f))


## v1.4.5 (2026-09-28)

### Bug Fixes

- **portfolio**: Use consistent volatilities in diversification
  ([#385](https://github.com/skfolio/skfolio/pull/385),
  [`22ed379`](https://github.com/skfolio/skfolio/commit/22ed3796dec7b71bfd99241be89a95875b5dcb22))

### Build System

- Define the Ruff scope once and drop the pre-commit regexes
  ([#388](https://github.com/skfolio/skfolio/pull/388),
  [`68de6c6`](https://github.com/skfolio/skfolio/commit/68de6c6dff60532fa83dce61d5e35188531e6ebe))


## v1.4.4 (2026-09-28)

### Bug Fixes

- Bound Knuth binning and check currency returns on fitted rows
  ([#387](https://github.com/skfolio/skfolio/pull/387),
  [`a41d67c`](https://github.com/skfolio/skfolio/commit/a41d67c7e4e6714082ecd54045bf9fdc8b0cb852))

### Documentation

- Record why doctest print options live in src/conftest.py
  ([#389](https://github.com/skfolio/skfolio/pull/389),
  [`98f4c72`](https://github.com/skfolio/skfolio/commit/98f4c72bc3143ac37ce7d1e3192acf1a44d0c847))

- **contributing**: Document the CI checks and the PR title format
  ([#372](https://github.com/skfolio/skfolio/pull/372),
  [`1052d0b`](https://github.com/skfolio/skfolio/commit/1052d0bb4a87a12e4dacc16b26ea51abdfe4449e))


## v1.4.3 (2026-09-27)

### Bug Fixes

- Narrow two broad except Exception handlers to the expected errors
  ([#380](https://github.com/skfolio/skfolio/pull/380),
  [`f82b8ed`](https://github.com/skfolio/skfolio/commit/f82b8edf61026c74a16e7e06da4e16d3e7d96ae9))

### Chores

- Remove the unused JupyterLab Docker image ([#360](https://github.com/skfolio/skfolio/pull/360),
  [`fdb8fbb`](https://github.com/skfolio/skfolio/commit/fdb8fbb60181d180097b83c508ffd5c55dfb170a))

### Refactoring

- Enforce ruff annotation rules across src ([#366](https://github.com/skfolio/skfolio/pull/366),
  [`7a91670`](https://github.com/skfolio/skfolio/commit/7a91670fc7ef095d37a3c48055d3f3797946cc04))


## v1.4.2 (2026-09-27)

### Bug Fixes

- Correct metadata routing keys and Marchenko-Pastur fit
  ([#376](https://github.com/skfolio/skfolio/pull/376),
  [`8ce4a98`](https://github.com/skfolio/skfolio/commit/8ce4a982b48f248e431aebb004d55f13dca1f13f))


## v1.4.1 (2026-09-26)

### Bug Fixes

- **measures**: Count the starting wealth as the first drawdown peak
  ([#375](https://github.com/skfolio/skfolio/pull/375),
  [`9d88b5f`](https://github.com/skfolio/skfolio/commit/9d88b5fc60e8b9240fffd5f162ce568764e91881))

### Continuous Integration

- Run the pre-commit hooks in CI ([#353](https://github.com/skfolio/skfolio/pull/353),
  [`f01f187`](https://github.com/skfolio/skfolio/commit/f01f18789794ee806cdaf31f98b4c28c9b36fef6))

### Documentation

- Require docstrings in src with numpydoc validation
  ([#355](https://github.com/skfolio/skfolio/pull/355),
  [`9d3c710`](https://github.com/skfolio/skfolio/commit/9d3c710c4e177bb097758871f7c1d936156324f5))

- **contributing**: Explain why uv.lock is not committed (#345)
  ([#358](https://github.com/skfolio/skfolio/pull/358),
  [`d5aeefa`](https://github.com/skfolio/skfolio/commit/d5aeefac8120b9aa05df81d0ba43a607f386579b))


## v1.4.0 (2026-09-26)

### Features

- **portfolio**: Add plot_composition_treemap ([#248](https://github.com/skfolio/skfolio/pull/248),
  [`288293d`](https://github.com/skfolio/skfolio/commit/288293dd771805e444de1bc5a15aafc6da08895f))

### Testing

- Pin the expected message on every pytest.raises
  ([#357](https://github.com/skfolio/skfolio/pull/357),
  [`bf79675`](https://github.com/skfolio/skfolio/commit/bf7967593ea69961fb8981c3c81d9bc271b8c73d))

- **utils**: Cover the untested branches of utils/tools.py
  ([#354](https://github.com/skfolio/skfolio/pull/354),
  [`f45fa1e`](https://github.com/skfolio/skfolio/commit/f45fa1e1915ae17d0b07a3912af44946e38e77e4))


## v1.3.4 (2026-09-25)

### Bug Fixes

- **measures**: Compute evar in stable log-sum-exp form
  ([#359](https://github.com/skfolio/skfolio/pull/359),
  [`b5a0daa`](https://github.com/skfolio/skfolio/commit/b5a0daa4a77fdf22a4dc6ef447e22353969424e3))


## v1.3.3 (2026-09-25)

### Bug Fixes

- **measures**: Make value_at_risk consistent at integer tail sizes
  ([#343](https://github.com/skfolio/skfolio/pull/343),
  [`0217735`](https://github.com/skfolio/skfolio/commit/021773536d6f263d3c5eea64e507552c7f1b9396))


## v1.3.2 (2026-09-24)

### Bug Fixes

- **portfolio**: Preserve sample weights across multi-period updates
  ([#338](https://github.com/skfolio/skfolio/pull/338),
  [`657bcb7`](https://github.com/skfolio/skfolio/commit/657bcb755621d4bb0530e59d96323d5a8d32230a))


## v1.3.1 (2026-09-23)

### Bug Fixes

- **population**: Prevent crash when plotting ratio measures on surfaces
  ([#330](https://github.com/skfolio/skfolio/pull/330),
  [`5b8a89f`](https://github.com/skfolio/skfolio/commit/5b8a89f34853bdd83866635a776a3c80a357ad9b))

### Build System

- Add deptry checks and remove direct joblib dependency
  ([#320](https://github.com/skfolio/skfolio/pull/320),
  [`505eb8b`](https://github.com/skfolio/skfolio/commit/505eb8b7a41687596e358e98bfdf6b31be20e1ab))

### Documentation

- Fix opinion pooling example and document solver fallback
  ([#293](https://github.com/skfolio/skfolio/pull/293),
  [`cb0147a`](https://github.com/skfolio/skfolio/commit/cb0147aa22fc828401e0b8a34d8e9085ae58ff6b))

### Refactoring

- **attribution**: Decompose Attribution.__post_init__
  ([#322](https://github.com/skfolio/skfolio/pull/322),
  [`eb73a4c`](https://github.com/skfolio/skfolio/commit/eb73a4cfe3136d5615a6047060705695d4462588))

- **containers**: Decompose validate_asset_panel and AssetPanel.info
  ([#324](https://github.com/skfolio/skfolio/pull/324),
  [`9032831`](https://github.com/skfolio/skfolio/commit/9032831cb7a38998c175cd3ab842767c5aa23dc3))

- **optimization**: Extract convex constraint and objective builders
  ([#323](https://github.com/skfolio/skfolio/pull/323),
  [`5e7191c`](https://github.com/skfolio/skfolio/commit/5e7191c4795880de9d2d28c3db7c92f5dd711f91))


## v1.3.0 (2026-09-20)

### Features

- **moments**: Add GeodesicShrinkageCovariance estimator
  ([#259](https://github.com/skfolio/skfolio/pull/259),
  [`89a8edd`](https://github.com/skfolio/skfolio/commit/89a8eddd34a0192b9c7d9d960cd640002768787b))


## v1.2.9 (2026-09-19)

### Bug Fixes

- **stats**: Stabilize cov_nearest for nearly singular covariance matrices
  ([#332](https://github.com/skfolio/skfolio/pull/332),
  [`83f91f4`](https://github.com/skfolio/skfolio/commit/83f91f4c8ac9eb458539f64963a89a9f0d263d69))


## v1.2.8 (2026-09-16)

### Bug Fixes

- **portfolio**: Prevent multi-period arithmetic from resetting settings
  ([#317](https://github.com/skfolio/skfolio/pull/317),
  [`efbddac`](https://github.com/skfolio/skfolio/commit/efbddacb9eeb07e1c7b982968c1804a2a6637342))


## v1.2.7 (2026-09-16)

### Bug Fixes

- **portfolio**: Validate portfolio constructor sample weights
  ([#315](https://github.com/skfolio/skfolio/pull/315),
  [`eaaace8`](https://github.com/skfolio/skfolio/commit/eaaace8976173d85fd8399a9eb4827feb5852fa1))

### Documentation

- Add missing doctest examples ([#314](https://github.com/skfolio/skfolio/pull/314),
  [`fa5b935`](https://github.com/skfolio/skfolio/commit/fa5b93556f51f6893371807bfe63704b375821f1))


## v1.2.6 (2026-09-15)

### Bug Fixes

- **optimization**: Normalize target weights in maximum-ratio optimization
  ([#318](https://github.com/skfolio/skfolio/pull/318),
  [`fecc0b7`](https://github.com/skfolio/skfolio/commit/fecc0b780f5db4b801030bace8265cb94ba40b52))


## v1.2.5 (2026-09-15)

### Bug Fixes

- **pre-selection**: Apply absolute correlations
  ([#311](https://github.com/skfolio/skfolio/pull/311),
  [`74ad22d`](https://github.com/skfolio/skfolio/commit/74ad22d85a0e6c7bb6fd79562b062fff906702a7))

### Testing

- Expand coverage and fix edge-case failures ([#313](https://github.com/skfolio/skfolio/pull/313),
  [`4aceaf5`](https://github.com/skfolio/skfolio/commit/4aceaf510581b6102924b7cb2c42ba81b0d7fe77))


## v1.2.4 (2026-09-14)

### Bug Fixes

- **portfolio**: Support nullable pandas returns in Portfolio
  ([#310](https://github.com/skfolio/skfolio/pull/310),
  [`307a9a4`](https://github.com/skfolio/skfolio/commit/307a9a411379d5348a5e5214a09118f29ee0fbea))


## v1.2.3 (2026-09-13)

### Bug Fixes

- **optimization**: Validate prediction feature order
  ([#309](https://github.com/skfolio/skfolio/pull/309),
  [`f2358a3`](https://github.com/skfolio/skfolio/commit/f2358a3a8a3b9361b5441d1d5f6b225e74627a8a))


## v1.2.2 (2026-09-13)

### Bug Fixes

- **measures**: Correct semi-variance normalization with NaNs
  ([#285](https://github.com/skfolio/skfolio/pull/285),
  [`77bd86c`](https://github.com/skfolio/skfolio/commit/77bd86cedbca91668dc7f0ce02cc4bdfe3d311c6))


## v1.2.1 (2026-09-13)

### Bug Fixes

- **model-selection**: Raise ValueError for empty CV schedules
  ([#270](https://github.com/skfolio/skfolio/pull/270),
  [`72d1dc5`](https://github.com/skfolio/skfolio/commit/72d1dc55869eca6553f80cead11b68c6ed34e153))


## v1.2.0 (2026-09-13)

### Features

- Add weight drift and backtesting and evaluation user guide
  ([#286](https://github.com/skfolio/skfolio/pull/286),
  [`25294e7`](https://github.com/skfolio/skfolio/commit/25294e7b720c833e9839b568d0fffd992507452f))


## v1.1.0 (2026-09-12)

### Build System

- Keep doctest configuration out of wheels ([#308](https://github.com/skfolio/skfolio/pull/308),
  [`553f7a5`](https://github.com/skfolio/skfolio/commit/553f7a542189c6cabf52b159b0f8d1133afc6b52))

### Chores

- Remove the unreferenced Makefile ([#281](https://github.com/skfolio/skfolio/pull/281),
  [`110c204`](https://github.com/skfolio/skfolio/commit/110c2049e6b0f70aaf0b0d0d7acae998ce42a3a8))

- **deps**: Bump https://github.com/pre-commit/pre-commit-hooks
  ([#289](https://github.com/skfolio/skfolio/pull/289),
  [`b17dd58`](https://github.com/skfolio/skfolio/commit/b17dd586ee2c10363e5b86d61d5a8dcce051264b))

- **lint**: Bring examples under the ruff gate ([#284](https://github.com/skfolio/skfolio/pull/284),
  [`94ea5d5`](https://github.com/skfolio/skfolio/commit/94ea5d584296c71a45bba7139a3d7e50dc38d9c7))

### Continuous Integration

- Run the publishing workflows only on the canonical repository
  ([#294](https://github.com/skfolio/skfolio/pull/294),
  [`5ded7e2`](https://github.com/skfolio/skfolio/commit/5ded7e2cac2afc11ab9265e27dd5bdf3d7112d55))

### Documentation

- Comment the two cycle-breaking deferred imports
  ([#306](https://github.com/skfolio/skfolio/pull/306),
  [`029ae0b`](https://github.com/skfolio/skfolio/commit/029ae0bdaf0021fcce34abc2805365edc3a473c1))

### Features

- **exceptions**: Add a SkfolioError base class
  ([#305](https://github.com/skfolio/skfolio/pull/305),
  [`bfc864c`](https://github.com/skfolio/skfolio/commit/bfc864c2c90cd33e768adbab896c8c23335e25d3))

### Refactoring

- **utils**: Break import-time package cycles ([#279](https://github.com/skfolio/skfolio/pull/279),
  [`085485b`](https://github.com/skfolio/skfolio/commit/085485b0f35576c1b36b4c4253cb7b944fee0c6f))

### Testing

- Make the suite hermetic and scope sklearn config
  ([#291](https://github.com/skfolio/skfolio/pull/291),
  [`bd55f43`](https://github.com/skfolio/skfolio/commit/bd55f43d1505252771fe161ae98b46dc4208242a))

- **docs**: Execute and verify the docstring examples
  ([#283](https://github.com/skfolio/skfolio/pull/283),
  [`b500f88`](https://github.com/skfolio/skfolio/commit/b500f88569e98d3e8d1f40770151b5e1b0cd30bd))

- **prior**: Stabilize entropy pooling tests and update CI to Python 3.14
  ([#290](https://github.com/skfolio/skfolio/pull/290),
  [`0ea53ad`](https://github.com/skfolio/skfolio/commit/0ea53ad2a4b415ba65f2c04da9382a1d5fc27d1a))


## v1.0.6 (2026-09-08)

### Bug Fixes

- **deps**: Correct minimum requirements and simplify development setup and pre-commit
  ([#280](https://github.com/skfolio/skfolio/pull/280),
  [`30a6d9a`](https://github.com/skfolio/skfolio/commit/30a6d9ab1c088852537eb860f1910ae2974d8d3f))

### Additional Release Information

- **deps**: Contributor dependencies have moved from dev/docs extras to uv dependency groups. Use uv
  sync for development (see CONTRIBUTING.md).


## v1.0.5 (2026-09-07)

### Bug Fixes

- **datasets**: Make dataset cache writes atomic
  ([#282](https://github.com/skfolio/skfolio/pull/282),
  [`acc7a8b`](https://github.com/skfolio/skfolio/commit/acc7a8b67effe78aa79d32703c90814e0a8f429f))


## v1.0.4 (2026-08-31)

### Bug Fixes

- **model-selection**: Purge offset training windows
  ([#269](https://github.com/skfolio/skfolio/pull/269),
  [`0b6e333`](https://github.com/skfolio/skfolio/commit/0b6e3337eaae7f0c9c7f5bb10c68a13136da8e2f))


## v1.0.3 (2026-08-31)

### Bug Fixes

- **model-selection**: Reject invalid WalkForward window sizes
  ([#266](https://github.com/skfolio/skfolio/pull/266),
  [`29cac26`](https://github.com/skfolio/skfolio/commit/29cac26a39853b4be96de8dcbf78f52e6d780cbc))

### Continuous Integration

- Bump python-semantic-release (#268) [skip ci]
  ([`a6c8cb5`](https://github.com/skfolio/skfolio/commit/a6c8cb54956c5c3889875d44940e62c30e26983c))


## v1.0.2 (2026-08-30)

### Bug Fixes

- **utils**: Validate each fitness array dimension
  ([#265](https://github.com/skfolio/skfolio/pull/265),
  [`abe685a`](https://github.com/skfolio/skfolio/commit/abe685a450ab50ab2c78dc77c6c9b62ea6be81b9))

### Continuous Integration

- Improve Codecov reliability and increase test coverage
  ([`cb17c82`](https://github.com/skfolio/skfolio/commit/cb17c827366347c35d19e4b4b5b16d26e7fe5553))


## v1.0.1 (2026-08-29)

### Bug Fixes

- **preprocessing**: Isolate asset missingness threshold
  ([#263](https://github.com/skfolio/skfolio/pull/263),
  [`abf72f7`](https://github.com/skfolio/skfolio/commit/abf72f799f36d246fddc65c9f34c26c94adf68ad))

### Documentation

- File v1.0.0 notes under the correct changelog section
  ([`1c892a5`](https://github.com/skfolio/skfolio/commit/1c892a53a27913335f9ef506ccf6453869365abf))

### Testing

- **distribution**: Enable doctest coverage
  ([`69bb9cb`](https://github.com/skfolio/skfolio/commit/69bb9cbdd1f34628ddb9bdad077e6b1336f3b8e3))


## v1.0.0 (2026-08-23)

### Bug Fixes

- Return picklable routed params from _route_params
  ([`47c2f07`](https://github.com/skfolio/skfolio/commit/47c2f07be25d9738d0ed6d8eb10e6669ed46867e))

- **containers**: Support Python 3.11 in AssetPanelView default selector
  ([`df82c3c`](https://github.com/skfolio/skfolio/commit/df82c3c1de1ee856df4009f92231677f60d02694))

### Build System

- **release**: Enable 1.0.0 bump for breaking changes
  ([`6e11523`](https://github.com/skfolio/skfolio/commit/6e11523e8ed03a7e5e1307505388de0a707c6f82))

- **release**: Restore changelog generation on python-semantic-release v10
  ([`340e235`](https://github.com/skfolio/skfolio/commit/340e2355f1e2ae6af6832c59dc8a594189c4d7ea))

### Chores

- **release**: Drop semantic-release keys that match upstream defaults
  ([`fe5e6f2`](https://github.com/skfolio/skfolio/commit/fe5e6f2107c04667d0d032a2a71dd241bdf1ec1e))

### Continuous Integration

- Build docs in fast mode to keep the PR check under 5 minutes
  ([`cbbfbb9`](https://github.com/skfolio/skfolio/commit/cbbfbb985a819ef499e9a7e25c7c41430cee7e34))

### Documentation

- Add documentation on missing data (NaNs)
  ([`d8a53da`](https://github.com/skfolio/skfolio/commit/d8a53dad9c28e3ade933c337c61f4e449229bd7d))

- Add factor model tutorials
  ([`6045669`](https://github.com/skfolio/skfolio/commit/60456694b06e01e2b242b2175dd1f9d5f0fcb293))

- Add migration guide for v1.0.0
  ([`d34f639`](https://github.com/skfolio/skfolio/commit/d34f639edb4bf6cb2c0c0d57740c8120929f6fc4))

- Correct Core Web Vitals extension
  ([`d209789`](https://github.com/skfolio/skfolio/commit/d2097892cb9de3b4b0783c3b09c395f51b1c2223))

- Fix typos
  ([`2762fd5`](https://github.com/skfolio/skfolio/commit/2762fd5266117ccf9c014dbd3a3730b54766ab71))

- Improve documentation
  ([`cc86f21`](https://github.com/skfolio/skfolio/commit/cc86f2150190c385646a4390580c848401676c26))

- Improve documentation
  ([`399b732`](https://github.com/skfolio/skfolio/commit/399b7324fd7023bbfe83c4b8f8c077f6c8c84c58))

- Improve documentation website
  ([`7c2b05d`](https://github.com/skfolio/skfolio/commit/7c2b05d2805f06c5b80f548397d8e97daadfb70a))

- Improve doc website SEO
  ([`18623e7`](https://github.com/skfolio/skfolio/commit/18623e7a5b597ed713b2ac3a6a9eee5502fb1a9b))

- Improve factor model documentation
  ([`fa978e0`](https://github.com/skfolio/skfolio/commit/fa978e0703e7d795fd881de1b66c2058e31e1b12))

- **examples**: Reduce gallery runtime
  ([`e5be8e9`](https://github.com/skfolio/skfolio/commit/e5be8e911ae259504f6afbb20c84082e0a679247))

- **uncertainty-set**: Document generalized norm-ball uncertainty sets
  ([`d699665`](https://github.com/skfolio/skfolio/commit/d6996653250d0856f066fb0f9d8fd3af8d30a6dd))

### Features

- Add 49 Descriptors used in cross-sectional Characteristics Factor Model
  ([`17ed51c`](https://github.com/skfolio/skfolio/commit/17ed51ca29faf84a6824c91f871f78f0dec10f52))

- Add `AssetPanel` container for skfolio cross-sectional workflows
  ([`c5db13c`](https://github.com/skfolio/skfolio/commit/c5db13c09d5cf3ea1f5df55a908886ce9d7d7ba0))

- Add a new optional `factor_model` attribute to `ReturnDistribution`
  ([`77f14df`](https://github.com/skfolio/skfolio/commit/77f14df2800a0358a34b44ebc5643bf1c89dabc5))

- Add alpha estimator using a user-provided ML regressor
  ([`399d3b2`](https://github.com/skfolio/skfolio/commit/399d3b2fa15b760176c8097d1d0edf6f9e5abd0d))

- Add exponentially weighted least-squares Sharpe-optimal alpha estimator
  ([`4825714`](https://github.com/skfolio/skfolio/commit/4825714e6cf5fdd626b38ad16464b43e240a0d11))

- Add factor exposure constraints to convex portfolio optimizations
  ([`fd630a7`](https://github.com/skfolio/skfolio/commit/fd630a7e17adc3e255b4be7491f16bdf7d22a960))

- Add Factor Exposure Transformers
  ([`b255d9a`](https://github.com/skfolio/skfolio/commit/b255d9a2b6c79f94fbb5d9f248d0e30d52d13cb7))

- Add factor model ex-post and ex-ante attributions
  ([`621fff7`](https://github.com/skfolio/skfolio/commit/621fff7ccb1fbad8937487b812c2850f5e723fef))

- Add investable universe and NaNs handling in convex portfolio optimizations
  ([`d7ffea3`](https://github.com/skfolio/skfolio/commit/d7ffea3fc5c2da718a62f851ca2168dae385a18b))

- **prior**: `TimeSeriesFactorModel` now requires `factors` as a keyword argument
  ([`2d2de44`](https://github.com/skfolio/skfolio/commit/2d2de447c97377f87ab1c85340b04c72b1e9c933))

- **prior**: Add CharacteristicsFactorModel
  ([`c990a9d`](https://github.com/skfolio/skfolio/commit/c990a9d1558e983c4a26beb1511cc8a1f47e6680))

- **prior**: Handle NaN in EmpiricalPrior return scenarios
  ([`7b4a7ac`](https://github.com/skfolio/skfolio/commit/7b4a7acfe6a723da8a03b622d2fb3ca4ccf64c7f))

- **uncertainty-set**: Generalize uncertainty sets beyond ellipsoids and add orthogonal uncertainty
  sets estimators
  ([`1f223b7`](https://github.com/skfolio/skfolio/commit/1f223b7fc26c44dc75bfcce4665d13d7c79c1aa1))

### Refactoring

- Remove deprecated alpha parameter from EWMu and EWCovariance
  ([`7f67118`](https://github.com/skfolio/skfolio/commit/7f671181accb91be0ff226c6f0ca5a756f4beb46))

- Remove deprecated expend_train parameter from WalkForward and keep expand_train
  ([`5b2101f`](https://github.com/skfolio/skfolio/commit/5b2101f52ca39b60be35c2cccb60357ca406f3a2))

- Remove deprecated FactorModel alias in favor of TimeSeriesFactorModel
  ([`1ffc002`](https://github.com/skfolio/skfolio/commit/1ffc00252f481af92f7339dfc8d55880368c4408))

### Testing

- Reduce test suite runtime
  ([`4100b17`](https://github.com/skfolio/skfolio/commit/4100b176f45f51909b3c1dab4fb29aa2e7b99868))

### Breaking Changes

- The deprecated `alpha` parameter has been removed from `EWMu` and `EWCovariance`. Use
  `half_life` instead.

- `WalkForward` no longer accepts the deprecated `expend_train` parameter. Use
  `expand_train` instead.

- `FactorModel` has been renamed in favor of `TimeSeriesFactorModel` and no longer
  accepts `residual_variance`. The name `FactorModel` now refers to the fitted factor
  model container on `ReturnDistribution.factor_model`.

- The `cholesky` attribute has been removed from `ReturnDistribution` and replaced by
  the `covariance_sqrt` property.

- `UncertaintySet` is a general norm ball. The fields `k` and `sigma` are replaced by
  `radius`, `geometry` and `norm`.

- `TimeSeriesFactorModel` no longer accepts factor returns as the positional `y`
  argument. Pass them with `factors=...` instead.


## v0.20.2 (2026-08-13)

### Bug Fixes

- **ShrunkMu**: Use Hermitian eigenvalue solver to keep outputs real
  ([#256](https://github.com/skfolio/skfolio/pull/256),
  [`bc4db81`](https://github.com/skfolio/skfolio/commit/bc4db81b321fa9c4b7a0b2206780ea711ca90c60))

### Chores

- Ruff formatting
  ([`aebb0c0`](https://github.com/skfolio/skfolio/commit/aebb0c0bc3a87df075d203c0a8895ad3f1fb92df))

### Continuous Integration

- Bump actions/checkout from 6 to 7 (#245) [skip ci]
  ([`109ed13`](https://github.com/skfolio/skfolio/commit/109ed13fee0125ff9b001b8be33643b17e791578))

- Bump actions/dependency-review-action from 4 to 5 (#238) [skip ci]
  ([`e5fe750`](https://github.com/skfolio/skfolio/commit/e5fe75088aecae1c2833903be03423c622762ed5))

- Bump codecov/codecov-action from 6 to 7 (#243) [skip ci]
  ([`c06db84`](https://github.com/skfolio/skfolio/commit/c06db8406385cf4bce83577d0f0710ee5a27e67e))

### Documentation

- Add dedicated LLM docs via llms.txt and per-page markdown
  ([#239](https://github.com/skfolio/skfolio/pull/239),
  [`45fa9af`](https://github.com/skfolio/skfolio/commit/45fa9af5573c0c9c0d71ad969b80050c6c1deecd))

- Add examples in MeanRisk docstring ([#236](https://github.com/skfolio/skfolio/pull/236),
  [`c174583`](https://github.com/skfolio/skfolio/commit/c17458370cd21ac503c7e95d6b945108cf5f2b24))

- Add examples to convex optimization docstrings
  ([#237](https://github.com/skfolio/skfolio/pull/237),
  [`5c902a5`](https://github.com/skfolio/skfolio/commit/5c902a5c1d7c753d09fba7371c81517d9c9767ce))

- **optimization**: Improve add_constraints docstring (#249) [skip ci]
  ([`8fc9fcb`](https://github.com/skfolio/skfolio/commit/8fc9fcb4a54b50568d0a1ac63aa662e126babdc6))


## v0.20.1 (2026-04-21)

### Bug Fixes

- Improve typing
  ([`3d2f2bc`](https://github.com/skfolio/skfolio/commit/3d2f2bce3db3a3228d75e25e617485dba4352d35))


## v0.20.0 (2026-04-20)

### Continuous Integration

- Bump actions/configure-pages from 5 to 6 (#229) [skip ci]
  ([`9a976af`](https://github.com/skfolio/skfolio/commit/9a976af4df1784d7b43078c7c49ce93e725d4df4))

- Bump actions/upload-pages-artifact from 4 to 5 (#233) [skip ci]
  ([`dfe8568`](https://github.com/skfolio/skfolio/commit/dfe8568eb9348bb950c611d13be0ce91de32d757))

### Features

- Add cross-sectional transformers
  ([`ae50462`](https://github.com/skfolio/skfolio/commit/ae5046294f9e2758c67e730ee25dbd1f62b409e1))


## v0.19.0 (2026-04-16)

### Features

- Add cross-sectional regression estimators
  ([`a0fd1c2`](https://github.com/skfolio/skfolio/commit/a0fd1c225f320e3ace93543232d9973d4d6c3159))

### Testing

- Fix unit tests
  ([`6cb2344`](https://github.com/skfolio/skfolio/commit/6cb2344a1c91939111ecca4e0f0caaf97427178a))

- Fix unit tests on underdetermined systems
  ([`04d30c0`](https://github.com/skfolio/skfolio/commit/04d30c0572c44aacbd96f07b92f2709ca612c401))


## v0.18.0 (2026-04-14)

### Chores

- Documentation improved
  ([`fcfc919`](https://github.com/skfolio/skfolio/commit/fcfc9192d85562235a7ef85854d7dba8db69499f))

### Continuous Integration

- Remove maxfail=1
  ([`4f24aef`](https://github.com/skfolio/skfolio/commit/4f24aefb0fa4bbf84d13f6d30226fe7c8185d8a3))

### Features

- Add covariance forecast evaluation utilities
  ([`634c537`](https://github.com/skfolio/skfolio/commit/634c53761767e2b17cdb8e94644fb4435da878b1))

- Add online learning utilities (online_score, online_predict, OnlineGridSearch and
  OnlineRandomizedSearch)
  ([`ea25dea`](https://github.com/skfolio/skfolio/commit/ea25dea733462d4081ff4118c366173070a18d7e))

- Add partial_fit support for EmpiricalPrior
  ([`3bb8cc7`](https://github.com/skfolio/skfolio/commit/3bb8cc7570a63ea8a5b83c3e83cfab064845c5ba))

- Add partial_fit support for MeanRisk
  ([`c600e26`](https://github.com/skfolio/skfolio/commit/c600e267fb6ae02557e5fbc8a0fb7d80d882a432))

### Testing

- Unit tests
  ([`0097100`](https://github.com/skfolio/skfolio/commit/0097100436acf0283b51fefd0d5d6566bfedd6fe))

- Unit tests
  ([`cc94134`](https://github.com/skfolio/skfolio/commit/cc94134c30e6e22dde6ed8f9aae0a09ff2a09366))

- Unit tests
  ([`8a16067`](https://github.com/skfolio/skfolio/commit/8a16067e948f34290beb4cc5dae342f457bc1296))

- Unit tests
  ([`bbea014`](https://github.com/skfolio/skfolio/commit/bbea0143d5ac724598c215546529319d987641f3))


## v0.17.0 (2026-04-05)

### Chores

- Add .gitattributes
  ([`223a1b6`](https://github.com/skfolio/skfolio/commit/223a1b606d26520d6666b533b9bb084953e35186))

- Improve docstrings
  ([`66c2af8`](https://github.com/skfolio/skfolio/commit/66c2af8701e7f16eb48d424893c98fa19f1f1b00))

### Continuous Integration

- Bump actions/deploy-pages from 4 to 5 (#226) [skip ci]
  ([`1d09142`](https://github.com/skfolio/skfolio/commit/1d09142a0e302b3ba50f15f4ce4f6879053db349))

- Bump codecov/codecov-action from 5 to 6 (#225) [skip ci]
  ([`f0d51a4`](https://github.com/skfolio/skfolio/commit/f0d51a469be4338c48b51bb10f17df49997eced0))

### Features

- **covariance**: Add regime-adjusted EW covariance estimator (RegimeAdjustedEWCovariance)
  ([`00c3eba`](https://github.com/skfolio/skfolio/commit/00c3ebade2585b8868636dce9ef0e236ded5839f))

- **moments**: Add online (partial_fit) and NaN-aware support to EWMu and EWCovariance
  ([`1298177`](https://github.com/skfolio/skfolio/commit/1298177a4e125007b2022aa57c75811028290de0))

- **variance**: Add empirical, EW, and regime-adjusted estimators (EmpiricalVariance, EWVariance,
  RegimeAdjustedEWVariance)
  ([`abe3f14`](https://github.com/skfolio/skfolio/commit/abe3f1449d8dba52c6267ffe0a574f7d8e30fa82))

### Refactoring

- **prior**: Deprecate FactorModel in favor of TimeSeriesFactorModel
  ([`e98cff9`](https://github.com/skfolio/skfolio/commit/e98cff9715268a8c723b99cbdfc08c0eaf8aba3b))


## v0.16.1 (2026-03-24)

### Bug Fixes

- **BaseOptimization**: Remove abstractmethod on __init__
  ([`84c7945`](https://github.com/skfolio/skfolio/commit/84c7945f151bcebd3ca881dcb0d4d721b846ac7d))

### Continuous Integration

- Bump actions/create-github-app-token from 2 to 3 (#222) [skip ci]
  ([`4fee1bb`](https://github.com/skfolio/skfolio/commit/4fee1bb8762668e527d5d85bf3dba66fd34e095e))


## v0.16.0 (2026-03-22)

### Features

- **MultipleRandomizedCV**: Add get_n_splits in MultipleRandomizedCV
  ([`5638dd3`](https://github.com/skfolio/skfolio/commit/5638dd350366c9e07783f3e9538ecd819d1d2f8c))

- **Population**: Add returns_df in Population
  ([`f538a68`](https://github.com/skfolio/skfolio/commit/f538a68004f3a011b832efe76f87592bfdc22674))


## v0.15.7 (2026-03-14)

### Bug Fixes

- BenchmarkTracker with dict-based weight constraints
  ([`802825a`](https://github.com/skfolio/skfolio/commit/802825a1e07451b1efba8626eaf163a9f9621c83))


## v0.15.6 (2026-03-08)

### Bug Fixes

- Add get_n_splits to CombinatorialPurgedCV ([#218](https://github.com/skfolio/skfolio/pull/218),
  [`1e0ab64`](https://github.com/skfolio/skfolio/commit/1e0ab64619d7e506c550b48f931ec1c51f0ab815))

### Continuous Integration

- Bump actions/upload-artifact from 6 to 7 (#217) [skip ci]
  ([`80fd889`](https://github.com/skfolio/skfolio/commit/80fd889bc8b36d974be7bfe7d5821bea246d02c0))


## v0.15.5 (2026-02-10)

### Bug Fixes

- Add max combinations check to CombinatorialPurgedCV to fail fast on impractical configurations
  ([`db2d976`](https://github.com/skfolio/skfolio/commit/db2d97650d49a58eaa4641adf321158853c036ed))

- **datasets**: Simplify dataset caching to use csv.gz directly
  ([`bb9e3ac`](https://github.com/skfolio/skfolio/commit/bb9e3ac4f6f15300bb701a42d9c185a5b372118b))

- **pandas**: Ensure compatibility with pandas >= 3.0
  ([`3d0c25b`](https://github.com/skfolio/skfolio/commit/3d0c25b642e72f761e808439fd11afb1537ad2a6))

### Documentation

- **readme**: Add resources and links
  ([`895a1d5`](https://github.com/skfolio/skfolio/commit/895a1d5102351481a2c1741c4a6a1978be134c3e))


## v0.15.4 (2026-01-29)

### Bug Fixes

- **typing**: Update cvxpy trace type hint for v1.8+
  ([`7851702`](https://github.com/skfolio/skfolio/commit/785170286bcbc80871b3ea7ad9eea1bd35b47737))

- **typing**: Use cvxpy.Expression instead of trace/Trace type hint
  ([`c50e8de`](https://github.com/skfolio/skfolio/commit/c50e8debf0ac291a7f7445f110431b0e72df3087))


## v0.15.3 (2025-12-19)

### Bug Fixes

- Handles NaNs gracefully in Portfolio
  ([`dd1ec2e`](https://github.com/skfolio/skfolio/commit/dd1ec2e5be4254fc20730b0dc12dab5df7fc025d))

### Continuous Integration

- Bump actions/upload-artifact from 5 to 6 (#208) [skip ci]
  ([`5a9e932`](https://github.com/skfolio/skfolio/commit/5a9e932ca0c34323aa459b8d6aaf47c162a9a3da))

- Bump python-semantic-release/python-semantic-release (#209) [skip ci]
  ([`0fd76b1`](https://github.com/skfolio/skfolio/commit/0fd76b1c96461d1dc15dc60681ec4c6430823272))

### Documentation

- Fix typo in prices_to_returns
  ([`37561c4`](https://github.com/skfolio/skfolio/commit/37561c403a854081d5404fa1183a6532353aba1b))

- Improve documentation about weight drift in Portfolio
  ([`97a34d7`](https://github.com/skfolio/skfolio/commit/97a34d7d04d621154f490ea98fde5ea4b24fdb8f))


## v0.15.2 (2025-12-02)

### Bug Fixes

- EntropyPooling now uses prior values from prior_estimator
  ([#203](https://github.com/skfolio/skfolio/pull/203),
  [`09c9813`](https://github.com/skfolio/skfolio/commit/09c9813c503a18a11146e2f22099db250aa128c6))

### Testing

- Mean views with prior_estimator
  ([`0db273d`](https://github.com/skfolio/skfolio/commit/0db273da361b6996327f10b57ca7682edd135a31))


## v0.15.1 (2025-12-02)

### Bug Fixes

- Add `n_eff` in Empirical Uncertainty Set estimators
  ([#205](https://github.com/skfolio/skfolio/pull/205),
  [`8f5fea5`](https://github.com/skfolio/skfolio/commit/8f5fea5e127398f842d7d12a14c2efbebf8dc8b3))

### Chores

- Typo in pyproject [skip ci]
  ([`382293f`](https://github.com/skfolio/skfolio/commit/382293f5043876c1dc8c00af7ad58944e71d5b6a))

### Continuous Integration

- Bump actions/checkout from 5 to 6 (#201) [skip ci]
  ([`4bbba9c`](https://github.com/skfolio/skfolio/commit/4bbba9cb9e141988de1bc83acf967df33901bcc3))

- Bump python-semantic-release/python-semantic-release (#200) [skip ci]
  ([`7028c49`](https://github.com/skfolio/skfolio/commit/7028c492ac4818eb204d20186d06c395af0ad3f3))


## v0.15.0 (2025-11-20)

### Features

- Add tracking error optimization ([#198](https://github.com/skfolio/skfolio/pull/198),
  [`4a1c207`](https://github.com/skfolio/skfolio/commit/4a1c207fd5e040592be68303b5ff3aa55431b24b))


## v0.14.3 (2025-11-12)

### Bug Fixes

- Maximum diversification with negative expected returns
  ([#197](https://github.com/skfolio/skfolio/pull/197),
  [`c2cc1ad`](https://github.com/skfolio/skfolio/commit/c2cc1adb60c759678ed872c943badeddb1977e21))

### Continuous Integration

- Bump actions/checkout from 3 to 5 (#185) [skip ci]
  ([`ff1f912`](https://github.com/skfolio/skfolio/commit/ff1f9129214266e1bb53673f80cde970a05cc3dc))

- Bump actions/create-github-app-token from 1 to 2 (#192) [skip ci]
  ([`5d673e7`](https://github.com/skfolio/skfolio/commit/5d673e73b73c1da4db2c80a43819a20b0d82b899))

- Bump actions/setup-python from 5 to 6 (#189) [skip ci]
  ([`ed63413`](https://github.com/skfolio/skfolio/commit/ed63413b33fbe94527a4c12bd59c10484520a729))

- Bump actions/upload-artifact from 4 to 5 (#190) [skip ci]
  ([`bf0887c`](https://github.com/skfolio/skfolio/commit/bf0887c8a6822983e644279675f70699166d12d0))

- Bump astral-sh/setup-uv from 4 to 7 (#191) [skip ci]
  ([`699ed58`](https://github.com/skfolio/skfolio/commit/699ed58e7b1cf33e8878a8b5f838e6069f26363a))

- Bump codecov-action from 4 to 5 (#186) [skip ci]
  ([`86082c4`](https://github.com/skfolio/skfolio/commit/86082c4cda3f75b09bb27646bb40f7c54a117ac6))


## v0.14.2 (2025-10-21)

### Bug Fixes

- Adds support for one-factor models using EmpiricalCovariance
  ([#188](https://github.com/skfolio/skfolio/pull/188),
  [`fd38213`](https://github.com/skfolio/skfolio/commit/fd3821378d602b78d94f8d5afbc71f4713bd4fe6))


## v0.14.1 (2025-10-14)

### Bug Fixes

- Improved docstrings
  ([`b28846e`](https://github.com/skfolio/skfolio/commit/b28846eb6a6e572db69987f34fceef461baab9ff))


## v0.14.0 (2025-10-09)

### Chores

- Add unit tests for python 3.13
  ([`365e6bd`](https://github.com/skfolio/skfolio/commit/365e6bd8ced3faf5a9b834277795bf34cac1a1d7))

- Increase security checks in ci/cd
  ([`3f141cf`](https://github.com/skfolio/skfolio/commit/3f141cf81503fd886b2de377de7ccd8bac95072f))

- Ruff format
  ([`dc224c7`](https://github.com/skfolio/skfolio/commit/dc224c7ac8aa5b0d744a5d31593020f2d9bcf538))

### Continuous Integration

- Add minimum deps tests in CI workflow
  ([`02b4878`](https://github.com/skfolio/skfolio/commit/02b48787387f83945e8a004a9afe9b354b21e5db))

- Fix CI workflow
  ([`76fe043`](https://github.com/skfolio/skfolio/commit/76fe043149dff615ea9742d4ffe1bcc4b8902068))

- Fix CI workflow
  ([`f2ad1cc`](https://github.com/skfolio/skfolio/commit/f2ad1cc6a18cc535d4f74f19566326506eb59c21))

### Documentation

- Add Enterprise Support to documentation
  ([`344eba2`](https://github.com/skfolio/skfolio/commit/344eba2cfd352697cf40fa9aa6e3c802fe32cb68))

- Add Failure and Fallback tutorial
  ([`45a6354`](https://github.com/skfolio/skfolio/commit/45a6354df4164c9fa285832451b153c0d65597e8))

- Add Skfolio Labs references
  ([`fe314c8`](https://github.com/skfolio/skfolio/commit/fe314c8d39b2607861ff53b87b52292c5251095e))

- Improve code references
  ([`9eb7294`](https://github.com/skfolio/skfolio/commit/9eb7294c56f9bcf3f8e6634a7ca39487cdf0bf3f))

- Simplify pull_request_template.md
  ([`b892f6d`](https://github.com/skfolio/skfolio/commit/b892f6d12ad7b3e4abced12737c6be69f76e0e07))

### Features

- Add fallback mechanism to the optimization classes
  ([`e45450c`](https://github.com/skfolio/skfolio/commit/e45450cdeefa5621a257aebdcff509a76f137448))

- Add NaN support to risk measures
  ([`f0e8305`](https://github.com/skfolio/skfolio/commit/f0e830535777b763885decfafa852a7f4ffa1a63))

- Cross_val_predict now propagates weights between consecutive folds for sequential CV strategies
  (e.g., WalkForward or MultipleRandomizedCV)
  ([`8c0ee99`](https://github.com/skfolio/skfolio/commit/8c0ee99d4df0a3af08636ed1a7fe8191479ed4ed))

- **portfolio**: Add FailedPortfolio for failed optimizations
  ([`dd79cf7`](https://github.com/skfolio/skfolio/commit/dd79cf7308da116b9f5965fbea5453ee62a3716c))


## v0.13.0 (2025-09-08)

### Bug Fixes

- Rebase compounded cumulative returns to start at 1.0
  ([`1ec1fcd`](https://github.com/skfolio/skfolio/commit/1ec1fcd1c21393e4047e1306055de0f5199b8409))

- Simplified Risk Budgeting formulation
  ([`296bb24`](https://github.com/skfolio/skfolio/commit/296bb2400c9d8cdb36d0276d3361254ff98cb900))

### Documentation

- Add note in the Population summary method about interactive table solutions
  ([`8db914a`](https://github.com/skfolio/skfolio/commit/8db914a9ccf15d7c79ebf6d4165215c478cad4f7))

- Docstring of Risk Budgeting improved
  ([`16385fb`](https://github.com/skfolio/skfolio/commit/16385fbe069f7335dc023e736cef14784ec42f7b))

- Schur complementary doc and example improved
  ([`c9ac1c9`](https://github.com/skfolio/skfolio/commit/c9ac1c976bfc4798b6243dba4283c654901dfce5))

- **WalkForward**: Add guidance on purged_size
  ([`03f594b`](https://github.com/skfolio/skfolio/commit/03f594bdc45f6ddc1a5babc6a19a77925650d4f4))

### Features

- Add plot_drawdowns in Portfolio and Population
  ([`c8fea08`](https://github.com/skfolio/skfolio/commit/c8fea08d3122f93f70b1e41dc5affc466aeefa19))

- **Population**: Added measure box plot
  ([`b504854`](https://github.com/skfolio/skfolio/commit/b504854c9670a6f542f1741a5c5a74508ef5e285))

### Breaking Changes

- Users relying on compounded cumulative returns previously starting at 1000.0 will now see outputs
  starting at 1.0. To restore the old behavior, explicitly pass `base=1000.0` to
  get_cumulative_returns().


## v0.12.0 (2025-09-06)

### Documentation

- Add documentation website redirects
  ([`e32d2d2`](https://github.com/skfolio/skfolio/commit/e32d2d22c7e00b1f6ec1174523a104a64511409c))

- Conf.py improved
  ([`b3e9381`](https://github.com/skfolio/skfolio/commit/b3e9381e0bf0faecf27b5b4b45a0951ffe6bcf21))

- Documentation website improved
  ([`e41e2d9`](https://github.com/skfolio/skfolio/commit/e41e2d967fba6f6b4009753b77a2a5992b41628c))

- Improve documentation website
  ([`31ae042`](https://github.com/skfolio/skfolio/commit/31ae042a35e1215829e7f6cadf5839fc348888bd))

- Sitemap
  ([`64c27ec`](https://github.com/skfolio/skfolio/commit/64c27ecd42917f100e6267b912dcad7573e7ba37))

### Features

- Add Schur Complementary Allocation from Peter Cotton
  ([#165](https://github.com/skfolio/skfolio/pull/165),
  [`aad9131`](https://github.com/skfolio/skfolio/commit/aad9131cefa2df79fdc3e2096606924ca797b446))


## v0.11.0 (2025-07-26)

### Documentation

- Add DOI for citations [skip ci]
  ([`8341e50`](https://github.com/skfolio/skfolio/commit/8341e506c60c771a4188b5f414ba6c04d7ad3bbf))

### Features

- Add Multiple Randomized Cross-Validation from Palomar
  ([#162](https://github.com/skfolio/skfolio/pull/162),
  [`b7a10f1`](https://github.com/skfolio/skfolio/commit/b7a10f180e33775e43827cc27d34315b96908fb1))


## v0.10.2 (2025-07-19)

### Bug Fixes

- Fixed `mu` estimation in EmpiricalPrior when `is_log_normal` is True
  ([`6084170`](https://github.com/skfolio/skfolio/commit/60841707c3efdc0830745b876e67a6087eafe9bc))

### Chores

- Added dockerfile and instructions to run jupyterlab inside docker (#157) [skip ci]
  ([`271055f`](https://github.com/skfolio/skfolio/commit/271055f20b81b49fcdc4ae49a53557b1601fc1b9))

### Documentation

- **readme**: Update citations ([#159](https://github.com/skfolio/skfolio/pull/159),
  [`5fb1335`](https://github.com/skfolio/skfolio/commit/5fb1335d8a4d5ed469250847a79d15a8df04a826))


## v0.10.1 (2025-06-17)

### Bug Fixes

- **measures**: Variance with sample_weight
  ([`e7e60cb`](https://github.com/skfolio/skfolio/commit/e7e60cb1c6e1dcb6afe1317221ee31a4870c0d01))

### Chores

- Typo and formatting
  ([`645e6f7`](https://github.com/skfolio/skfolio/commit/645e6f72843560b847eec4810b7f0bd7efaf500f))

- Typo README
  ([`de7113b`](https://github.com/skfolio/skfolio/commit/de7113b433cc524d4f3be0b8dfb7ca2688b9c1db))

- Typo README [skip ci]
  ([`82f029e`](https://github.com/skfolio/skfolio/commit/82f029e64494228604795a1536bccc5e24d57737))

- Typo README [skip ci]
  ([`4a325f1`](https://github.com/skfolio/skfolio/commit/4a325f13f70b56a33d785f5c0aeec3ad25dd9451))

### Documentation

- Fixing examples
  ([`4cfd09d`](https://github.com/skfolio/skfolio/commit/4cfd09d480b09e171a790b5d5f1636de37ff3257))

### Testing

- Entropy_pooling
  ([`c7fadf3`](https://github.com/skfolio/skfolio/commit/c7fadf3227cc45ea867e7f45f7ef8d511a94b0bb))


## v0.10.0 (2025-06-09)

### Features

- Entropy and Opinion Pooling estimators added
  ([`8842395`](https://github.com/skfolio/skfolio/commit/8842395220d3ccd20b1fb12a1d9b1e7b3479ea5d))

### Breaking Changes

- Prior Estimators attribute `prior_model_` has been renamed to `return_distribution_` and
  `PriorModel` to `ReturnDistribution`


## v0.9.1 (2025-05-15)

### Bug Fixes

- Equation perf improvement
  ([`5ed31d2`](https://github.com/skfolio/skfolio/commit/5ed31d2becbef82a57551b74c9c304324ee17e6d))

- Tracking error with max Ratio
  ([`ac91339`](https://github.com/skfolio/skfolio/commit/ac913397deae794d87582b3ff20d2e1ec2ea85fc))

### Chores

- Better error message for max Ratio failure
  ([`98dc598`](https://github.com/skfolio/skfolio/commit/98dc5985cd92c00bf2b10987cd5bef7b2025f42b))

- SelectNonExpiring message typo
  ([`e8c6701`](https://github.com/skfolio/skfolio/commit/e8c670121d09f4ef91bd34a208698b6317be1461))

### Continuous Integration

- Fix pre-commit ruff-format (#136) [skip ci]
  ([`43c38c1`](https://github.com/skfolio/skfolio/commit/43c38c1a572ff60dcef3cdc95969cbfdecc22dc3))

### Documentation

- Fix duplicate in docstring (#138) [skip ci]
  ([`e238bb7`](https://github.com/skfolio/skfolio/commit/e238bb7008bf9ff551c04856b50c823f1a2a8106))


## v0.9.0 (2025-04-05)

### Features

- Add pre-selection transformer DropZeroVariance
  ([#132](https://github.com/skfolio/skfolio/pull/132),
  [`8cdf103`](https://github.com/skfolio/skfolio/commit/8cdf1030bc82c134ab5796218c6ed804e6f80c7a))


## v0.8.1 (2025-03-21)

### Bug Fixes

- **population**: Surface plot compatible with plotly v6.0
  ([`c053625`](https://github.com/skfolio/skfolio/commit/c053625d641eda1deee480aafd8d10cd0e6b3c56))


## v0.8.0 (2025-03-21)

### Build System

- Change dependencies from cvxpy to cvxpy-base + clarabel (#127) [skip ci]
  ([`cd5d209`](https://github.com/skfolio/skfolio/commit/cd5d209aa6c5af65607d0243a2fc89993c7f81c6))

### Chores

- Ruff pydocstyle (#120) [skip ci]
  ([`3e373de`](https://github.com/skfolio/skfolio/commit/3e373de41bf7e5d7ba9e36f901ac56fb33ebdb5e))

- Spdx licence identifier (#119) [skip ci]
  ([`36ebe3a`](https://github.com/skfolio/skfolio/commit/36ebe3a2abfe03da53e7a7461a413f0baf91f675))

- **readme**: Update features [skip ci]
  ([`09af264`](https://github.com/skfolio/skfolio/commit/09af26457c2a669eae5e19a88d2c8b58df795ccd))

### Features

- Bivariate Copula estimators ([#118](https://github.com/skfolio/skfolio/pull/118),
  [`432a6d5`](https://github.com/skfolio/skfolio/commit/432a6d5548d6d4b0802d82e0d725a1ee3f4b26c2))

- Stress Test and Factor Stress Test ([#118](https://github.com/skfolio/skfolio/pull/118),
  [`432a6d5`](https://github.com/skfolio/skfolio/commit/432a6d5548d6d4b0802d82e0d725a1ee3f4b26c2))

- Synthetic Data estimator ([#118](https://github.com/skfolio/skfolio/pull/118),
  [`432a6d5`](https://github.com/skfolio/skfolio/commit/432a6d5548d6d4b0802d82e0d725a1ee3f4b26c2))

- Synthetic Data with Vine Copula ([#118](https://github.com/skfolio/skfolio/pull/118),
  [`432a6d5`](https://github.com/skfolio/skfolio/commit/432a6d5548d6d4b0802d82e0d725a1ee3f4b26c2))

- Univariates estimators ([#118](https://github.com/skfolio/skfolio/pull/118),
  [`432a6d5`](https://github.com/skfolio/skfolio/commit/432a6d5548d6d4b0802d82e0d725a1ee3f4b26c2))

- Vine Copula estimator ([#118](https://github.com/skfolio/skfolio/pull/118),
  [`432a6d5`](https://github.com/skfolio/skfolio/commit/432a6d5548d6d4b0802d82e0d725a1ee3f4b26c2))

### Breaking Changes

- If you relied on solver "SCS" explicitly, you will need to install it independently or use the
  default "CLARABEL"


## v0.7.0 (2025-01-01)

### Continuous Integration

- Sphinx build with uv ([#110](https://github.com/skfolio/skfolio/pull/110),
  [`b77584e`](https://github.com/skfolio/skfolio/commit/b77584e31125bd57800a54dd70256a499dcf5dcc))

- **workflow**: Use uv ([#107](https://github.com/skfolio/skfolio/pull/107),
  [`3218cfa`](https://github.com/skfolio/skfolio/commit/3218cfa5abf7d6179b02620a0295847f3ce8a79f))

### Features

- Support upcoming scikit-learn 1.7 ([#112](https://github.com/skfolio/skfolio/pull/112),
  [`b15cdb4`](https://github.com/skfolio/skfolio/commit/b15cdb4db16fe7bb83c2bc32017b46e09ee724b0))


## v0.6.0 (2024-11-19)

### Features

- **mean-risk**: Cardinality and Threshold constraints
  ([#102](https://github.com/skfolio/skfolio/pull/102),
  [`a4d8db5`](https://github.com/skfolio/skfolio/commit/a4d8db536b2656806dbf526f9f501badda04bd76))


## v0.5.2 (2024-11-17)

### Bug Fixes

- **datasets**: Use CORS proxy to load remote datasets from browser (JupyterLite)
  ([#101](https://github.com/skfolio/skfolio/pull/101),
  [`c7dc97e`](https://github.com/skfolio/skfolio/commit/c7dc97e63d6c00a576481f841f8aea65cce5e614))

### Chores

- **docs**: Pin `kaleido` version to fix `sphinx-build` (#97) [skip-ci]
  ([`3a7184e`](https://github.com/skfolio/skfolio/commit/3a7184e8e87947235e0d7d9b0b624bc5dae364ab))

### Continuous Integration

- Integrate JupyterLite into documentation site ([#98](https://github.com/skfolio/skfolio/pull/98),
  [`c1d5bc0`](https://github.com/skfolio/skfolio/commit/c1d5bc013ed3a42da42d6e2e7b7ff20416edd1e3))

- Specify `environment` in docs flow ([#99](https://github.com/skfolio/skfolio/pull/99),
  [`1efe4c8`](https://github.com/skfolio/skfolio/commit/1efe4c82e0901a15395686b762bee62950ffb42c))

### Documentation

- Sync dep versions between readme and pyproject (#100) [skip ci]
  ([`dc5671f`](https://github.com/skfolio/skfolio/commit/dc5671f3e9da3595136d5e3f88028fa8e19b0d3a))


## v0.5.1 (2024-11-09)

### Bug Fixes

- **risk-budgeting**: Weight constraint validation fixed
  ([`21da12a`](https://github.com/skfolio/skfolio/commit/21da12a27b9578f9de5cb1b74c4fd009b40efffa))

### Chores

- **numpy**: Fix numpy DeprecationWarning
  ([`28a36ed`](https://github.com/skfolio/skfolio/commit/28a36edaec6cbca2ae15b67dcb0ad8dff7255bf1))


## v0.5.0 (2024-11-04)

### Features

- **pre-selection**: Handle Incomplete Datasets, Inception, Expiry, Default, Delistings
  ([#94](https://github.com/skfolio/skfolio/pull/94),
  [`2bebfd2`](https://github.com/skfolio/skfolio/commit/2bebfd2d65d13501ae01741b47f3aaa322e12981))


## v0.4.3 (2024-10-24)

### Bug Fixes

- **herc**: HERC weight constraint bug fixed using minimum relative weight deviation
  ([`5d24fc3`](https://github.com/skfolio/skfolio/commit/5d24fc386dca61df39f98487c51dc914ee933a1c))

### Chores

- **readme**: Typo [skip ci]
  ([`d53a15b`](https://github.com/skfolio/skfolio/commit/d53a15bfbcd9da7f435a96876a259a2cd812315f))


## v0.4.2 (2024-10-06)

### Bug Fixes

- **optimization**: `linear_constraints` now supports equality strings
  ([`7a738f3`](https://github.com/skfolio/skfolio/commit/7a738f32eb8282b53f408cee59438ececed362ea))


## v0.4.1 (2024-09-22)

### Bug Fixes

- **combinatorial**: Added default type for compatibility with numpy 2.0.0
  ([`ae45598`](https://github.com/skfolio/skfolio/commit/ae455985f95130a152890f5601a68257852c6ca8))

- **pyproject**: Removing "numpy<2.0.0" following last cvxpy release
  ([`ba08925`](https://github.com/skfolio/skfolio/commit/ba089257801b4a3508b4fc52ab7163f700d9e8d6))

### Chores

- **examples**: Example for custom pre-selection with Volumes
  ([`3448281`](https://github.com/skfolio/skfolio/commit/34482817e591b4aa9406dde6510c3188b72c899c))


## v0.4.0 (2024-09-15)

### Bug Fixes

- **docs**: Typo in datasets docstring [skip ci]
  ([`c796630`](https://github.com/skfolio/skfolio/commit/c79663009291fb58bfd3101c8f2952608ad1ffb5))

- **docs**: Typo in measure docstring [skip ci]
  ([`17fd458`](https://github.com/skfolio/skfolio/commit/17fd458314fd72111dfe3d20d4d0344c0dcc9f54))

- **population**: Names and tags arguments
  ([`a020c28`](https://github.com/skfolio/skfolio/commit/a020c281745570ee814093108f37b5c790932d8c))

- **portfolio**: `plot_contribution` changed to stacked bars
  ([`cd6e7c0`](https://github.com/skfolio/skfolio/commit/cd6e7c0fddf5df807b80a271a4bdb992fa97563b))

- **pyproject**: Keeping major to 0.x.x after a breaking change
  ([`9b29180`](https://github.com/skfolio/skfolio/commit/9b291803c136331ce90e03aafac30781f850880a))

- **test**: Portfolio contribution
  ([`56947eb`](https://github.com/skfolio/skfolio/commit/56947ebcbe06c2a3fc2ad0f03ef2382196945681))

- **workflow**: Python-semantic-release version updated
  ([`f397565`](https://github.com/skfolio/skfolio/commit/f397565e56295438828872ab58943ab56ee11269))

### Chores

- **docstring**: WalkForward example
  ([`0745b6a`](https://github.com/skfolio/skfolio/commit/0745b6aef6fd220281a1d17e2d4515740ad3fe1d))

### Features

- **population**: `contribution` and `plot_contribution` added
  ([`128f619`](https://github.com/skfolio/skfolio/commit/128f619960494f827fb2205e1a9d5cca383092d8))

- **population**: Rolling_measure and plot_rolling_measure added at the Population level
  ([`c75d34d`](https://github.com/skfolio/skfolio/commit/c75d34db68a2f3e849b0d9d2a3e97c40025cde98))

- **portfolio**: `contribution` and `plot_contribution` implemented for MultiPeriodPortfolio
  ([`0996fac`](https://github.com/skfolio/skfolio/commit/0996face5d75674ea2aed3fb5c274740b91b800e))

- **portfolio**: `weights_per_observation` added
  ([`d0d3b33`](https://github.com/skfolio/skfolio/commit/d0d3b33f5ca3e27e45ac525c788ead119c83e92c))

- **walk-forward**: Possibility to split based on datetime periods and offsets
  ([`af386be`](https://github.com/skfolio/skfolio/commit/af386be84c9bc510d0ea2d9dc6d4cb9196cef5a4))

- **walk-forward**: Possibility to split based on datetime periods and pandas offsets
  ([`f782275`](https://github.com/skfolio/skfolio/commit/f782275a9179d9c16e607033efe45090c37cbe07))


## v0.3.1 (2024-07-01)

### Bug Fixes

- **covariance**: ImpliedCovariance param renamed to prior_covariance_estimator
  ([`1677bb4`](https://github.com/skfolio/skfolio/commit/1677bb41b135c6a0143e670ea5ba65ef04c76db1))


## v0.3.0 (2024-06-30)

### Bug Fixes

- **covariance**: Argument `nearest` is now defaulted to True for improved usability and emits a
  warning when cov is not PD ([#64](https://github.com/skfolio/skfolio/pull/64),
  [`a682f47`](https://github.com/skfolio/skfolio/commit/a682f47afb6367958acfc42875d4a2cad661ad05))

- **doc**: Typo in example filename (#62) [skip ci]
  ([`139ba0e`](https://github.com/skfolio/skfolio/commit/139ba0ea7f3cb0ffd9972bae1a7af0007500484e))

- **population**: Ensure plot index is sorted ([#64](https://github.com/skfolio/skfolio/pull/64),
  [`a682f47`](https://github.com/skfolio/skfolio/commit/a682f47afb6367958acfc42875d4a2cad661ad05))

### Features

- **covariance**: ImpliedCovariance added ([#64](https://github.com/skfolio/skfolio/pull/64),
  [`a682f47`](https://github.com/skfolio/skfolio/commit/a682f47afb6367958acfc42875d4a2cad661ad05))

- **datasets**: SP500 3 months ATM implied volatility dataset added
  ([#64](https://github.com/skfolio/skfolio/pull/64),
  [`a682f47`](https://github.com/skfolio/skfolio/commit/a682f47afb6367958acfc42875d4a2cad661ad05))

- **metadata-routing**: Metadata routing ([#64](https://github.com/skfolio/skfolio/pull/64),
  [`a682f47`](https://github.com/skfolio/skfolio/commit/a682f47afb6367958acfc42875d4a2cad661ad05))


## v0.2.3 (2024-06-20)

### Bug Fixes

- **pyproject**: Impose numpy < 2.0.0 until CVXPY is fully compatible with the new release
  ([`e02c172`](https://github.com/skfolio/skfolio/commit/e02c172877a5ce3899bf526522601c1b1a9588dd))


## v0.2.2 (2024-06-04)

### Bug Fixes

- **cluster**: Compute_optimal_n_cluster now handles less then 8 assets
  ([`d9ed4a4`](https://github.com/skfolio/skfolio/commit/d9ed4a4a4cbb096a45d8f09089c9d72c481edd45))

- **plotly**: Remove fix of create_dendrogram following new plotly release
  ([`2e712c8`](https://github.com/skfolio/skfolio/commit/2e712c8647f943b33958ec2fb3accbdb97542102))

- **plotly**: Remove global pandas plot backend setting
  ([`4ff07c3`](https://github.com/skfolio/skfolio/commit/4ff07c37692c83388cd1a45175e661a51726ddbd))

- **pre-processing**: Drop_interceptions_nan param added to prices_to_returns
  ([#57](https://github.com/skfolio/skfolio/pull/57),
  [`ba74842`](https://github.com/skfolio/skfolio/commit/ba7484263ad315d38601250d2e8d1dae5269149c))

- **pre-processing**: Param drop_inceptions_nan
  ([`75d8013`](https://github.com/skfolio/skfolio/commit/75d8013952e86fb96666e1f6f7436edceb05cde6))


## v0.2.1 (2024-05-22)

### Bug Fixes

- **prior**: Factor model updated with y propagation
  ([`8cbc5cc`](https://github.com/skfolio/skfolio/commit/8cbc5ccee48e60750b8d529168e3cf5c46b40043))

- **prior**: In BlackLitterman, y propagation was missing for embedded models
  ([`cc4adc1`](https://github.com/skfolio/skfolio/commit/cc4adc14a9a76ee1e449839ef490674c19ba34a6))

- **test**: Nested Black & Litterman tests added
  ([`1188b2c`](https://github.com/skfolio/skfolio/commit/1188b2ca98b905931d7e70230afe9e5df6c64593))

### Chores

- **doc**: Example link typo in user guide
  ([`d722814`](https://github.com/skfolio/skfolio/commit/d7228142fc993a3821c8db479519222570016f98))

- **docs**: Black & Litterman Factor model updated with deeply nested models
  ([`a5b038b`](https://github.com/skfolio/skfolio/commit/a5b038b58241740a658bf6c2213c5c5c5beca87c))

- **readme**: BL views updated
  ([`b849570`](https://github.com/skfolio/skfolio/commit/b849570a84ad9b755289087dd6d4022a7e79661e))


## v0.2.0 (2024-05-19)

### Bug Fixes

- **optimization**: Risk_free_rate added to the default portfolio_params
  ([#50](https://github.com/skfolio/skfolio/pull/50),
  [`92666a8`](https://github.com/skfolio/skfolio/commit/92666a80cba07e74d68358563a8c4ce4bc86bd38))

- **population**: Relax Population items to all inheritance of BasePortfolio
  ([#50](https://github.com/skfolio/skfolio/pull/50),
  [`92666a8`](https://github.com/skfolio/skfolio/commit/92666a80cba07e74d68358563a8c4ce4bc86bd38))

### Chores

- **readme**: Fix badge links and underscores in README.rst file [skip ci]
  ([`e4c4b65`](https://github.com/skfolio/skfolio/commit/e4c4b65470f38f416a496e6a445de3ee5da4e886))

- **readme**: Fix badge links and underscores in README.rst file [skip ci]
  ([`1a17e2a`](https://github.com/skfolio/skfolio/commit/1a17e2a773ec2a9f9ff9ec1a4f6bf87012a3c710))

- **typing**: Replaced `any` by the `Any` type ([#47](https://github.com/skfolio/skfolio/pull/47),
  [`d82c144`](https://github.com/skfolio/skfolio/commit/d82c14490289335cb178d1bf6727d1441b18e136))

### Features

- **combinatorial**: Optimal_folds_number function for CombinatorialPurgedCV
  ([#53](https://github.com/skfolio/skfolio/pull/53),
  [`ae83967`](https://github.com/skfolio/skfolio/commit/ae83967580c2ba1b1e25ba767659a75c5a97971e))


## v0.1.3 (2024-03-13)

### Bug Fixes

- **datasets**: Move datasets to another repo (skfolio-datasets)
  ([`4b31e7d`](https://github.com/skfolio/skfolio/commit/4b31e7d5186052f63ab3f8df3bfcfdecde85edc6))

- **ruff**: File reformatting to pass ruff format
  ([`f7a34b5`](https://github.com/skfolio/skfolio/commit/f7a34b536fe2769f7281cd0c14d7899d45972b92))

### Chores

- **docs**: Bibtex entry corrected [skip ci]
  ([`1b0c881`](https://github.com/skfolio/skfolio/commit/1b0c8811fe1d7f2dc6aef31bf82e9694a59617b5))

- **docs**: Contributing.md ruff cmd [skip ci]
  ([`4982e27`](https://github.com/skfolio/skfolio/commit/4982e274c9bce4813e3ef1e2f10dd6a299876324))

- **formatter**: Dropped black formatter. ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

- **formatter**: Replaced black formatter by ruff formatter
  ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

- **ruff**: Fix line_length discrepancy. ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

- **ruff**: Ignored redudant rules. ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

- **ruff**: Removed duplicated rule. ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

- **ruff**: Updated ruff's pyproject conf
  ([`4e68a8b`](https://github.com/skfolio/skfolio/commit/4e68a8b21f631dd392a0231a2343ebbac0dc03ea))

### Code Style

- One shot ruff formatting. ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

### Continuous Integration

- **tests**: Added a format step to the tests job.
  ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))

### Refactoring

- **src**: Fix UP032. ([#37](https://github.com/skfolio/skfolio/pull/37),
  [`3ee55f4`](https://github.com/skfolio/skfolio/commit/3ee55f4829c16402136844ecbe01ac26425ce3e5))


## v0.1.2 (2024-02-05)

### Bug Fixes

- **portfolio**: Add effective number of assets
  ([`f4dbc5f`](https://github.com/skfolio/skfolio/commit/f4dbc5f6c904a14d6244a7c389cadfc28ba344ea))

### Chores

- **docs**: CONTRIBUTING.md improved [skip ci]
  ([`8955fed`](https://github.com/skfolio/skfolio/commit/8955fedc2a293066922c5e40029080a59d852e81))

- **docs**: Pip install in contributing.md [skip ci]
  ([`51a91b6`](https://github.com/skfolio/skfolio/commit/51a91b6a70bf28f4207e0333e44ad48f36a822a0))

- **docs**: Removed all-contributors [skip ci]
  ([`3b4dcf1`](https://github.com/skfolio/skfolio/commit/3b4dcf10f54b0d6df49b85d5b3931457a724a395))

- **docs**: Typo in example [skip ci]
  ([`6e7cb36`](https://github.com/skfolio/skfolio/commit/6e7cb3613323eefef68865c62db3e5d19c70fc4e))


## v0.1.1 (2024-01-28)

### Bug Fixes

- **optimization**: Left_inequality and right_inequality converted to numpy array
  ([`18073ad`](https://github.com/skfolio/skfolio/commit/18073adeba18a455a4cdd163c84e9833432dc890))


## v0.1.0 (2024-01-25)

### Bug Fixes

- **portfolio**: Len method removed and number of assets fixed
  ([`16205d5`](https://github.com/skfolio/skfolio/commit/16205d5f96eeff841a517c0f1716ae1603090f5f))

### Chores

- **docs**: Readme badge and logo improved [skip ci]
  ([`9c5238d`](https://github.com/skfolio/skfolio/commit/9c5238da0d0895be979a746ec3ea571e84cda0dd))

### Features

- **measure**: Effective number of assets [skip ci]
  ([`62692ef`](https://github.com/skfolio/skfolio/commit/62692ef757d90f52b984e859ec69a38c0151d9d7))


## v0.0.11 (2024-01-22)

### Bug Fixes

- **docs**: Ignore FutureWarnings in sphinx gallery examples
  ([`46db794`](https://github.com/skfolio/skfolio/commit/46db794937b29bb2ae59cb0a0d26281fabcbe7b7))

- **measure**: Default trading days in a year amended from 255 to 252
  ([`796ed1e`](https://github.com/skfolio/skfolio/commit/796ed1edb2717cac2473bc9c6bb28a2aeff6234a))

- **plotly**: Dendrogram fixes added
  ([`374154e`](https://github.com/skfolio/skfolio/commit/374154e156b199c8328e2aa06ab5d9685a0c6472))

- **plotly**: Fix ruff in _dendrogram.py
  ([`0c2c59e`](https://github.com/skfolio/skfolio/commit/0c2c59eeb70ad1709f64579933959f3166a3de28))

- **returns**: Pandas concat replaced by join
  ([`35f87b0`](https://github.com/skfolio/skfolio/commit/35f87b05ad2479925fe2123d6fdd9c83666e47c0))

- **typos**: Fix typos
  ([`e1e202a`](https://github.com/skfolio/skfolio/commit/e1e202a7d16210dd0d8c333887e1ef3e8499fa6e))

### Chores

- **docs**: Add author
  ([`c2fdd82`](https://github.com/skfolio/skfolio/commit/c2fdd820f47ba62cf79a9581241ebb682180cc89))

- **docs**: Add derivative work credits
  ([`c2fdd82`](https://github.com/skfolio/skfolio/commit/c2fdd820f47ba62cf79a9581241ebb682180cc89))

- **docs**: Add more derivative work credits
  ([`c2fdd82`](https://github.com/skfolio/skfolio/commit/c2fdd820f47ba62cf79a9581241ebb682180cc89))

- **docs**: Codecov badge [skip ci]
  ([`b369e87`](https://github.com/skfolio/skfolio/commit/b369e8770265762abdfa7a5798ce4b2c40e308d8))

- **docs**: Fix typo [skip ci]
  ([`e1e202a`](https://github.com/skfolio/skfolio/commit/e1e202a7d16210dd0d8c333887e1ef3e8499fa6e))

- **readme**: Download badge [skip ci]
  ([`6dc7957`](https://github.com/skfolio/skfolio/commit/6dc79570a1583e6d148260a2efa7ae7ea95c4b1b))

### Documentation

- Add @rriski as a contributor
  ([`e1e202a`](https://github.com/skfolio/skfolio/commit/e1e202a7d16210dd0d8c333887e1ef3e8499fa6e))


## v0.0.10 (2024-01-17)

### Bug Fixes

- Detoning typo ([#10](https://github.com/skfolio/skfolio/pull/10),
  [`60cd559`](https://github.com/skfolio/skfolio/commit/60cd559594ef92ee053f6a432cbf280f60bddde2))

- **population**: Lint noqa A003 not used [skip ci]
  ([`651a729`](https://github.com/skfolio/skfolio/commit/651a72947dbd2d22cedd0199131e4bd88eda92f5))

### Chores

- **docs**: Contributing [skip ci]
  ([`a1e79d3`](https://github.com/skfolio/skfolio/commit/a1e79d3cf732467dcd078cd414b466b889a2b1c5))

- **readme**: Ruff and website badges [skip ci]
  ([`73e7c0e`](https://github.com/skfolio/skfolio/commit/73e7c0ec1365c85d25cb6977dda75cadb78d4fb9))


## v0.0.9 (2024-01-04)

### Bug Fixes

- **docs**: Jupyterlite replaced by binder
  ([`5b4cde3`](https://github.com/skfolio/skfolio/commit/5b4cde35c2c0e6b786582e2e944cda026ef497d4))

### Chores

- **docs**: Readme updated [skip ci]
  ([`6272852`](https://github.com/skfolio/skfolio/commit/6272852ac77ad7fdfd3069e80f0bd2cd2de79c6b))


## v0.0.8 (2024-01-03)

### Bug Fixes

- **docs**: Docs and examples updated
  ([`0f5575e`](https://github.com/skfolio/skfolio/commit/0f5575e34dd0118e7e5f87fdaf10842a1cb803c5))

- **tests**: Random weights removed [skip ci]
  ([`6fa39fd`](https://github.com/skfolio/skfolio/commit/6fa39fdaefa4e1bc00def519420565fe758137a4))

- **tests**: Test_portfolio_clear_cache fixed
  ([`f72562b`](https://github.com/skfolio/skfolio/commit/f72562b7cffb9bdc8f111e40815ff47b10a2e905))

### Chores

- **docs**: Code of conduct and security [skip ci]
  ([`06a5755`](https://github.com/skfolio/skfolio/commit/06a57558f43dbfcc69aa14d6643bf3137ed0a427))

- **docs**: Contributing updated with branch name convention [skip ci]
  ([`b678be7`](https://github.com/skfolio/skfolio/commit/b678be7101859d7a1d0983bc0eb7fbf40bb5bc7c))

- **docs**: Improved the docs [skip ci]
  ([`d05b661`](https://github.com/skfolio/skfolio/commit/d05b661d22890fedf557469a639105115caf1898))

- **docs**: Readme update [skip ci]
  ([`23f5d5c`](https://github.com/skfolio/skfolio/commit/23f5d5cbc00609854f87cda4166e6c6848fad675))

- **docs**: Readme update [skip ci]
  ([`de262c5`](https://github.com/skfolio/skfolio/commit/de262c562f651b49089cb576b5346a1f3a5ae13f))

- **docs**: Readme update [skip ci]
  ([`9623272`](https://github.com/skfolio/skfolio/commit/9623272632e339dd0c377720569bffe478601606))

- **docs**: Readme update [skip ci]
  ([`40d8bef`](https://github.com/skfolio/skfolio/commit/40d8bef7dd6d7e1e1a5a2e72fe12b72e3b20885c))

- **docs**: Typo in docs [skip ci]
  ([`e8aed66`](https://github.com/skfolio/skfolio/commit/e8aed66849d952df89d48b03cac992f351181083))


## v0.0.7 (2023-12-27)

### Bug Fixes

- **docs**: New domain and SEO
  ([`912b086`](https://github.com/skfolio/skfolio/commit/912b08624406a1e73141fabfae9dd2f62a74c1b3))

- **workflow**: [skip ci] workflow dependency success condition
  ([`c5a115e`](https://github.com/skfolio/skfolio/commit/c5a115e02e4fb3d7aa26243c49f5d104667ce194))

### Chores

- **docs**: Sitemap [skip ci]
  ([`011e043`](https://github.com/skfolio/skfolio/commit/011e043b56859034388706e6253ca4e224503f76))


## v0.0.6 (2023-12-21)

### Bug Fixes

- **docs**: Doc theme and sidebar
  ([`2402e3a`](https://github.com/skfolio/skfolio/commit/2402e3afc79931fceec05ab20a9eb0bac83f584e))


## v0.0.5 (2023-12-20)

### Bug Fixes

- **docs**: Docs seo
  ([`136c7d1`](https://github.com/skfolio/skfolio/commit/136c7d1aadad698aef0137a7379e188bfae26dab))


## v0.0.4 (2023-12-20)

### Bug Fixes

- **docs**: Readme
  ([`1f5e86f`](https://github.com/skfolio/skfolio/commit/1f5e86f4b7d84aff58891633d8d879810b9093f8))

- **workflow**: Test semantic release app
  ([`73612c2`](https://github.com/skfolio/skfolio/commit/73612c2c63226b6c47a6800e05f41d7b2e5ce139))

- **workflow**: Test semantic release app
  ([`4b5cf7f`](https://github.com/skfolio/skfolio/commit/4b5cf7fd66626a23148c6823bc840bfe376b1ebb))

- **workflow**: Test semantic release app
  ([`fb2fd87`](https://github.com/skfolio/skfolio/commit/fb2fd87ccdf44c8adaca47ed2774a1154ede9e68))

- **workflow**: Test semantic release app
  ([`cc5a2a9`](https://github.com/skfolio/skfolio/commit/cc5a2a9e56003756eb06218bb216addf01d01fc5))

- **workflow**: Test semantic release app
  ([`709283f`](https://github.com/skfolio/skfolio/commit/709283f7ae64f5fab12a881704d51cfa0d4bf7c2))


## v0.0.3 (2023-12-18)

### Bug Fixes

- **workflow**: Release to pypi
  ([`4e7f722`](https://github.com/skfolio/skfolio/commit/4e7f722f0736de0a9e747979a1a86975da90d943))

### Chores

- **docs**: Docs workflow run
  ([`49d6069`](https://github.com/skfolio/skfolio/commit/49d60690f418d357b482507af7df4304ecf49386))

- **workflow**: Template, contributors
  ([`c6fe6ed`](https://github.com/skfolio/skfolio/commit/c6fe6ed4ed2672cdcccfcab3f4f11f7ef37d5baf))


## v0.0.2 (2023-12-18)

### Bug Fixes

- **convex**: Solver changed from ECOS/ECS to CLARABEL
  ([`1f05907`](https://github.com/skfolio/skfolio/commit/1f05907a25ef1e880eecd75d921cf7e382d7f6f6))

- **dataset**: Download dataset from github
  ([`2f0ff50`](https://github.com/skfolio/skfolio/commit/2f0ff50f8715dd3598ca4ccb7138659957967aeb))

- **tests**: Linux dataset path PermissionError
  ([`82017fe`](https://github.com/skfolio/skfolio/commit/82017fef7d6e7b17f5f2316ea7567d6483441f41))

### Chores

- **docs**: Docs workflow
  ([`edfeb41`](https://github.com/skfolio/skfolio/commit/edfeb417adb2d09ec38ed123a4f2fc5eaf2cbfcc))

- **docs**: Docs workflow on push
  ([`6d9eb09`](https://github.com/skfolio/skfolio/commit/6d9eb0981a77e2863df477fc1011185a87655ad6))

- **workflow**: Coverage report
  ([`f52ee96`](https://github.com/skfolio/skfolio/commit/f52ee968a5c67bfbd366945fe2376b8e9c6a7c5b))


## v0.0.1 (2023-12-17)

- Initial Release
