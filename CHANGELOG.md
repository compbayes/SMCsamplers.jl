# Changelog

## [1.7.3] - 2026-12-29
### Changed
- `PGASsimulate!` draws the ancestor of the reference particle and the final trajectory with
  `rand(Categorical(w))`. The distribution of the draws is unchanged, but the draws for a
  given seed can differ from 1.7.2.
- `[compat]` has an entry for `Utils` (1.4.0).

## [1.7.2] - 2026-12-26
### Fixed
- `PGASsimulate!` no longer fails (`nFailure` incremented and the reference path returned)
  when the particles with non-negligible weight are all far from the reference path, or when
  the weights accumulated between resampling steps underflow. The weights are now kept on the
  log scale until they are normalized, also in the ancestor sampling, where a reference
  particle whose weight underflows can still be drawn as its own ancestor.

## [1.7.1] - 2026-12-19
### Fixed
- `FFBS_laplace!` with scaling, `FFBS_SLR!` (with and without scaling) and `FFBS_montecarlo!`
  no longer throw when the backward draw at T fails (a filtered covariance that is not
  numerically positive definite, e.g. with full scaling matrices and innovation variances
  that differ by many orders of magnitude): as in `FFBS_laplace!` without scaling, `nFailure[]`
  is incremented and `Draws` is left unchanged.
### Changed
- `nFailure` also counts the backward draws at t < T that fail and are replaced by the draw
  at t + 1 (before, these replacements were silent). `BackwardSampling!` takes a keyword
  `nFailure`.
- Documentation: the `CenterPoint` docstring cites Skoglund, Gustafsson and Hendeby (2019)
  for the center-point measurement prediction.

## [1.7.0] - 2026-12-09
### Added
- `FFBS_SLR!` and `kalmanfilter_update_IPLF` take a keyword `outerexpectation`: how the
  outer expectation over the state in the laws of iterated expectation and variance is
  computed for E(yₜ) and E[Cov(yₜ | xₜ)]. `SigmaPointAverage()` (default) is the standard
  IPLF, the weighted average over the sigma points. `CenterPoint()` evaluates both at the
  current mean (the center sigma point); the slope is still the sigma-point regression, so
  the linearized model passes through (μ, E(yₜ | xₜ = μ)) and each iteration is like a
  Gauss–Newton step with a sigma-point slope.

## [1.6.0] - 2026-12-09
### Changed
- `FFBS_SLR!` and `kalmanfilter_update_IPLF` take one function `condMoments(param, x, t)`
  returning the conditional mean and covariance of yₜ as a tuple (mean, cov), in place of
  the two functions `condMean, condCov`. Each sigma point then needs one call, so work the
  mean and covariance share (e.g. the per-unit moments of a regression model) is done
  once.
### Deprecated
- The two-function form `condMean, condCov` still works, with a deprecation warning, and
  will be removed in 2.0.

## [1.5.0] - 2026-12-08
### Added
- `kalmanfilter_update_IPLF` and both `FFBS_SLR!` methods take two optional functions that
  bound the IPLF iterations (default `nothing`, the unbounded IPLF as before):
  - `slrcov(param, Ω, t)`: the sigma points and the linear regression use the covariance it
    returns in place of the current posterior covariance Ω, e.g. Ω with a bounded spread.
    The Kalman update itself is unchanged.
  - `boundstep(param, d, Ω̄, t)`: the step d from the current mean to the updated mean is
    replaced by the step it returns, e.g. d shortened so that no linear predictor moves too
    far, or to at most c standard deviations of the predicted covariance Ω̄. The updated
    covariance is unchanged.
- Documentation: a section "Bounding the IPLF iterations" on the FFBS page, on when the
  bounds are needed and how to write them, with a generic bound and a bound on linear
  predictors.

## [1.4.0] - 2026-12-06
### Fixed
- `PGASsimulate!` gave a slightly wrong conditional distribution: in time steps without
  resampling (ESS above N/2) it still drew a new ancestor for the reference particle, but
  kept the reference particle's own weight. Ancestor sampling is now done only in the
  resampling steps; without resampling every particle, the reference included, keeps its
  own ancestor and weight (as in AdvancedPS.jl). The bias was small, too small to see when
  comparing posterior plots, but clear in an exact test on a local level model. The bug
  only acted in steps without resampling, so it had no effect when every step resampled.
### Changed
- With a reference path, `PGASsimulate!` resamples only the N−1 free particles, from the
  weights of all N particles, and the reference particle's ancestor comes from ancestor
  sampling (as in AdvancedPS.jl). Before, N indices were resampled and the last one was
  overwritten, which for systematic resampling dropped the top stratum. (This alone does
  not make systematic resampling exact; see below.)
- `PGASsimulate!` and `PGASsampler` take a keyword `ess_threshold` (a fraction of N):
  resampling, and with it ancestor sampling, is done when the ESS is at most
  `ess_threshold`⋅N. **The default is now 1.0, resampling at every step** (before: a fixed
  0.5), as AdvancedPS.jl's PGAS does. With 0.5 the reference path changes its ancestry only
  in the resampling steps, which can make the chain mix much more slowly.
- `PGASsampler` uses `multinomial` resampling by default (before: `systematic`).
  Systematic resampling is not exact in the conditional particle filter (Chopin and Singh,
  2015, *Bernoulli* 21(3)); with resampling at every step it gave a clear bias in the local
  level test (|z| ≈ 9 with 10 particles). It remains available. The Poisson example now
  uses `multinomial`.
- **Breaking for custom resamplers:** the resampler is now called as `resampler(w, n)` and
  must return `n` ancestor indices. `systematic(w, n = length(w))` and
  `multinomial(w, n = length(w))` take the number of draws.
### Added
- Docstrings for `systematic` and `multinomial`, and tests of both
- Tests of `PGASsimulate!` against the exact smoothing distribution of a local level model
  (Kalman filter and RTS smoother)

## [1.3.4] - 2026-12-05
### Changed
- The Laplace filter (`laplace_kalmanfilter_update`, `FFBS_laplace!`) no longer prints
  "nIter to mode is larger than 10" whenever the mode search needs more than 10
  iterations (the 10 was hard-coded, independent of `max_iter`). Instead it warns when the
  mode search has not converged after `max_iter` iterations.

## [1.3.1] - 2026-10-22
### Added
- `FFBS_laplace!` and `laplace_kalmanfilter_update` take an optional user-supplied
  Fisher information `fisherinfo(θ, x, t)`, which replaces the observed information
  in the mode search and in the covariance at the mode
- Time-varying Poisson regression example (`examples/PoissonTvReg`)
### Changed
- The Laplace approximation passes its own ForwardDiff gradient and Hessian to Optim,
  which makes `FFBS_laplace!` about 16% faster on the Poisson example. Results are unchanged.

## [1.3.0] - 2026-10-19
### Removed
- `NewtonRaphson` (unused) and the old hand-rolled Newton mode finder
### Changed
- Fixed and completed the docstrings for the samplers and filter updates
- Docs now include the IPLF and Monte Carlo filter update docstrings
- Example manifests are no longer tracked, and the docs precompile the examples sequentially
- Codecov patch check disabled

## [1.2.0] - 2026-03-28
### Added
- Try-catch to make the FFBS sampler based on IPLF more robust
- Added a Monte Carlo version of the Gaussian approximation filters
- Created the CHANGELOG.md (this file)
- Added a .JuliaFormatter.toml for formatting the code.


## [1.1.4] - 2026-03-19
### Added
- Try-catch to make FFBS with laplace more robust
### Changed
- Refactored so the all FFBS samplers are mutating on the draws on container
- Changed the Backward sampling function to allocate less

[1.3.1]: https://github.com/compbayes/SMCsamplers.jl/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/compbayes/SMCsamplers.jl/compare/v1.2.7...v1.3.0
[1.2.0]: https://github.com/compbayes/SMCsamplers.jl/compare/v1.1.4...1.2.0
[1.1.4]: https://github.com/compbayes/SMCsamplers.jl/compare/v1.1.3...v1.1.4