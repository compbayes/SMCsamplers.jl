```@docs
FFBS!
FFBSx!
FFBS_unscented!
FFBS_SLR!
SigmaPointAverage
CenterPoint
FFBS_laplace!
FFBS_montecarlo!
```

## Bounding the IPLF iterations

`FFBS_SLR!` (and `kalmanfilter_update_IPLF`) iterates at each time step: it linearizes the
measurement model by statistical linear regression (SLR) over sigma points spread by the
current approximation of the filtering posterior, does a Kalman update, and repeats with the
new approximation. This works well when one update moves the state a moderate distance. It
can break down when the data call for a large move, for example after a jump in the state, a
vague prior, or a large state noise covariance, and when the state enters the conditional
mean through a strongly nonlinear function such as `exp`:

- the sigma points spread far into regions where the conditional moments are huge or nearly
  zero, so the regression is dominated by a few points;
- one Kalman step can then jump far past the posterior mode, to a point where the moments
  explode, the residual covariance collapses, and the next update fails.

A failure is counted in `nFailure` and the draw is skipped. Two optional functions bound
the iterations:

- `slrcov(param, Ω, t)` returns the covariance used for the sigma points and the regression
  in place of the current approximation Ω. It bounds how far the sigma points spread. The
  Kalman update itself still uses Ω.
- `boundstep(param, d, Ω̄, t)` gets the step `d` from the current mean to the updated mean,
  and the predicted covariance Ω̄ at time t (fixed during the iterations). It returns the
  step to take instead. It bounds how far the mean moves in one iteration. The updated
  covariance is not changed.

Both are called in every iteration, so they should be cheap. `slrcov` must return a positive
definite matrix. `boundstep` should return a vector of the same length as `d`, preferably
`λ * d` with 0 < λ ≤ 1, so that the direction of the step is kept and a short step (λ = 1)
is left alone. The iterations still stop when two successive approximations are close, so
a bounded update can take more iterations; increase `maxIter` if the bound is tight. Both
default to `nothing`, the unbounded IPLF.

### Example: a jump in a Poisson regression

Five Poisson counts per time step, with log mean xₜ₁ + xₜ₂ zₜᵢ, and an intercept that
jumps from 0 to 4 at t = 51:

```julia
using SMCsamplers, LinearAlgebra, Distributions, Random
Random.seed!(1)
T, nunits, n = 100, 5, 2
z = randn(T, nunits)
β = [[t ≤ 50 ? 0.0 : 4.0, 0.5] for t in 1:T]
Y = [rand.(Poisson.(exp.(β[t][1] .+ β[t][2] * z[t, :]))) * 1.0 for t in 1:T]
function condmoments(param, x, t)   # the mean and covariance of yₜ given xₜ = x
    λ = exp.(x[1] .+ x[2] * z[t, :])
    return λ, Diagonal(λ)
end
A = Matrix(1.0I, n, n)
Σₙ = 0.25 * Matrix(1.0I, n, n)
μ₀, Σ₀ = zeros(n), Matrix(1.0I, n, n)
Draws = zeros(T + 1, n)
nfailure = Ref(0)
FFBS_SLR!(Draws, zeros(T), Y, A, 0.0, condmoments, nothing, Σₙ, μ₀, Σ₀, 10;
    nFailure = nfailure)
nfailure[]   # 1: the unbounded IPLF fails at t = 51
```

**A generic bound**, which needs no knowledge of the model: let the sigma points have
standard deviation at most c in every coordinate, and let the mean move at most c predicted
standard deviations (in Mahalanobis distance) per iteration:

```julia
c = 1.0
spread_sd(param, Ω, t) = Ω * min(1, c^2 / maximum(diag(Ω)))
step_sd(param, d, Ω̄, t) = d * min(1, c / sqrt(dot(d, Ω̄ \ d)))
FFBS_SLR!(Draws, zeros(T), Y, A, 0.0, condmoments, nothing, Σₙ, μ₀, Σ₀, 10;
    nFailure = nfailure, slrcov = spread_sd, boundstep = step_sd)
```

Measure the step with the predicted covariance Ω̄, not the current approximation: the
current approximation shrinks after the first update, and a bound in its units then allows
only tiny steps, so the iterations need many more rounds (or stop at `maxIter` far from the
fixed point).

**A bound on the linear predictors**, when the state enters the mean through linear
predictors ηₜᵢ = xₜᵀ wₜᵢ (here wₜᵢ = (1, zₜᵢ)): bound each predictor's standard deviation over
the sigma points and its change per iteration. The scale is then that of the nonlinearity:
with a log link, a change of 1 in η multiplies the mean by e.

```julia
W(t) = [ones(nunits) z[t, :]]          # row i is wₜᵢ
spread_eta(param, Ω, t) = Ω * min(1, 1 / maximum(diag(W(t) * Ω * W(t)')))
step_eta(param, d, Ω̄, t) = d * min(1, 1 / maximum(abs, W(t) * d))
FFBS_SLR!(Draws, zeros(T), Y, A, 0.0, condmoments, nothing, Σₙ, μ₀, Σ₀, 10;
    nFailure = nfailure, slrcov = spread_eta, boundstep = step_eta)
```

Both bounded versions run without failures in this example. The bound on the linear
predictors is the one to prefer when the model has them, since its unit does not depend on
how the state is parametrized. With several parameters, each with its own predictor (for
example a mean and a dispersion), a bound per predictor that rescales only that parameter's
block of the step works better than one common factor for the whole step; one common
factor lets the parameter that moves most hold back the others.

Shrinking the spread towards zero turns the SLR into a Taylor linearization at the current
mean, and the bounded IPLF into an iterated extended Kalman filter with a step bound.
