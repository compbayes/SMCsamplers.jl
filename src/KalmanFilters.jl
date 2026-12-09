""" 
    kalmanfilter_update(μ, Ω, u, y, A, B, C, Σₑ, Σₙ) 

A single Kalman filter update at time t of the state space model: 

yₜ = Cxₜ + εₜ,           εₜ ~ N(0,Σₑ)         Measurement equation
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

where
xₜ is the n-dim state
uₜ is the m-dim control
yₜ is the k-dim observed data. 

Reference: Thrun, Burgard and Fox (2006). Probabilistic Robotics, Algorithm Kalman_filter in Table 3.

"""
function kalmanfilter_update(μ, Ω, u, y, A, B, C, Σₑ, Σₙ)

    # Prior propagation step - moving state forward without new measurement
    μ̄ = A * μ .+ B * u
    Ω̄ = A * Ω * A' + Σₙ

    # Measurement update - updating the N(μ̄, Ω̄) prior with the new data point
    K = Ω̄ * C' / (C * Ω̄ * C' .+ Σₑ) # Kalman Gain
    μ = μ̄ + K * (y .- C * μ̄)
    Ω = (I - K * C) * Ω̄
    return μ, Ω, μ̄, Ω̄

end

""" 
    kalmanfilter_update_extended(μ, Ω, u, y, A, B, C, ∂C, Cargs, Σₑ, Σₙ) 

A single extended Kalman filter update at time t of the state space model: 

yₜ = C(xₜ) + εₜ,         εₜ ~ N(0,Σₑ)         Measurement equation
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

where C(xₜ) is a non-linear measurement function

xₜ is the n-dim state
uₜ is the m-dim control
yₜ is the k-dim observed data. 

Reference: Thrun, Burgard and Fox (2006). Probabilistic Robotics, Algorithm Kalman_filter in Table 3.

"""
function kalmanfilter_update_extended(μ, Ω, u, y, A, B, C::Function, ∂C::Function, Cargs, Σₑ, Σₙ)

    # Prior propagation step
    μ̄ = A * μ + B * u
    Ω̄ = A * Ω * A' + Σₙ
    C̄ = ∂C(μ̄[:], Cargs) # y_t = C(θ_t) + ε_t

    # Measurement update
    K = Ω̄ * C̄' / (C̄ * Ω̄ * C̄' .+ Σₑ)
    μ = μ̄ + K * (y .- C(μ̄[:], Cargs))
    Ω = (I - K * C̄) * Ω̄

    return μ, Ω, μ̄, Ω̄

end


""" 
    kalmanfilter_update_extended_iter(μ, Ω, u, y, A, B, C, ∂C, Cargs, Σₑ, Σₙ, maxIter = 1, tol = 1e-2)

A single iterated extended Kalman filter update at time t of the state space model: 

yₜ = C(xₜ) + εₜ,         εₜ ~ N(0,Σₑ)         Measurement equation
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

where C(xₜ) is a non-linear measurement function

xₜ is the n-dim state
uₜ is the m-dim control
yₜ is the k-dim observed data. 

The linearization point is iterated at most `maxIter` times or until the change in the
mean is below `tol`.

Reference: Thrun, Burgard and Fox (2006). Probabilistic Robotics, Algorithm Kalman_filter in Table 3.

"""
function kalmanfilter_update_extended_iter(μ, Ω, u, y, A, B,
    C::Function, ∂C::Function, Cargs, Σₑ, Σₙ, maxIter=1, tol=1e-2)

    # Prior propagation step
    μ̄ = A * μ + B * u
    Ω̄ = A * Ω * A' + Σₙ

    # Measurement update
    μ_old = deepcopy(μ̄)             # overwritten later
    μ = deepcopy(μ̄) .+ 2 * tol        # overwritten later
    i = 0
    while norm(μ .- μ_old) > tol && (i < maxIter)
        μ_old .= μ
        i += 1
        C̄ = ∂C(μ[:], Cargs) # y_t = C(θ_t) + ε_t
        K = Ω̄ * C̄' / (C̄ * Ω̄ * C̄' .+ Σₑ)
        μ = μ̄ + K * (y .- C(μ[:], Cargs) - C̄ * (μ̄ - μ))
    end
    #println("Extended Kalman filter converged after $i iterations") 
    if i > 1 # Recompute the gradient and Kalman gain to update the covariance matrix
        C̄ = ∂C(μ[:], Cargs) # y_t = C(θ_t) + ε_t
        K = Ω̄ * C̄' / (C̄ * Ω̄ * C̄' .+ Σₑ)
    end
    Ω = (I - K * C̄) * Ω̄

    return μ, Ω, μ̄, Ω̄

end


""" 
    kalmanfilter_update_extended_iter_line(μ, Ω, u, y, A, B, C, ∂C, Cargs, Σₑ, Σₙ, maxIter = 1, tol = 1e-2)

A single iterated extended Kalman filter update at time t of the state space model: 

yₜ = C(xₜ) + εₜ,         εₜ ~ N(0,Σₑ)         Measurement equation
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

where C(xₜ) is a non-linear measurement function

xₜ is the n-dim state
uₜ is the m-dim control
yₜ is the k-dim observed data. 

The mean is found by iterating Gauss-Newton steps with a backtracking line search, at most
`maxIter` times or until the change in the mean is below `tol`.

Reference: Thrun, Burgard and Fox (2006). Probabilistic Robotics, Algorithm Kalman_filter in Table 3.

"""
function kalmanfilter_update_extended_iter_line(μ, Ω, u, y, A, B,
    C::Function, ∂C::Function, Cargs, Σₑ, Σₙ, maxIter=1, tol=1e-2)

    # Prior propagation step
    μ̄ = A * μ + B * u
    Ω̄ = A * Ω * A' + Σₙ

    # Line search functions
    invΩ̄ = inv(Ω̄)
    invΣₑ = inv(Σₑ)
    V(μ) = (y - C(μ, Cargs))' * invΣₑ * (y - C(μ, Cargs)) + (μ - μ̄)' * invΩ̄ * (μ - μ̄)
    Vprime(μ) = ForwardDiff.gradient(V, μ)
    ϕ(α) = V(μ .+ α .* s) # line search function
    dϕ = α -> ForwardDiff.derivative(ϕ, α)
    ϕdϕ(α) = ϕ(α), dϕ(α)  # LineSearches.jl wants this tuple
    linesearch = BackTracking(order=3)

    # Measurement update
    Vval = V(μ̄)
    s = similar(μ̄) # search direction

    μ = μ̄ # initial value
    μ_old = deepcopy(μ) .+ 2 * tol             # overwritten later
    i = 0
    while norm(μ .- μ_old) > tol && (i < maxIter)
        i += 1
        #println("Iteration $i, norm: $(norm(μ .- μ_old))")
        μ_old .= μ

        C̄ = ∂C(μ_old[:], Cargs)
        K = Ω̄ * C̄' / (C̄ * Ω̄ * C̄' .+ Σₑ)

        # line search
        s = μ̄ - μ_old + K * (y .- C(μ_old[:], Cargs) - C̄ * (μ̄ - μ_old)) # search direction
        α = 1.0 # initial step size

        Vval = V(μ)
        dϕval = s ⋅ Vprime(μ)
        α, Vval = linesearch(ϕ, dϕ, ϕdϕ, α, Vval, dϕval)
        #println("Line search step size: $α, objective function value: $Vval")

        # Update 
        μ = μ_old + α * s

    end
    #println("Extended Kalman filter converged after $i iterations") 
    # Recompute the gradient and Kalman gain to update the covariance matrix
    C̄ = ∂C(μ[:], Cargs) # y_t = C(θ_t) + ε_t
    K = Ω̄ * C̄' / (C̄ * Ω̄ * C̄' .+ Σₑ)
    Ω = (I - K * C̄) * Ω̄

    return μ, Ω, μ̄, Ω̄

end


""" 
    kalmanfilter_update_unscented(μ, Ω, u, y, A, B, C, Cargs, Σₑ, Σₙ, γ, ωₘ, ωₛ)

A single unscented Kalman filter update at time t of the state space model: 

yₜ = C(xₜ) + εₜ,         εₜ ~ N(0,Σₑ)         Measurement equation
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

where C(xₜ) is a non-linear measurement function

xₜ is the n-dim state
uₜ is the m-dim control
yₜ is the k-dim observed data. 

Reference: Thrun, Burgard and Fox (2006). Probabilistic Robotics, Algorithm Kalman_filter in Table 3.4

"""
function kalmanfilter_update_unscented(μ, Ω, u, y, A, B, C::Function, Cargs, Σₑ, Σₙ,
    γ, ωₘ, ωₛ)

    # Prediction step - moving state forward without new measurement
    μ̄ = A * μ + B * u
    Ω̄ = A * Ω * A' + Σₙ

    L̄ = cholesky(Ω̄).L # FIXME: This can be time-consuming, compute more efficiently?

    # Measurement update - updating the N(μ̄, Ω̄) prior with the new data point
    X̄ = [μ̄ (μ̄ .+ γ * L̄) (μ̄ .- γ * L̄)] # n×(2n+1) matrix with sigma points approx N(μ̄, Ω̄)
    x̂ = sum(X̄ .* ωₘ', dims=2)
    Ȳ = mapslices(x -> C(x, Cargs), X̄, dims=1) # Apply the C() function to each column
    ŷ = sum(Ȳ .* ωₘ', dims=2)
    S = sum((ωₛ' .* (Ȳ .- ŷ)) * (Ȳ .- ŷ)', dims=2) .+ Σₑ
    Ω̄xy = sum((ωₛ' .* (X̄ .- μ̄)) * (Ȳ .- ŷ)', dims=2)
    K = Ω̄xy / S
    μ = μ̄ + K * (y .- ŷ)
    Ω = Hermitian(Ω̄ - K * S * K')

    return μ, Ω, μ̄, Ω̄

end


"""
    SigmaPointAverage()

The outer expectation over the state in the IPLF moments, E(yₜ) = E[E(yₜ | xₜ)] and
E[Cov(yₜ | xₜ)], is the weighted average over the sigma points: the standard iterated
posterior linearization, where the linearization is fitted over the current posterior
approximation. The default of `outerexpectation` in [`kalmanfilter_update_IPLF`](@ref) and
[`FFBS_SLR!`](@ref).
"""
struct SigmaPointAverage end

"""
    CenterPoint()

The outer expectation over the state in the IPLF moments, E(yₜ) = E[E(yₜ | xₜ)] and
E[Cov(yₜ | xₜ)], is evaluated at the center sigma point, the current mean μ:
E(yₜ | xₜ = μ) and Cov(yₜ | xₜ = μ). The slope of the linearization is still the
regression over the sigma points, so the linearized model passes through (μ, E(yₜ | xₜ = μ))
and its residual covariance is the mean squared error of the linearization around that
point. Each iteration is then like a Gauss–Newton step with a sigma-point slope, and the
iterations move towards (approximately) the posterior mode.

The center-point measurement prediction is proposed for the iterated unscented Kalman
filter by Skoglund, Gustafsson and Hendeby (2019), eq. (13b), where it corresponds to the
cost function (y − h(x))ᵀR⁻¹(y − h(x)) + (x̂ − x)ᵀP⁻¹(x̂ − x) of the current state rather
than of the expected measurement. They have additive noise with a fixed covariance R;
evaluating the conditional covariance Cov(yₜ | xₜ) at the center point as well extends
this to measurement models where it depends on the state.

Reference: Martin A. Skoglund, Fredrik Gustafsson and Gustaf Hendeby (2019). On iterative
unscented Kalman filter using optimization. 22nd International Conference on Information
Fusion (FUSION).
"""
struct CenterPoint end

# The outer expectations of the conditional mean and covariance; the first sigma point is μ
outermoments(::SigmaPointAverage, μₖ, Pcond, ωₘ) = (sum(ωₘ .* μₖ), sum(ωₘ .* Pcond))
outermoments(::CenterPoint, μₖ, Pcond, ωₘ) = (μₖ[1], Pcond[1])

""" 
    kalmanfilter_update_IPLF(μ, Ω, u, y, A, B, condMoments, param, Σₙ, t,
        maxIter, γ, ωₘ, ωₛ; slrcov = nothing, boundstep = nothing,
        outerexpectation = SigmaPointAverage())

A single iterated posterior linearization filter (IPLF) update at time t of the state
space model:

yₜ ~ p(yₜ | xₜ)                               Measurement model
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

where

xₜ is the n-dim state
uₜ is the m-dim control
yₜ is the k-dim observed data.
`condMoments(param, x, t)` returns the conditional mean and covariance of yₜ given xₜ = x,
as a tuple (mean, cov). They are computed together since they often share work.

The older form with two functions, `condMean, condCov` in place of `condMoments`, is
deprecated and will be removed in version 2.0.

The measurement model is linearized by statistical linear regression with respect to the
current posterior approximation, using sigma points with spread γ and mean and covariance
weights ωₘ and ωₛ. This is iterated at most `maxIter` times, stopping early when the
KL divergence between successive approximations is below 1e-3.

Two optional functions bound the iterations:
- `slrcov(param, Ω, t)`: the sigma points and the linear regression use the covariance it
  returns in place of the current posterior covariance Ω, e.g. Ω with a bounded spread.
  The Kalman update itself is unchanged.
- `boundstep(param, d, Ω̄, t)`: the step d from the current mean to the updated mean is
  replaced by the step it returns, e.g. d shortened so that no linear predictor moves too
  far, or so that it is at most c standard deviations of the predicted covariance Ω̄. The
  updated covariance is unchanged.
When and how to use them, with examples: the section "Bounding the IPLF iterations" in the
FFBS page of the documentation.

`outerexpectation` chooses how the outer expectation over xₜ in the laws of iterated
expectation and variance, E(yₜ) = E[E(yₜ | xₜ)] and Cov(yₜ) = E[Cov(yₜ | xₜ)] +
Cov[E(yₜ | xₜ)], is computed for E(yₜ) and E[Cov(yₜ | xₜ)]: `SigmaPointAverage()` (the
standard IPLF) or `CenterPoint()` (at the current mean, the center sigma point), see
[`SigmaPointAverage`](@ref) and [`CenterPoint`](@ref).

Returns the filtered mean and covariance, and the predicted mean and covariance.

Reference: Simo Sarkka and Lennart Svensson (2023). Bayesian Filtering and Smoothing. Second Edition. Cambridge University Press.
"""
function kalmanfilter_update_IPLF(μ, Ω, u, y, A, B, condMoments, param, Σₙ, t,
    maxIter, γ, ωₘ, ωₛ; slrcov = nothing, boundstep = nothing,
    outerexpectation = SigmaPointAverage())

    ### Prior propagation
    μ̄ = A * μ .+ B * u
    Ω̄ = A * Ω * A' + Σₙ

    μ = deepcopy(μ̄)
    Ω = deepcopy(Ω̄)

    ### Measurement update
    for i in 1:maxIter

        P = isnothing(slrcov) ? Ω : slrcov(param, Ω, t)   # covariance of the sigma points
        L̄ = cholesky(Hermitian(P)).L

        ## Generate sigma points centered at the current mean μ
        χ = [μ μ .+ (L̄ * γ) μ .- (L̄ * γ)] # n×(2n+1) matrix with sigma points; N(μ, P)

        ## Propagate the sigma points through the conditional moments
        moments = [condMoments(param, χ[:, j], t) for j in 1:size(χ, 2)]
        μₖ = first.(moments)      # conditional means
        Pcond = last.(moments)    # conditional covariances

        ## Compute the required moments:
        μₖ⁺, R̄ = outermoments(outerexpectation, μₖ, Pcond, ωₘ) # E(yₜ) and E[Cov(yₜ|xₜ)]
        Δμ = reduce(hcat, [v .- μₖ⁺ for v in μₖ])'
        Pₖˣʸ = (χ .- μ) * Diagonal(ωₛ) * Δμ # cross-covariance between xₜ and yₜ
        Pₖʸ = R̄ +                                                  # E[Cov(y|x)]
              sum(ωₛ .* [(v .- μₖ⁺) * (v .- μₖ⁺)' for v in μₖ])    # Cov(E[y|x])

        ## Linearization of measurement model using Equations (10.14).
        # yₜ ≈ Aₖ * xₜ + bₖ + eₖ, where eₖ ~ N(0, Ωₖ)

        Aₖ =  Pₖˣʸ' / P
        bₖ = μₖ⁺ .- Aₖ * μ
        Ωₖ = Pₖʸ .- Aₖ * P * Aₖ'

        ## Perform the Kalman update using the linearized model
        μₖⁱ = Aₖ * μ̄ + bₖ
        Sₖ = Aₖ * Ω̄ * Aₖ' + Ωₖ
        Kₖ = try
            Ω̄ * Aₖ' / Sₖ
        catch
            error("Kalman gain computation failed at iteration $i")
        end

        μ_updated = μ̄ + Kₖ * (y .- μₖⁱ)
        if !isnothing(boundstep)   # shorten the step from the current mean
            μ_updated = μ .+ boundstep(param, μ_updated .- μ, Ω̄, t)
        end
        Ω_updated = Ω̄ - Kₖ * Sₖ * Kₖ'

        distance = KLD(μ, Ω, μ_updated, Ω_updated)

        if distance < 1e-3
            μ = μ_updated
            Ω = Ω_updated
            #println("Converged at iteration $i")
            break
        end

        μ = μ_updated
        Ω = Ω_updated
    end

    return μ, Ω, μ̄, Ω̄

end

# Deprecated: separate functions for the conditional mean and covariance
function kalmanfilter_update_IPLF(μ, Ω, u, y, A, B, condMean, condCov, param, Σₙ, t,
    maxIter, γ, ωₘ, ωₛ; kwargs...)
    Base.depwarn("kalmanfilter_update_IPLF with `condMean, condCov` is deprecated; pass " *
        "one function `condMoments(param, x, t)` returning (mean, cov)",
        :kalmanfilter_update_IPLF)
    condMoments(param, x, t) = (condMean(param, x, t), condCov(param, x, t))
    return kalmanfilter_update_IPLF(μ, Ω, u, y, A, B, condMoments, param, Σₙ, t,
        maxIter, γ, ωₘ, ωₛ; kwargs...)
end



""" 
    laplace_kalmanfilter_update(μ, Ω, u, y, A, B, observation, param, Σₙ, t,
        μ_init = nothing, max_iter = 100, fisherinfo = nothing)

A single filter update at time t where the measurement update is a Laplace approximation
of the filtering posterior in the state space model:

yₜ ~ p(yₜ | xₜ)                               Measurement model
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

`observation(param, x, t)` returns the distribution of yₜ given xₜ = x. The mode search
starts at `μ_init`, or at the predicted mean if `μ_init` is nothing, and runs at most
`max_iter` iterations. A warning is issued if it has not converged after `max_iter`
iterations.

By default the observed information (negative Hessian of the log posterior) is used both
in the Newton trust-region iterations and for the covariance at the mode. If
`fisherinfo(param, x, t)` is given, it should return the n×n Fisher information of yₜ with
respect to xₜ = x, and the expected information `fisherinfo(param, x, t) + inv(Ω̄)` is used
in place of the observed information in both the iterations and the covariance, where Ω̄
is the predicted covariance.

Returns the filtered mean and covariance, and the predicted mean and covariance.
"""
function laplace_kalmanfilter_update(μ, Ω, u, y, A, B, observation, param, Σₙ, t,
    μ_init=nothing, max_iter=100, fisherinfo=nothing)

    # Prior propagation step - moving state forward without new measurement
    μ̄ = A * μ .+ B * u
    Ω̄ = Hermitian(A * Ω * A' + Σₙ)

    if isnothing(μ_init)
        μ_init = μ̄
    end

    # Measurement update - updating the N(μ̄, Ω̄) prior with the new data point
    μ, Ω = try
        filt_logpost(x) = logpdf(observation(param, x, t), y) +
                          logpdf(MvNormal(μ̄[:], Ω̄), x)
        if isnothing(fisherinfo)
            laplace_approximation(filt_logpost, μ_init, 1.0, max_iter)
        else
            Ω̄inv = inv(Ω̄)
            expected_info(x) = fisherinfo(param, x, t) + Ω̄inv
            laplace_approximation(filt_logpost, μ_init, 1.0, max_iter, expected_info)
        end
    catch
        error("Laplace approximation failed at time $t")
    end

    return μ, Ω, μ̄, Ω̄
end

# If `information` is given, `information(x)` replaces the negative Hessian of
# `logposterior` in the Newton trust-region iterations and in the covariance at the mode.
function laplace_approximation(logposterior, initial_guess, cov_scale=1.0, max_iter=100,
    information=nothing)

    # Find mode (MAP estimate). Gradient and Hessian are passed explicitly, which avoids
    # Optim preparing its own automatic differentiation in every call.
    neglogpost(x) = -logposterior(x)
    grad!(G, x) = ForwardDiff.gradient!(G, neglogpost, x)
    hess! = isnothing(information) ? (H, x) -> ForwardDiff.hessian!(H, neglogpost, x) :
            (H, x) -> (H .= information(x))
    objective = TwiceDifferentiable(neglogpost, grad!, hess!, float.(initial_guess))
    optres = optimize(objective, initial_guess, NewtonTrustRegion(),
        Optim.Options(f_abstol=1e-6, iterations=max_iter))
    θ_mode = Optim.minimizer(optres)
    # Optim may also stop before the limit because the step no longer changes x (at the
    # mode, with converged() false), so check the limit, not only converged()
    if Optim.iteration_limit_reached(optres) && !Optim.converged(optres)
        @warn "Laplace approximation: the mode search did not converge in $max_iter " *
              "iterations; the approximation is centered at the last iterate"
    end

    # Compute Hessian (or expected information) at mode
    if isnothing(information)
        Σ = -inv(ForwardDiff.hessian(logposterior, θ_mode))  # Covariance matrix
    else
        Σ = inv(Symmetric(Matrix(information(θ_mode))))
    end

    # Adjust covariance if needed (sometimes too narrow/wide)
    Σ *= cov_scale^2

    # Return results
    return θ_mode, Σ

end


"""
    kalmanfilter_update_montecarlo(μ, Ω, u, y, A, B, observation, param, Σₙ, t, nMC)

A single Monte Carlo Gaussian filter update at time t of the state space model:

yₜ ~ p(yₜ | xₜ)                               Measurement model
xₜ = Axₜ₋₁+ Buₜ + ηₜ,    ηₜ ~ N(0,Σₙ)         State equation

`observation(param, x, t)` returns the distribution of yₜ given xₜ = x. `nMC` states are
drawn from the predictive distribution N(μ̄, Ω̄) and one observation is simulated for each.
The Kalman update then uses the Monte Carlo estimates of the mean and covariance of yₜ
and of the cross-covariance between xₜ and yₜ.

Returns the filtered mean and covariance, and the predicted mean and covariance.
"""
function kalmanfilter_update_montecarlo(μ, Ω, u, y, A, B, observation, param, Σₙ, t, nMC)

    ### Prior propagation
    μ̄ = A * μ .+ B * u
    Ω̄ = A * Ω * A' + Σₙ

    ### Measurement update

    ## Generate Monte Carlo draws from from prior propagated distribution N(μ̄, Ω̄)
    StateDraws = rand(MvNormal(μ̄[:], Hermitian(Ω̄)), nMC) # n × nMC matrix from N(μ̄, Ω̄)
    ObsDraws = zeros(length(y), nMC) # k × nMC matrix with sim observation data
    for j in 1:size(StateDraws, 2)
        ObsDraws[:, j] .= rand(observation(param, StateDraws[:, j], t))
    end

    ## Compute mean and covariance between state and measurements from MC draws
    μₒ = mean(ObsDraws, dims=2)[:]
    Ωₒ = cov(ObsDraws')
    Ωₛₒ = cov(StateDraws', ObsDraws')
    K = try
        Ωₛₒ / Ωₒ
    catch
        error("Kalman gain computation failed at time $t")
    end
    μ = μ̄ + K * (y .- μₒ)
    Ω = Ω̄ - K * Ωₒ * K'

    return μ, Ω, μ̄, Ω̄

end