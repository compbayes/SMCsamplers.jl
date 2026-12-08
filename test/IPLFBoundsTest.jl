using Distributions, LinearAlgebra, Random

@testset "IPLF with bounded spread and step" begin

    # Unscented weights with α = 1, β = 0, κ = 0
    sigmaweights(n) = (sqrt(n), [0.0; fill(1 / (2n), 2n)], [0.0; fill(1 / (2n), 2n)])
    keepcov(p, P, t) = P
    keepstep(p, d, Ω̄, t) = d

    # Linear Gaussian measurement: the SLR is exact, so the update is the Kalman update,
    # with or without bounds that change nothing
    Random.seed!(1)
    n = 3
    γ, ωₘ, ωₛ = sigmaweights(n)
    A = Matrix(1.0I, n, n)
    μ = randn(n)
    Ω = [1.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.0]
    Σₙ = 0.1 * Matrix(1.0I, n, n)
    H = randn(2, n)
    R = [0.5 0.1; 0.1 0.4]
    y = randn(2)
    linmean(p, x, t) = H * x
    lincov(p, x, t) = R
    Ω̄ = A * Ω * A' + Σₙ
    S = H * Ω̄ * H' + R
    K = Ω̄ * H' / S
    for bounds in ((;), (slrcov = keepcov, boundstep = keepstep))
        μ_f, Ω_f = kalmanfilter_update_IPLF(μ, Ω, 0.0, y, A, 0.0, linmean, lincov, nothing,
            Σₙ, 1, 10, γ, ωₘ, ωₛ; bounds...)
        @test μ_f ≈ A * μ + K * (y - H * A * μ) atol = 1e-10
        @test Ω_f ≈ Ω̄ - K * S * K' atol = 1e-10
    end

    # Poisson regression with log link, five units and two states
    n = 2
    γ, ωₘ, ωₛ = sigmaweights(n)
    A = Matrix(1.0I, n, n)
    X = [ones(5) range(-1, 1, 5)]
    poismean(p, x, t) = exp.(X * x)
    poiscov(p, x, t) = Matrix(Diagonal(exp.(X * x)))
    Σₙ = 1e-14 * Matrix(1.0I, n, n)          # tiny innovation variance, as in a DSP model
    plainupdate(Ω, y, maxIter; bounds...) = kalmanfilter_update_IPLF(zeros(n), Ω, 0.0, y, A,
        0.0, poismean, poiscov, nothing, Σₙ, 1, maxIter, γ, ωₘ, ωₛ; bounds...)

    # Bounds that change nothing give exactly the unbounded update
    Ω = Matrix(1.0I, n, n)
    y = [3.0, 4, 5, 6, 8]
    @test plainupdate(Ω, y, 50; slrcov = keepcov, boundstep = keepstep) == plainupdate(Ω, y, 50)

    # One iteration with a step bound: the mean moves the bounded part of the unbounded step
    # from the predicted mean, and the covariance is the unbounded one
    halfstep(p, d, Ω̄, t) = d / 2
    μ₁, Ω₁ = plainupdate(Ω, y, 1)
    μ_half, Ω_half = plainupdate(Ω, y, 1; boundstep = halfstep)
    @test μ_half ≈ μ₁ / 2                    # the predicted mean is zero
    @test Ω_half == Ω₁

    # boundstep gets the predicted covariance Ω̄ = AΩA' + Σₙ, in every iteration
    seen = Matrix{Float64}[]
    recordstep(p, d, Ω̄, t) = (push!(seen, Ω̄); d)
    plainupdate(Ω, y, 5; boundstep = recordstep)
    @test !isempty(seen) && all(Ω̄ -> Ω̄ == A * Ω * A' + Σₙ, seen)

    # The bounds of the linear predictor η = X x used in TVDistributionalRegression:
    # its standard deviation over the sigma points and its change per step at most 1
    function spread1(p, P, t)
        d = min(1, 1 / sqrt(maximum(diag(X * P * X'))))
        return d^2 * P
    end
    step1(p, d, Ω̄, t) = d * min(1, 1 / maximum(abs, X * d))

    # Hard updates, a vague prior far from the data: the unbounded IPLF fails, the bounded
    # IPLF converges (it stops early, so more iterations give the same result)
    for (Ω, y) in ((25.0 * Matrix(1.0I, n, n), [400.0, 500, 600, 700, 900]),
                   (100.0 * Matrix(1.0I, n, n), [0.0, 1, 0, 2, 1]))
        @test_throws ErrorException plainupdate(Ω, y, 10)
        bounded = plainupdate(Ω, y, 50; slrcov = spread1, boundstep = step1)
        μ_b, Ω_b = bounded
        @test all(isfinite, μ_b) && isposdef(Hermitian(Ω_b))
        @test plainupdate(Ω, y, 60; slrcov = spread1, boundstep = step1) == bounded

        # As the sigma-point spread goes to zero, the SLR becomes the Taylor
        # linearization and the update the IEKF, which for Poisson with log link is the
        # Laplace approximation with Fisher information
        shrink(p, P, t) = 1e-10 * P
        μ_iekf, Ω_iekf = plainupdate(Ω, y, 50; slrcov = shrink, boundstep = step1)
        observation(p, x, t) = product_distribution(Poisson.(exp.(X * x)))
        fisherinfo(p, x, t) = X' * Diagonal(exp.(X * x)) * X
        μ_mode, Ω_mode = SMCsamplers.laplace_kalmanfilter_update(zeros(n), Ω, 0.0, y, A,
            zeros(n), observation, nothing, Σₙ, 1, nothing, 100, fisherinfo)
        # The iterations stop when successive approximations differ by less than 1e-3
        # in KL divergence, i.e. means within about √(2⋅1e-3) ≈ 0.045 sd
        sd = sqrt.(diag(Ω_mode))
        @test all(abs.(μ_iekf - μ_mode) .< 0.05 * sd)
        @test Ω_iekf ≈ Ω_mode rtol = 0.05
    end

    # FFBS_SLR!, both methods, pass the bounds on: a Poisson series with a jump in the
    # intercept
    Random.seed!(2)
    T = 40
    z = randn(T)
    β = [fill(0.5, T ÷ 2); fill(2.5, T - T ÷ 2)]
    Y = [rand.(Poisson.(exp.(β[t] .+ 0.3 * z[t] .+ [0.0, 0.0]))) * 1.0 for t in 1:T]
    seriesmean(p, x, t) = fill(exp(x[1] + x[2] * z[t]), 2)
    seriescov(p, x, t) = exp(x[1] + x[2] * z[t]) * Matrix(1.0I, 2, 2)
    ncalls = Ref(0)
    countstep(p, d, Ω̄, t) = (ncalls[] += 1; d * min(1, 1 / abs(d[1] + d[2] * z[t])))
    scalemat(p, x, t) = Matrix(1.0I, n, n)
    for scaling in ((), (scalemat, zeros(n, n, T)))
        Draws = zeros(T + 1, n)
        nfailure = Ref(0)
        ncalls[] = 0
        μ_filter, Σ_filter = FFBS_SLR!(Draws, zeros(T), Y, A, 0.0, seriesmean, seriescov,
            nothing, 0.05 * Matrix(1.0I, n, n), zeros(n), 4.0 * Matrix(1.0I, n, n), 10,
            scaling...; boundstep = countstep, filter_output = true, nFailure = nfailure)
        @test nfailure[] == 0
        @test ncalls[] ≥ T
        @test all(isfinite, Draws) && any(!iszero, Draws)
        @test μ_filter[T, 1] ≈ 2.5 atol = 4 * sqrt(Σ_filter[1, 1, T])
    end

    # The example in the documentation: a jump in a Poisson regression. The unbounded IPLF
    # fails at the jump; the generic bound and the bound on the linear predictors do not
    Random.seed!(1)
    T, nunits = 100, 5
    z = randn(T, nunits)
    jump = 4.0
    β = [[t ≤ 50 ? 0.0 : jump, 0.5] for t in 1:T]
    Y = [rand.(Poisson.(exp.(β[t][1] .+ β[t][2] * z[t, :]))) * 1.0 for t in 1:T]
    jumpmean(p, x, t) = exp.(x[1] .+ x[2] * z[t, :])
    jumpcov(p, x, t) = Diagonal(exp.(x[1] .+ x[2] * z[t, :]))
    c = 1.0
    spread_sd(p, Ω, t) = Ω * min(1, c^2 / maximum(diag(Ω)))
    step_sd(p, d, Ω̄, t) = d * min(1, c / sqrt(dot(d, Ω̄ \ d)))
    W(t) = [ones(nunits) z[t, :]]
    spread_eta(p, Ω, t) = Ω * min(1, 1 / maximum(diag(W(t) * Ω * W(t)')))
    step_eta(p, d, Ω̄, t) = d * min(1, 1 / maximum(abs, W(t) * d))
    for (bounds, nfail) in (((;), 1), ((slrcov = spread_sd, boundstep = step_sd), 0),
                            ((slrcov = spread_eta, boundstep = step_eta), 0))
        nfailure = Ref(0)
        out = FFBS_SLR!(zeros(T + 1, n), zeros(T), Y, A, 0.0, jumpmean, jumpcov, nothing,
            0.25 * Matrix(1.0I, n, n), zeros(n), Matrix(1.0I, n, n), 10;
            filter_output = true, nFailure = nfailure, bounds...)
        @test nfailure[] == nfail
        if nfail == 0
            μ_filter, Σ_filter = out
            @test μ_filter[T, 1] ≈ jump atol = 4 * sqrt(Σ_filter[1, 1, T])
        end
    end
end
