using Distributions, LinearAlgebra, Random

@testset "IPLF: the outer expectation, SigmaPointAverage() or CenterPoint()" begin

    # Unscented weights with α = 1, β = 0, κ = 0
    sigmaweights(n) = (sqrt(n), [0.0; fill(1 / (2n), 2n)], [0.0; fill(1 / (2n), 2n)])

    # Linear Gaussian measurement: E(y | x) = Hx is linear and Cov(y | x) = R constant, so
    # both outer expectations give the exact Kalman update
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
    linmoments(p, x, t) = (H * x, R)
    Ω̄ = A * Ω * A' + Σₙ
    S = H * Ω̄ * H' + R
    K = Ω̄ * H' / S
    for outer in (SigmaPointAverage(), CenterPoint())
        μ_f, Ω_f = kalmanfilter_update_IPLF(μ, Ω, 0.0, y, A, 0.0, linmoments, nothing, Σₙ,
            1, 10, γ, ωₘ, ωₛ; outerexpectation = outer)
        @test μ_f ≈ A * μ + K * (y - H * A * μ) atol = 1e-10
        @test Ω_f ≈ Ω̄ - K * S * K' atol = 1e-10
    end

    # Poisson counts of five units with log mean X x
    n = 2
    γ, ωₘ, ωₛ = sigmaweights(n)
    A = Matrix(1.0I, n, n)
    X = [ones(5) range(-1, 1, 5)]
    λ(x) = exp.(X * x)
    poismoments(p, x, t) = (λ(x), Matrix(Diagonal(λ(x))))
    Σₙ = 0.1 * Matrix(1.0I, n, n)
    μ = [1.0, 0.5]
    Ω = Matrix(1.0I, n, n)
    y = [1.0, 2, 4, 3, 9]
    update(maxIter; kwargs...) = kalmanfilter_update_IPLF(μ, Ω, 0.0, y, A, 0.0,
        poismoments, nothing, Σₙ, 1, maxIter, γ, ωₘ, ωₛ; kwargs...)

    # The default is the sigma-point average
    @test update(10) == update(10; outerexpectation = SigmaPointAverage())

    # One iteration with CenterPoint(), written out: the sigma points χⱼ around the predicted
    # mean μ̄ with covariance Ω̄; the outer expectations are taken at χ₁ = μ̄, the slope is
    # the regression over the sigma points, and the residual covariance is the mean squared
    # error of the linearization around (μ̄, λ(μ̄)) plus Cov(y | μ̄)
    μ̄, Ω̄ = A * μ, A * Ω * A' + Σₙ
    L = cholesky(Hermitian(Ω̄)).L
    χ = [μ̄ μ̄ .+ γ * L μ̄ .- γ * L]
    h = [λ(χ[:, j]) for j in 1:size(χ, 2)]
    ȳ = h[1]                                            # λ(μ̄)
    Pxy = sum(ωₛ[j] * (χ[:, j] - μ̄) * (h[j] - ȳ)' for j in eachindex(h))
    Py = Diagonal(λ(μ̄)) + sum(ωₛ[j] * (h[j] - ȳ) * (h[j] - ȳ)' for j in eachindex(h))
    Aₛ = Pxy' / Ω̄
    Ωₛ = Py - Aₛ * Ω̄ * Aₛ'
    Kₛ = Ω̄ * Aₛ' / (Aₛ * Ω̄ * Aₛ' + Ωₛ)
    μ₁, Ω₁ = update(1; outerexpectation = CenterPoint())
    @test μ₁ ≈ μ̄ + Kₛ * (y - ȳ)
    @test Ω₁ ≈ Ω̄ - Kₛ * (Aₛ * Ω̄ * Aₛ' + Ωₛ) * Kₛ'

    # The slope does not depend on the outer expectation (the ± sigma points have equal
    # weights, so Σⱼ ωₛ[j] (χⱼ − μ̄) = 0): the same regression with the sigma-point average
    ȳavg = sum(ωₘ .* h)
    @test sum(ωₛ[j] * (χ[:, j] - μ̄) * (h[j] - ȳavg)' for j in eachindex(h)) ≈ Pxy

    # The two outer expectations give different updates for a nonlinear model
    @test !(update(10; outerexpectation = CenterPoint())[1] ≈ update(10)[1])

    # FFBS_SLR!, both methods, pass the option on: the same seed gives the same draws as the
    # default with SigmaPointAverage(), and other draws with CenterPoint()
    T, nunits = 30, 5
    z = randn(T, nunits)
    Y = [rand.(Poisson.(exp.(1.0 .+ 0.5 * z[t, :]))) * 1.0 for t in 1:T]
    seriesmoments(p, x, t) = (exp.(x[1] .+ x[2] * z[t, :]), Diagonal(exp.(x[1] .+ x[2] * z[t, :])))
    scalemat(p, x, t) = Matrix(1.0I, n, n)
    for scaling in ((), (scalemat, zeros(n, n, T)))
        function ffbs(; kwargs...)
            Random.seed!(4)
            nfailure = Ref(0)
            filtered = FFBS_SLR!(zeros(T + 1, n), zeros(T), Y, A, 0.0, seriesmoments,
                nothing, 0.05 * Matrix(1.0I, n, n), zeros(n), Matrix(1.0I, n, n), 10,
                scaling...; filter_output = true, nFailure = nfailure, kwargs...)
            return filtered, nfailure[]
        end
        @test ffbs() == ffbs(outerexpectation = SigmaPointAverage())
        (μ_c, Σ_c), nfail = ffbs(outerexpectation = CenterPoint())
        @test nfail == 0
        @test !(μ_c ≈ first(ffbs())[1])
    end
end
