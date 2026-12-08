using Distributions, LinearAlgebra, Random

@testset "IPLF: one moments function, and the deprecated two-function form" begin

    # Poisson counts of five units with log mean xₜ₁ + xₜ₂ zₜᵢ
    Random.seed!(3)
    T, nunits, n = 30, 5, 2
    z = randn(T, nunits)
    Y = [rand.(Poisson.(exp.(1.0 .+ 0.5 * z[t, :]))) * 1.0 for t in 1:T]
    condmean(p, x, t) = exp.(x[1] .+ x[2] * z[t, :])
    condcov(p, x, t) = Diagonal(exp.(x[1] .+ x[2] * z[t, :]))
    condmoments(p, x, t) = (condmean(p, x, t), condcov(p, x, t))
    γ, ωₘ, ωₛ = sqrt(n), [0.0; fill(1 / (2n), 2n)], [0.0; fill(1 / (2n), 2n)]
    A = Matrix(1.0I, n, n)
    Σₙ = 0.05 * Matrix(1.0I, n, n)
    μ₀, Σ₀ = zeros(n), Matrix(1.0I, n, n)

    # One update: the two forms give identical results, and the old form warns
    update(f...) = kalmanfilter_update_IPLF(μ₀, Σ₀, 0.0, Y[1], A, 0.0, f..., nothing, Σₙ, 1,
        10, γ, ωₘ, ωₛ)
    new = update(condmoments)
    old = @test_deprecated update(condmean, condcov)
    @test old == new

    # FFBS, both methods (with and without scaling matrices); the same seed gives the same
    # draws and filtered moments
    scalemat(p, x, t) = Matrix(1.0I, n, n)
    for scaling in ((), (scalemat, zeros(n, n, T)))
        function ffbs(f...)
            Random.seed!(4)
            Draws = zeros(T + 1, n)
            filtered = FFBS_SLR!(Draws, zeros(T), Y, A, 0.0, f..., nothing, Σₙ, μ₀, Σ₀, 10,
                scaling...; filter_output = true)
            return Draws, filtered
        end
        new = ffbs(condmoments)
        old = @test_deprecated ffbs(condmean, condcov)
        @test old == new
    end
end
