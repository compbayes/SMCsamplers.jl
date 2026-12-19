using Distributions, LinearAlgebra, Random
using SMCsamplers: BackwardSampling!

# Failures in the backward pass: filter output with covariances that are not positive definite.
# With A = I and Σ_pred = I, the backward covariance at t < T is Σ_filter[t] − Σ_filter[t]²,
# which is −2I for Σ_filter[t] = −I: the draw fails, the state is set to the draw at t + 1, and
# nFailure counts it. At t = 0, Σ₀ = I and Σ_pred[1] = 2I give Σ₀ − Σ₀²/2 = I/2, a valid draw.
@testset "Backward sampling failures" begin
    Random.seed!(1)
    T, n, nSim = 5, 2, 3
    A = Matrix(1.0I, n, n)
    μ_filter, μ_pred = zeros(T, n), zeros(T, n)
    Σ_pred = cat(2.0 * A, (A for _ in 2:T)...; dims = 3)
    μ₀, Σ₀ = zeros(n), Matrix(1.0I, n, n)
    failing = cat((-A for _ in 1:(T - 1))..., A; dims = 3)        # −I for t < T, I at T

    @testset "Draws at t < T that fail copy the next state and are counted" begin
        D = zeros(T + 1, n)
        nfailure = Ref(0)
        BackwardSampling!(D, μ_filter, failing, μ_pred, Σ_pred, A, μ₀, Σ₀; nFailure = nfailure)
        @test nfailure[] == T - 1
        @test all(D[t + 1, :] == D[T + 1, :] for t in 1:(T - 1))     # rows 2..T copy the draw at T
        @test D[1, :] != D[2, :]                                     # t = 0 is drawn
        # nSim draws at once: one failure per time step
        D3 = zeros(T + 1, n, nSim)
        nfailure = Ref(0)
        BackwardSampling!(D3, μ_filter, failing, μ_pred, Σ_pred, A, μ₀, Σ₀; nFailure = nfailure)
        @test nfailure[] == T - 1
        @test all(D3[t + 1, :, :] == D3[T + 1, :, :] for t in 1:(T - 1))
    end

    @testset "A failing draw at T throws before anything is written" begin
        Σ_filter = cat((A for _ in 1:(T - 1))..., -A; dims = 3)     # −I at T
        D = fill(NaN, T + 1, n)
        @test_throws PosDefException BackwardSampling!(D, μ_filter, Σ_filter, μ_pred, Σ_pred,
            A, μ₀, Σ₀)
        @test all(isnan, D)
    end

    @testset "Valid covariances: no failures" begin
        valid = cat((0.5 * A for _ in 1:T)...; dims = 3)
        nfailure = Ref(0)
        BackwardSampling!(zeros(T + 1, n), μ_filter, valid, μ_pred, Σ_pred, A, μ₀, Σ₀;
            nFailure = nfailure)
        @test nfailure[] == 0
    end
end
